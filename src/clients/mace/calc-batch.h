#pragma once
#ifndef MACE_CALC_OPT_H_
#define MACE_CALC_OPT_H_

#include "unit.h"

#include <c10/core/TensorOptions.h>
#include <torch/script.h>

#include <cstdint>

struct GPUCalcBuffer {
    // 基础配置
    torch::ScalarType target_type;
    float r_max;
    torch::Tensor r_max_sq;
    int64_t max_batch_size;
    int64_t max_atoms_per_struc = 150;
    int64_t max_edges_per_struc = 10000;
    int64_t max_atoms;
    int64_t max_edges;

    int64_t batch_size;
    int64_t total_atoms;
    int64_t total_edges;

    // CPU Pinned Buffer
    std::vector<int64_t> ptr_cpu;
    torch::Tensor pinned_ptr;
    torch::Tensor pinned_batch;
    torch::Tensor pinned_positions;
    torch::Tensor pinned_z;

    // GPU Device Buffer
    torch::Tensor buf_pos;
    torch::Tensor buf_z;
    torch::Tensor z_map;

    torch::Tensor ptr;
    torch::Tensor batch;

    torch::Tensor positions;
    torch::Tensor cell;

    torch::Tensor node_attrs;
    torch::Tensor edge_index;
    torch::Tensor shifts;
    torch::Tensor unit_shifts;

    GPUCalcBuffer(torch::Device device, torch::ScalarType dtype,
                  int64_t num_classes, torch::Tensor z_map_cpu, float cutoff,
                  int batch_size_in)
        : target_type(dtype), r_max(cutoff), max_batch_size(batch_size_in),
          max_atoms(max_atoms_per_struc * max_batch_size),
          max_edges(max_edges_per_struc * max_batch_size) {

        auto pinned_opts =
            torch::TensorOptions().device(torch::kCPU).pinned_memory(true);
        auto pinned_int_opts = torch::TensorOptions()
                                   .device(torch::kCPU)
                                   .dtype(torch::kInt64)
                                   .pinned_memory(true);

        auto gpu_double_opts =
            torch::TensorOptions().device(device).dtype(torch::kFloat64);
        auto gpu_opts = torch::TensorOptions().device(device).dtype(dtype);
        auto gpu_int_opts =
            torch::TensorOptions().device(device).dtype(torch::kInt64);

        r_max_sq = torch::full({}, cutoff * cutoff, gpu_opts);
        z_map = z_map_cpu.to(torch::kCUDA);

        // 初始化 CPU Pinned 缓冲区
        ptr_cpu.resize(max_batch_size + 1, 0);
        pinned_ptr = torch::empty({max_batch_size + 1}, pinned_int_opts);
        pinned_batch = torch::empty({max_atoms}, pinned_int_opts);
        pinned_positions =
            torch::empty({max_atoms, 3}, pinned_opts.dtype(torch::kFloat64));
        pinned_z = torch::empty({max_atoms}, pinned_opts.dtype(torch::kInt32));

        // 初始化 GPU 显存
        buf_pos = torch::empty({max_atoms, 3}, gpu_double_opts);
        buf_z = torch::empty({max_atoms}, gpu_int_opts);

        ptr = torch::empty({max_batch_size + 1}, gpu_int_opts);
        batch = torch::empty({max_atoms}, gpu_int_opts);

        positions = torch::empty({max_atoms, 3}, gpu_opts);
        cell = torch::empty({max_batch_size, 3, 3}, gpu_opts);

        node_attrs = torch::empty({max_atoms, num_classes}, gpu_opts);
        edge_index = torch::empty({2, max_edges}, gpu_int_opts);
        shifts = torch::empty({max_edges, 3}, gpu_opts);
        unit_shifts = torch::empty({max_edges, 3}, gpu_opts);
    }
};

auto update_buffer_batch(GPUCalcBuffer &buffer,
                         const std::vector<std::vector<int>> &z,
                         const std::vector<std::vector<double>> &pos,
                         c10::Dict<std::string, torch::Tensor> &data) -> void;
auto update_ptr(GPUCalcBuffer &buffer,
                const std::vector<std::vector<int>> &z) -> void;
auto update_positions(GPUCalcBuffer &buffer) -> void;
auto update_cell(GPUCalcBuffer &buffer) -> void;
auto update_node_attrs(GPUCalcBuffer &buffer) -> void;
auto update_edges_supergraph(GPUCalcBuffer &buffer) -> void;

inline auto
update_buffer_batch(GPUCalcBuffer &buffer,
                    const std::vector<std::vector<int>> &z,
                    const std::vector<std::vector<double>> &pos,
                    c10::Dict<std::string, torch::Tensor> &data) -> void {
    data.clear();
    buffer.batch_size = z.size();

    update_ptr(buffer, z);

    int64_t *batch_ptr = buffer.pinned_batch.data_ptr<int64_t>();
    double *pos_ptr = buffer.pinned_positions.data_ptr<double>();
    int *z_ptr = buffer.pinned_z.data_ptr<int>();

    for (int i = 0; i < buffer.batch_size; ++i) {
        const int64_t begin_atom = buffer.ptr_cpu[i];
        const int64_t natoms = buffer.ptr_cpu[i + 1] - begin_atom;

        // 填充batch标记
        std::fill(batch_ptr + begin_atom, batch_ptr + begin_atom + natoms,
                  static_cast<int64_t>(i));

        // 复制pos
        std::memcpy(pos_ptr + begin_atom * 3, pos[i].data(),
                    sizeof(double) * natoms * 3);

        // 串联所有分子的原子序数
        std::memcpy(z_ptr + begin_atom, z[i].data(), sizeof(int) * natoms);
    }

    buffer.batch.slice(0, 0, buffer.total_atoms)
        .copy_(buffer.pinned_batch.slice(0, 0, buffer.total_atoms),
               /*non_blocking=*/true);

    update_positions(buffer);
    update_cell(buffer);
    update_node_attrs(buffer);
    update_edges_supergraph(buffer);

    // insert data
    data.insert("ptr", buffer.ptr.slice(0, 0, buffer.batch_size + 1));
    data.insert("batch", buffer.batch.slice(0, 0, buffer.total_atoms));
    data.insert("positions", buffer.positions.slice(0, 0, buffer.total_atoms)
                                 .set_requires_grad(true));
    data.insert("cell", buffer.cell.slice(0, 0, buffer.batch_size));
    data.insert("node_attrs",
                buffer.node_attrs.slice(0, 0, buffer.total_atoms));
    data.insert("edge_index",
                buffer.edge_index.slice(1, 0, buffer.total_edges));
    data.insert("shifts", buffer.shifts.slice(0, 0, buffer.total_edges));
    data.insert("unit_shifts",
                buffer.unit_shifts.slice(0, 0, buffer.total_edges));
}

inline auto update_ptr(GPUCalcBuffer &buffer,
                       const std::vector<std::vector<int>> &z) -> void {
    // 计算总原子数与各体系偏移
    buffer.ptr_cpu[0] = 0;
    for (int i = 0; i < buffer.batch_size; ++i) {
        buffer.ptr_cpu[i + 1] = buffer.ptr_cpu[i] + z[i].size();
    }
    buffer.total_atoms = buffer.ptr_cpu[buffer.batch_size];

    std::memcpy(buffer.pinned_ptr.data_ptr<int64_t>(), buffer.ptr_cpu.data(),
                sizeof(int64_t) * (buffer.batch_size + 1));
    buffer.ptr.slice(0, 0, buffer.batch_size + 1)
        .copy_(buffer.pinned_ptr.slice(0, 0, buffer.batch_size + 1),
               /*non_blocking=*/true);
}

inline auto update_positions(GPUCalcBuffer &buffer) -> void {
    // positions
    auto pinned_view = buffer.pinned_positions.slice(0, 0, buffer.total_atoms);
    auto buf_view = buffer.buf_pos.slice(0, 0, buffer.total_atoms);
    auto pos_view = buffer.positions.slice(0, 0, buffer.total_atoms);
    buf_view.copy_(pinned_view, /*non_blocking=*/true);
    buf_view.mul_(toolkit::unit::NANOMETER2ANGSTROM);
    pos_view.copy_(buf_view, /*non_blocking=*/true);
}

inline auto update_cell(GPUCalcBuffer &buffer) -> void {
    auto max_coord =
        buffer.positions.slice(0, 0, buffer.total_atoms).abs().max();
    auto cell_size = (max_coord + 1.0) * 5.0 * buffer.r_max;
    auto single_cell = torch::eye(3, buffer.positions.options()) * cell_size;
    buffer.cell.slice(0, 0, buffer.batch_size)
        .copy_(single_cell.unsqueeze(0).expand({buffer.batch_size, 3, 3}),
               /*non_blocking=*/true);
}

inline auto update_node_attrs(GPUCalcBuffer &buffer) -> void {
    buffer.buf_z.slice(0, 0, buffer.total_atoms)
        .copy_(buffer.pinned_z.slice(0, 0, buffer.total_atoms),
               /*non_blocking=*/true);

    auto indices = buffer.z_map.index_select(
        0, buffer.buf_z.slice(0, 0, buffer.total_atoms).to(torch::kInt64));

    buffer.node_attrs.slice(0, 0, buffer.total_atoms).zero_();
    buffer.node_attrs.slice(0, 0, buffer.total_atoms)
        .scatter_(1,                    // 沿着类别维度填充
                  indices.unsqueeze(1), // 将 [N] 变成 [N, 1] 以对齐维度
                  1.0                   // 填充值
        );
}

inline auto update_edges_supergraph(GPUCalcBuffer &buffer) -> void {
    auto options = buffer.positions.options();
    auto pos = buffer.positions.slice(0, 0, buffer.total_atoms);
    auto batch = buffer.batch.slice(0, 0, buffer.total_atoms);

    auto diff = pos.unsqueeze(1) - pos.unsqueeze(0); // [N, N, 3]
    // pos.unsqueeze(1) 把 [N, 3] 变成 [N, 1, 3]
    // pos.unsqueeze(0) 把 [N, 3] 变成 [1, N, 3]
    auto rsq = diff.pow_(2).sum(-1); // [N, N]，最后一维dx2, dy2, dz2相加归并

    // 逻辑隔离掩码：只有当 batch[i] == batch[j] 时，same 为 true
    // 这确保了体系 A 的原子不会和体系 B 的原子连边
    auto same_system_mask = (batch.unsqueeze(1) == batch.unsqueeze(0));
    auto eye_mask = torch::eye(buffer.total_atoms, options.dtype(torch::kBool));
    auto mask = (rsq < buffer.r_max_sq) & same_system_mask & (~eye_mask);

    auto indices = mask.nonzero();
    int64_t edge_count = indices.size(0);
    if (edge_count > buffer.max_edges) {
        throw std::runtime_error(
            "edge_count exceeds max_edges! Please increase max_edges.");
    }
    buffer.total_edges = edge_count;

    buffer.edge_index.slice(1, 0, edge_count)
        .copy_(indices.t().slice(1, 0, edge_count));
    buffer.shifts.slice(0, 0, edge_count).zero_();
    buffer.unit_shifts.slice(0, 0, edge_count).zero_();
}

#endif
