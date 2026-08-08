#pragma once
#ifndef EEGMFCC_MACE_H_
#define EEGMFCC_MACE_H_

#include "calculator.h"
#include "unit.h"

#include <ATen/core/TensorBody.h>
#include <ATen/ops/empty.h>
#include <c10/core/Device.h>
#include <c10/core/ScalarType.h>
#include <c10/core/TensorOptions.h>
#include <torch/script.h>

#include <cstdint>

struct CalcBuffer {
    torch::jit::Module model;

    // 基础配置
    torch::ScalarType target_type;
    float r_max;
    torch::Tensor r_max_sq;
    int64_t max_batch_size;
    int64_t max_atoms_per_struc = 150;
    int64_t max_edges_per_struc = 25000;
    int64_t max_atoms;
    int64_t max_edges;

    torch::Tensor z_map; // on gpu

    int64_t batch_size;
    int64_t total_atoms;
    int64_t total_edges;

    // CPU Pin Buffer
    std::vector<int64_t> ptr_cpu;
    torch::Tensor pin_ptr;
    torch::Tensor pin_batch;
    torch::Tensor pin_z;
    torch::Tensor pin_pos;

    // GPU Device Buffer
    torch::Tensor buf_z;
    torch::Tensor buf_pos;

    torch::Tensor ptr;
    torch::Tensor batch;

    torch::Tensor positions;
    torch::Tensor cell;

    torch::Tensor node_attrs;
    torch::Tensor edge_index;
    torch::Tensor shifts;
    torch::Tensor unit_shifts;

    c10::Dict<std::string, torch::Tensor> data;

    CalcBuffer(const std::string &model_path, torch::Device device,
               torch::ScalarType dtype, int batch_size_in) {
        const auto gpu_i32_opts =
            torch::TensorOptions().device(device).dtype(torch::kInt32);
        const auto gpu_i64_opts =
            torch::TensorOptions().device(device).dtype(torch::kInt64);
        const auto gpu_f32_opts =
            torch::TensorOptions().device(device).dtype(torch::kFloat32);
        const auto gpu_f64_opts =
            torch::TensorOptions().device(device).dtype(torch::kFloat64);
        const auto gpu_calc_opts =
            torch::TensorOptions().device(device).dtype(dtype);

        const auto pin_opts =
            torch::TensorOptions().device(torch::kCPU).pinned_memory(true);
        const auto pin_i32_opts =
            pin_opts.dtype(torch::kInt32).pinned_memory(true);
        const auto pin_i64_opts =
            pin_opts.dtype(torch::kInt64).pinned_memory(true);
        const auto pin_f64_opts =
            pin_opts.dtype(torch::kFloat64).pinned_memory(true);

        model = torch::jit::load(model_path);

        target_type = dtype;

        r_max = model.attr("r_max").toTensor().item<float>();
        r_max_sq = torch::full({}, r_max * r_max, gpu_calc_opts);

        max_batch_size = batch_size_in;
        max_atoms = max_atoms_per_struc * max_batch_size;
        max_edges = max_edges_per_struc * max_batch_size;

        auto z_table = model.attr("atomic_numbers").toTensor();
        auto z_table_acc = z_table.accessor<int64_t, 1>();
        auto z_map_cpu = torch::full({119}, -1, torch::kInt64);
        for (int64_t i = 0; i < z_table.size(0); ++i) {
            z_map_cpu[z_table_acc[i]] = i;
        }
        z_map = z_map_cpu.to(device);
        int64_t num_classes = z_table.size(0);

        model = torch::jit::freeze(model);
        model = torch::jit::optimize_for_inference(model);
        model.to(device, target_type);
        model.eval();

        // 准备缓冲区
        ptr_cpu.resize(max_batch_size + 1, 0);
        pin_ptr = torch::empty({max_batch_size + 1}, pin_i64_opts);
        pin_batch = torch::empty({max_atoms}, pin_i64_opts);
        pin_z = torch::empty({max_atoms}, pin_i32_opts);
        pin_pos = torch::empty({max_atoms, 3}, pin_f64_opts);

        buf_z = torch::empty({max_atoms}, gpu_i64_opts);
        buf_pos = torch::empty({max_atoms, 3}, gpu_f64_opts);

        ptr = torch::empty({max_batch_size + 1}, gpu_i64_opts);
        batch = torch::empty({max_atoms}, gpu_i64_opts);

        positions = torch::empty({max_atoms, 3}, gpu_calc_opts);
        cell = torch::empty({max_batch_size, 3, 3}, gpu_calc_opts);

        node_attrs = torch::empty({max_atoms, num_classes}, gpu_calc_opts);
        edge_index = torch::empty({2, max_edges}, gpu_i64_opts);
        shifts = torch::empty({max_edges, 3}, gpu_calc_opts);
        unit_shifts = torch::empty({max_edges, 3}, gpu_calc_opts);

        data.clear();
        ptr_cpu[0] = 0;
    }
};

inline auto update_buffer(CalcBuffer &buffer, const vec3 *pos_ptr,
                          const std::vector<int> &particles,
                          const std::vector<std::array<int, 3>> &addh,
                          const std::vector<int> &mapped_type, const int htype,
                          const int count) -> void {

    const int64_t ptr_back = buffer.ptr_cpu.back();
    const int64_t nparticles = particles.size();
    const int64_t naddh = addh.size();

    buffer.ptr_cpu.emplace_back(ptr_back + nparticles + naddh);

    int64_t *pin_batch_ptr = buffer.pin_batch.data_ptr<int64_t>() + ptr_back;
    int *pin_z_ptr = buffer.pin_z.data_ptr<int>() + ptr_back;
    double *pin_pos_ptr = buffer.pin_pos.data_ptr<double>() + (ptr_back * 3);

    for (int i = 0; i < nparticles; ++i) {
        int global_idx = particles[i];

        pin_batch_ptr[i] = count;
        pin_z_ptr[i] = mapped_type[global_idx];
        pin_pos_ptr[i * 3 + 0] = pos_ptr[global_idx][0];
        pin_pos_ptr[i * 3 + 1] = pos_ptr[global_idx][1];
        pin_pos_ptr[i * 3 + 2] = pos_ptr[global_idx][2];
    }

    auto add_hydrogen = [](const vec3 *pos_ptr, const std::array<int, 3> &h,
                           double *h_ptr) -> void {
        const vec3 pos_main = pos_ptr[h[0]];
        const vec3 pos_con = pos_ptr[h[1]];

        const int hbond = h[2];
        alignas(64) static constexpr std::array<double, 2> hbond_length = {
            0.109, 0.098};
        const double length = hbond_length[hbond];

        const double dx = pos_con[0] - pos_main[0];
        const double dy = pos_con[1] - pos_main[1];
        const double dz = pos_con[2] - pos_main[2];

        const double rinv = length / std::sqrt(dx * dx + dy * dy + dz * dz);

        h_ptr[0] = pos_main[0] + dx * rinv;
        h_ptr[1] = pos_main[1] + dy * rinv;
        h_ptr[2] = pos_main[2] + dz * rinv;
    };

    if (naddh > 0) {
        int64_t *h_batch_ptr = pin_batch_ptr + nparticles;
        int *h_z_ptr = pin_z_ptr + nparticles;
        double *h_pos_ptr = pin_pos_ptr + (nparticles * 3);

        for (int i = 0; i < naddh; ++i) {
            h_batch_ptr[i] = count;
            h_z_ptr[i] = htype;
            add_hydrogen(pos_ptr, addh[i], h_pos_ptr);
            h_pos_ptr += 3;
        }
    }
}

auto update_pos(CalcBuffer &buffer) -> void;
auto update_cell(CalcBuffer &buffer) -> void;
auto update_node_attrs(CalcBuffer &buffer) -> void;
auto update_edges_supergraph(CalcBuffer &buffer) -> void;

inline auto update_data(CalcBuffer &buffer) -> void {

    buffer.total_atoms = buffer.ptr_cpu.back();

    std::memcpy(buffer.pin_ptr.data_ptr<int64_t>(), buffer.ptr_cpu.data(),
                sizeof(int64_t) * (buffer.batch_size + 1));
    buffer.ptr.slice(0, 0, buffer.batch_size + 1)
        .copy_(buffer.pin_ptr.slice(0, 0, buffer.batch_size + 1),
               /*non_blocking=*/true);

    buffer.batch.slice(0, 0, buffer.total_atoms)
        .copy_(buffer.pin_batch.slice(0, 0, buffer.total_atoms),
               /*non_blocking=*/true);

    update_pos(buffer);
    update_cell(buffer);
    update_node_attrs(buffer);
    update_edges_supergraph(buffer);

    // insert data
    buffer.data.insert("ptr", buffer.ptr);
    buffer.data.insert("batch", buffer.batch.slice(0, 0, buffer.total_atoms));
    buffer.data.insert("positions",
                       buffer.positions.slice(0, 0, buffer.total_atoms)
                           .set_requires_grad(true));
    buffer.data.insert("cell", buffer.cell.slice(0, 0, buffer.batch_size));
    buffer.data.insert("node_attrs",
                       buffer.node_attrs.slice(0, 0, buffer.total_atoms));
    buffer.data.insert("edge_index",
                       buffer.edge_index.slice(1, 0, buffer.total_edges));
    buffer.data.insert("shifts", buffer.shifts.slice(0, 0, buffer.total_edges));
    buffer.data.insert("unit_shifts",
                       buffer.unit_shifts.slice(0, 0, buffer.total_edges));
}

inline auto update_pos(CalcBuffer &buffer) -> void {
    auto pinned_view = buffer.pin_pos.slice(0, 0, buffer.total_atoms);
    auto buf_view = buffer.buf_pos.slice(0, 0, buffer.total_atoms);
    auto pos_view = buffer.positions.slice(0, 0, buffer.total_atoms);
    buf_view.copy_(pinned_view, /*non_blocking=*/true);
    buf_view.mul_(toolkit::unit::NANOMETER2ANGSTROM);
    pos_view.copy_(buf_view, /*non_blocking=*/true);
}

inline auto update_cell(CalcBuffer &buffer) -> void {
    auto max_coord =
        buffer.positions.slice(0, 0, buffer.total_atoms).abs().max();
    auto cell_size = (max_coord + 1.0) * 5.0 * buffer.r_max;
    auto single_cell = torch::eye(3, buffer.positions.options()) * cell_size;
    buffer.cell.slice(0, 0, buffer.batch_size)
        .copy_(single_cell.unsqueeze(0).expand({buffer.batch_size, 3, 3}),
               /*non_blocking=*/true);
}

inline auto update_node_attrs(CalcBuffer &buffer) -> void {
    buffer.buf_z.slice(0, 0, buffer.total_atoms)
        .copy_(buffer.pin_z.slice(0, 0, buffer.total_atoms),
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

inline auto update_edges_supergraph(CalcBuffer &buffer) -> void {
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
