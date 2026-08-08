#pragma once
#ifndef HOTPP_CALC
#define HOTPP_CALC

#include "info.h"
#include "ini.h"

#include "uds.h"
#include "unit.h"

#include <torch/csrc/jit/api/module.h>
#include <torch/script.h>
#include <torch/types.h>

#include <c10/core/DeviceType.h>
#include <c10/core/DispatchKeySet.h>
#include <c10/core/ScalarType.h>
#include <cuda_runtime.h>

// 维护所有的氨基酸名称
#define AMINO_LIST(V)                                                          \
    V(ACE_NME)                                                                 \
    V(ALA)                                                                     \
    V(ARG)                                                                     \
    V(ASN)                                                                     \
    V(ASP)                                                                     \
    V(CYS)                                                                     \
    V(GLN)                                                                     \
    V(GLU)                                                                     \
    V(GLY)                                                                     \
    V(HIS)                                                                     \
    V(ILE)                                                                     \
    V(LEU)                                                                     \
    V(LYS)                                                                     \
    V(MET)                                                                     \
    V(PHE)                                                                     \
    V(PRO)                                                                     \
    V(SER)                                                                     \
    V(THR)                                                                     \
    V(TRP)                                                                     \
    V(TYR)                                                                     \
    V(VAL)

// 自动生成枚举类
enum class Amino : int {
#define AS_ENUM(name) name,
    AMINO_LIST(AS_ENUM)
#undef AS_ENUM
        COUNT // 自动获取总数
};

// 自动生成字符串名称列表
const std::array<std::string, static_cast<std::size_t>(Amino::COUNT)>
    AMINONAMES = {
#define AS_STRING(name) #name,
        AMINO_LIST(AS_STRING)
#undef AS_STRING
};

auto PrepareModelFactors()
    -> std::array<std::array<double, 2>, static_cast<int>(Amino::COUNT)>;
const auto ModelFactors = PrepareModelFactors();

auto PrepareAminoTypes(const std::string &info_path) -> std::vector<Amino>;
auto DumpAminos(const std::vector<Amino> &sequence) -> void;
auto CountAminos(const std::vector<Amino> &sequence) -> std::vector<int>;

auto PrepareModels(const std::string &model_prefix, const torch::Device device,
                   const torch::ScalarType dtype)
    -> std::tuple<std::vector<torch::jit::Module>, std::vector<double>>;

inline auto
ModelCalc(torch::jit::Module model, const torch::Device device,
          const torch::ScalarType dtype, const double cutoff, const int64_t n,
          const std::vector<int> &z, const std::vector<double> &pos,
          const std::array<double, 2> &factor) -> uds::OutputMessage {

    auto coords = torch::tensor(pos, torch::kFloat64)
                      .view({n, 3})
                      .to(device, dtype)
                      .set_requires_grad(true) *
                  toolkit::unit::NANOMETER2ANGSTROM;

    auto numbers = torch::tensor(z, torch::kInt64).to(device);

    std::vector<int64_t> idx_i, idx_j;
    const double cutoff_sq = cutoff * cutoff;

    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            if (i == j) continue;

            double dx = pos[i * 3 + 0] - pos[j * 3 + 0];
            double dy = pos[i * 3 + 1] - pos[j * 3 + 1];
            double dz = pos[i * 3 + 2] - pos[j * 3 + 2];
            double r2 = dx * dx + dy * dy + dz * dz;

            if (r2 < cutoff_sq) {
                idx_i.push_back(i);
                idx_j.push_back(j);
            }
        }
    }

    auto idxi =
        torch::from_blob(idx_i.data(), {static_cast<int64_t>(idx_i.size())},
                         torch::kInt64)
            .to(device);
    auto idxj =
        torch::from_blob(idx_j.data(), {static_cast<int64_t>(idx_j.size())},
                         torch::kInt64)
            .to(device);

    auto ghost =
        torch::from_blob(idx_j.data(), {static_cast<int64_t>(idx_j.size())},
                         torch::kInt64)
            .to(device); // 非周期性同 idx_j

    torch::Dict<std::string, torch::Tensor> batch_data;
    batch_data.insert("coordinate", coords);
    batch_data.insert("atomic_number", numbers);
    batch_data.insert("idx_i", idxi);
    batch_data.insert("idx_j", idxj);
    batch_data.insert("ghost_neigh", ghost);
    batch_data.insert(
        "batch", torch::zeros({n}, torch::device(device).dtype(torch::kInt64)));

    std::vector<std::string> props_vec = {"energy", "forces"};
    auto props = c10::List<std::string>(props_vec);
    auto result = model.forward({batch_data, props, false}).toGenericDict();

    auto energy = result.at("energy_p").toTensor();
    auto forces = result.at("forces_p").toTensor();

    energy = energy * factor[0];
    forces = forces * factor[1];

    auto energy_out = energy.to(torch::kCPU, torch::kFloat64);
    auto forces_out = forces.to(torch::kCPU, torch::kFloat64).contiguous();
    double *forces_ptr = forces_out.data_ptr<double>();

    uds::OutputMessage output;
    output.n = n;
    output.energy = energy_out.item<double>();
    output.force.assign(forces_ptr, forces_ptr + 3 * n);

    return output;
}

inline auto
PrepareAminoTypes(const std::string &ini_path) -> std::vector<Amino> {
    toolkit::INI_V2 ini(ini_path);
    const std::string &info_path = ini.info_text;
    std::vector<toolkit::AtomInfo> info = toolkit::ReadSystemInfo(info_path);

    const auto res_name =
        toolkit::ExtractMember(info, &toolkit::AtomInfo::res_name);
    const auto res_idx =
        toolkit::ExtractMember(info, &toolkit::AtomInfo::res_idx);

    const std::size_t num_residues =
        *(std::max_element(res_idx.begin(), res_idx.end())) + 1;

    std::vector<std::vector<int>> frag_atom;
    frag_atom.resize(num_residues);
    for (std::size_t i = 0; i < res_idx.size(); ++i) {
        frag_atom[res_idx[i]].emplace_back(i);
    }

    std::vector<std::string> amino_names;
    for (int i = 0; i < ini.regions.size(); ++i) {
        const int res_begin = ini.regions[i].begin;
        const int res_end = ini.regions[i].end;

        for (int ii = res_begin + 1; ii <= res_end - 1; ++ii) {
            amino_names.emplace_back(res_name[frag_atom[ii].front()]);
        }

        const int num_region_res = res_end - res_begin + 1;
        for (int n = 0; n < num_region_res - 3; ++n) {
            amino_names.emplace_back("ACE_NME");
        }
    }

    std::vector<Amino> aminos;
    aminos.reserve(amino_names.size());
    for (const auto &name : amino_names) {
        // 用于比较的宏
#define CHECK_AND_PUSH(x)                                                      \
    if (name == #x) {                                                          \
        aminos.emplace_back(Amino::x);                                         \
    } else

        // 展开宏
        AMINO_LIST(CHECK_AND_PUSH)

        {
            aminos.emplace_back(Amino::ACE_NME);
        }
#undef CHECK_AND_PUSH
    }

    return aminos;
}

inline auto DumpAminos(const std::vector<Amino> &sequence) -> void {
    for (const auto t : sequence) {
        const auto ti = static_cast<int>(t);
        std::cout << AMINONAMES[ti] << "\n";
    }
    std::cout << std::flush;
}

inline auto
CountAminos(const std::vector<Amino> &sequence) -> std::vector<int> {
    std::vector<int> stats(static_cast<int>(Amino::COUNT), 0);
    for (auto a : sequence) { stats[static_cast<int>(a)]++; }

    std::cout << "Aminos: " << std::endl;
    for (int i = 0; i < stats.size(); ++i) {
        if (stats[i] > 0) {
            std::cout << AMINONAMES[i] << ": " << stats[i] << "\n";
        }
    }
    std::cout << std::flush;

    return stats;
}

inline auto PrepareModels(const std::string &model_prefix,
                          const torch::Device device,
                          const torch::ScalarType dtype)
    -> std::tuple<std::vector<torch::jit::Module>, std::vector<double>> {

    // enable the optimize of torch.script
    torch::jit::GraphOptimizerEnabledGuard guard{true};
    torch::jit::setGraphExecutorOptimize(true);

    std::vector<std::string> model_paths;
    model_paths.reserve(static_cast<int>(Amino::COUNT));
    for (const auto &name : AMINONAMES) {
        model_paths.emplace_back(model_prefix + name + ".pt");
    }

    std::vector<torch::jit::Module> models;
    std::vector<double> cutoffs;
    models.reserve(static_cast<int>(Amino::COUNT));
    cutoffs.reserve(static_cast<int>(Amino::COUNT));

    for (const auto &path : model_paths) {
        torch::jit::script::Module raw_module = torch::jit::load(path);
        const double cutoff =
            raw_module.attr("cutoff").toTensor().item<double>();
        raw_module.to(device, dtype);
        raw_module.eval();

        cutoffs.emplace_back(cutoff);
        models.emplace_back(torch::jit::optimize_for_inference(raw_module));

        std::cout << "Load Model: " << path << ", cutoff = " << cutoff
                  << std::endl;
    }

    return {models, cutoffs};
}

inline auto PrepareModelFactors()
    -> std::array<std::array<double, 2>, static_cast<int>(Amino::COUNT)> {
    auto factors =
        std::array<std::array<double, 2>, static_cast<int>(Amino::COUNT)>();

    for (std::size_t i = 0; i < factors.size(); ++i) {
        if (AMINONAMES[i] == "ACE_NME") {
            factors[i] = {toolkit::unit::HATREE2KJ,
                          toolkit::unit::HATREE_BOHR2EV_ANGSTROM *
                              toolkit::unit::EV_ANGSTROM2KJ_NANOMETER};
        } else {
            factors[i] = {toolkit::unit::EV2KJ,
                          toolkit::unit::EV_ANGSTROM2KJ_NANOMETER};
        }
    }
    return factors;
}
#endif
