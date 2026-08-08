#pragma once
#ifndef EEGMFCC_HPC_H
#define EEGMFCC_HPC_H

#include "calculator.h"
#include "eegmfcc-mace.h"
#include "info.h"
#include "unit.h"

#include <torch/script.h>

#include <iostream>

#include <algorithm>
#include <cmath>

class EEGMFCCHPC : public Calculator {
  public:
    EEGMFCCHPC(const toolkit::INIsetup &ini_outside,
               const toolkit::Topology &topo_outside);
    ~EEGMFCCHPC();

    auto Initialize() -> void override;
    auto Execute(const std::vector<double> &box, const double *pos_ptr,
                 double *force_ptr, bool need_energy, bool need_force)
        -> double override;

  private:
    toolkit::INIsetup ini;
    toolkit::Topology topo;

    std::vector<std::vector<int>> maptype;
    auto Pre_Map() -> void;

    std::vector<std::string> names;
    std::vector<std::vector<int>> res_atom;
    std::vector<std::vector<std::vector<int>>> client_particles;
    std::vector<std::vector<std::vector<std::array<int, 3>>>> client_addh;
    std::vector<std::vector<int>> client_reduce;
    auto Pre_Frag() -> void;

    enum class HBond { CH, OH };
    auto Find_Atom_in_Names(const int res_idx, const std::string &name) -> int;
    auto Add_Prev_H(const int idx_main, const int idx_prev)
        -> std::array<int, 3>;
    auto Add_Post_H(const int idx_main, const int idx_post)
        -> std::array<int, 3>;

    std::vector<double> ex_qq;
    std::vector<double> ex_lj1;
    std::vector<double> ex_lj2;
    std::vector<double> ex_lj3;
    std::vector<double> ex_lj4;
    auto Pre_LJ_Coul() -> void;

    const std::vector<std::string> &client_models = ini.client_models;
    auto Pre_Model() -> void;
    std::vector<CalcBuffer> buffers;
};

inline EEGMFCCHPC::EEGMFCCHPC(const toolkit::INIsetup &ini_outside,
                              const toolkit::Topology &topo_outside)
    : ini(ini_outside), topo(topo_outside) {}

inline EEGMFCCHPC::~EEGMFCCHPC() {}

inline auto EEGMFCCHPC::Initialize() -> void {
    Pre_Map();
    Pre_Frag();
    Pre_LJ_Coul();
    Pre_Model();
    std::cout << "SUCCESS: Initialize EEGMFCC HP Calculator." << std::endl;
}

inline auto EEGMFCCHPC::Pre_Map() -> void {
    const auto &client_type_map = ini.client_type_map;
    maptype.resize(client_type_map.size());
    for (const auto t : topo.type) {
        for (int i = 0; i < client_type_map.size(); ++i) {
            maptype[i].emplace_back(client_type_map[i].at(t));
        }
    }

    std::cout << "SUCCESS: Pre_Map types!" << std::endl;
}

inline auto EEGMFCCHPC::Find_Atom_in_Names(const int res_idx,
                                           const std::string &name) -> int {
    const auto &res = res_atom[res_idx];
    for (std::size_t i = 0; i < res.size(); ++i) {
        if (names[res[i]] == name) return res[i];
    }
    throw std::runtime_error("Atom " + name + " not found in frag " +
                             std::to_string(res_idx));
}

inline auto EEGMFCCHPC::Add_Prev_H(const int idx_main, const int idx_prev)
    -> std::array<int, 3> {
    const int atom_main = Find_Atom_in_Names(idx_main, "OP3");
    const int atom_prev = Find_Atom_in_Names(idx_prev, "C3'");
    return {atom_main, atom_prev, static_cast<int>(HBond::OH)};
}

inline auto EEGMFCCHPC::Add_Post_H(const int idx_main, const int idx_post)
    -> std::array<int, 3> {
    const int atom_main = Find_Atom_in_Names(idx_main, "C3'");
    const int atom_post = Find_Atom_in_Names(idx_post, "OP3");
    return {atom_main, atom_post, static_cast<int>(HBond::CH)};
}

inline auto EEGMFCCHPC::Pre_Frag() -> void {
    const auto &regions = ini.regions;
    const auto &residues = topo.res_idx;
    names = topo.names;

    const std::size_t num_residues =
        *(std::max_element(residues.begin(), residues.end())) + 1;
    res_atom.resize(num_residues);

    for (std::size_t i = 0; i < residues.size(); ++i) {
        auto res = residues[i];
        if (names[i] == "O3'") {
            bool flag = true;
            for (const auto region : regions) {
                if (residues[i] == region.end) {
                    flag = false;
                    break;
                }
            }

            if (flag) {
                res++;
                names[i] = "OP3";
            }
        }
        res_atom[res].emplace_back(i);
    }

    // 已知各residue所含原子，可提前分块
    for (int rg_it = 0; rg_it < regions.size(); ++rg_it) {
        const int rg_begin = regions[rg_it].begin;
        const int rg_end = regions[rg_it].end;
        const int client_idx = regions[rg_it].client_index;

        for (int ii = rg_begin + 1; ii <= rg_end - 1; ++ii) {
            std::vector<int> _particles;

            for (const auto idx : {ii - 1, ii, ii + 1}) {
                const auto &res = res_atom[idx];
                for (const auto atom : res) { _particles.emplace_back(atom); }
            }
            client_particles[client_idx].push_back(std::move(_particles));

            std::vector<std::array<int, 3>> _addh;
            if (ii != rg_begin + 1) {
                _addh.emplace_back(Add_Post_H(ii - 1, ii - 2));
            }
            if (ii != rg_end - 1) {
                _addh.emplace_back(Add_Post_H(ii + 1, ii + 2));
            }
            client_addh[client_idx].push_back(std::move(_addh));

            client_reduce[client_idx].emplace_back(1);
        }

        for (int ii = rg_begin + 1; ii < rg_end - 2; ++ii) {
            std::vector<int> _particles;

            for (const auto idx : {ii, ii + 1}) {
                const auto &res = res_atom[idx];
                for (const auto atom : res) { _particles.emplace_back(atom); }
            }
            client_particles[client_idx].push_back(std::move(_particles));

            std::vector<std::array<int, 3>> _addh;
            _addh.emplace_back(Add_Post_H(ii, ii - 1));
            _addh.emplace_back(Add_Post_H(ii + 1, ii + 2));
            client_addh[client_idx].push_back(std::move(_addh));

            client_reduce[client_idx].emplace_back(-1);
        }
    }

    std::cout << "SUCCESS: Pre_Frag regions!" << std::endl;
}

inline auto EEGMFCCHPC::Pre_LJ_Coul() -> void {
    const auto &regions = ini.regions;

    std::vector<std::array<int, 2>> exclusion;

    for (std::size_t i = 0; i < regions.size(); ++i) {
        const int res_begin = regions[i].begin;
        const int res_end = regions[i].end;

        for (int ii = res_begin; ii <= res_end - 1; ++ii) {
            const auto &res_i = res_atom[ii];
            for (int jj = ii + 1; jj <= ii + 2 and jj <= res_end; ++jj) {
                const auto &res_j = res_atom[jj];
                for (auto atom_i : res_i) {
                    for (auto atom_j : res_j) {
                        exclusion.push_back({atom_i, atom_j});
                    }
                }
            }
        }
    }

    std::vector<double> qq_table;
    std::vector<double> lj1;
    std::vector<double> lj2;
    std::vector<double> lj3;
    std::vector<double> lj4;

    const int N = topo.n;
    const auto &charges = topo.charge;
    qq_table.resize(N * N);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            qq_table[i * N + j] = qq_table[j * N + i] =
                charges[i] * charges[j] * toolkit::unit::HATREE2KJ /
                toolkit::unit::NANOMETER2BOHR;
        }
    }

    const auto &epsilon = topo.epsilon;
    const auto &sigma = topo.sigma;
    lj1.resize(N * N);
    lj2.resize(N * N);
    lj3.resize(N * N);
    lj4.resize(N * N);
    _Pragma("omp simd") for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            const long idx1 = i * N + j;
            const long idx2 = j * N + i;

            const double epsilon_ij = std::sqrt(epsilon[i] * epsilon[j]);
            const double sigma_ij = (sigma[i] + sigma[j]) / 2;
            const double sigma2 = sigma_ij * sigma_ij;
            const double sigma6 = sigma2 * sigma2 * sigma2;
            const double sigma12 = sigma6 * sigma6;
            lj3[idx1] = lj3[idx2] = 4.0 * epsilon_ij * sigma12;
            lj4[idx1] = lj4[idx2] = 4.0 * epsilon_ij * sigma6;
            lj1[idx1] = lj1[idx2] = 24.0 * 2.0 * epsilon_ij * sigma12;
            lj2[idx1] = lj2[idx2] = 24.0 * epsilon_ij * sigma6;
        }
    }

    _Pragma("omp simd") for (int i = 0; i < topo.expair.size(); ++i) {
        const auto p1 = topo.expair[i][0];
        const auto p2 = topo.expair[i][1];
        const auto chargeProd = topo.expair_charge_prod[i];
        const auto epsilon = topo.expair_epsilon[i];
        const auto sigma = topo.expair_sigma[i];

        const long idx1 = p1 * N + p2;
        const long idx2 = p2 * N + p1;
        qq_table[idx1] = qq_table[idx2] = chargeProd *
                                          toolkit::unit::HATREE2KJ /
                                          toolkit::unit::NANOMETER2BOHR;
        const double sigma2 = sigma * sigma;
        const double sigma6 = sigma2 * sigma2 * sigma2;
        const double sigma12 = sigma6 * sigma6;
        lj3[idx1] = lj3[idx2] = 4.0 * epsilon * sigma12;
        lj4[idx1] = lj4[idx2] = 4.0 * epsilon * sigma6;
        lj1[idx1] = lj1[idx2] = 24.0 * 2.0 * epsilon * sigma12;
        lj2[idx1] = lj2[idx2] = 24.0 * epsilon * sigma6;
    }

    ex_qq.resize(exclusion.size());
    ex_lj1.resize(exclusion.size());
    ex_lj2.resize(exclusion.size());
    ex_lj3.resize(exclusion.size());
    ex_lj4.resize(exclusion.size());

    for (std::size_t i = 0; i < exclusion.size(); ++i) {
        const auto p1 = exclusion[i][0];
        const auto p2 = exclusion[i][1];
        const long idx = p1 * N + p2;
        ex_qq[i] = qq_table[idx];
        ex_lj1[i] = lj1[idx];
        ex_lj2[i] = lj2[idx];
        ex_lj3[i] = lj3[idx];
        ex_lj4[i] = lj4[idx];
    }

    std::cout << "SUCCESS: Pre_LJ_Coul matrixes!" << std::endl;
}

inline auto EEGMFCCHPC::Pre_Model() -> void {
    buffers.clear();
    buffers.reserve(client_models.size());

    for (const auto &path : client_models) {
        try {
            buffers.emplace_back(path, torch::kCUDA, torch::kFloat32, 32);
            std::cout << "Load Model: " << path << " SUCCESS.\n";
        } catch (const c10::Error &e) {
            std::cerr << "Load Model: " << path << " FAIL.\n";
            return;
        }
    }
}

#endif
