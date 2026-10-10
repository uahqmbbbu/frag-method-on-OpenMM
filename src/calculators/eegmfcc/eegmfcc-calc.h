#pragma once
#ifndef EEGMFCC_CALC_UDS_H
#define EEGMFCC_CALC_UDS_H

#include "calculator.h"
#include "info.h"
#include "ini.h"
#include "nonbonded-calc.h"
#include "uds.h"
#include "unit.h"

#include <vector>

#include <algorithm>
#include <cmath>

// 帽氢: 坐标 + 力链式回传所需的锚点信息
// x_H = x_main + (length/r)(x_con - x_main), r = |x_con - x_main|
struct CapHydrogen {
    std::array<double, 3> coord;
    int main_atom;
    int con_atom;
    double length;
};

class EEGMFCCCalculator : public Calculator {
  public:
    EEGMFCCCalculator(const toolkit::INI_V2 &ini_outside,
                      const toolkit::Topology &topo_outside);
    ~EEGMFCCCalculator();

    auto Initialize() -> void override;
    auto Execute(const std::vector<double> &box, const double *pos_ptr,
                 double *force_ptr, bool need_energy,
                 bool need_force) -> double override;

  private:
    // ini_v2 中得到
    toolkit::INI_V2 ini;
    const std::vector<toolkit::Region> regions = ini.regions;
    const int &num_clients = ini.num_clients;
    const std::string &client_socket = ini.client_socket;
    const std::vector<std::map<int, int>> client_type_map = ini.client_type_map;

    const bool pbc = ini.pbc;
    const toolkit::NonbondedMethod nonbonded_method = ini.nonbonded;
    const double cutoff = ini.cutoff;
    const double cutsq = cutoff * cutoff;
    nonbonded::PairFunction pair_function = nonbonded::ComputePairAll;
    auto InitNonbonded() -> void;

    // topo中得到
    toolkit::Topology topo;
    std::size_t N;
    std::vector<std::string> names = topo.names;
    const std::vector<int> &residues = topo.res_idx;
    const std::vector<int> &type = topo.type;
    const std::vector<double> &charges = topo.charge;
    const std::vector<double> &epsilon = topo.epsilon;
    const std::vector<double> &sigma = topo.sigma;

    const std::vector<std::array<int, 2>> &expair = topo.expair;
    const std::vector<double> &expair_charge_prod = topo.expair_charge_prod;
    const std::vector<double> &expair_epsilon = topo.expair_epsilon;
    const std::vector<double> &expair_sigma = topo.expair_sigma;

    int listen_fd;
    std::vector<int> connections;
    auto InitClient() -> void;

    std::vector<double> qq_table;
    std::vector<double> lj1;
    std::vector<double> lj2;
    std::vector<double> lj3;
    std::vector<double> lj4;
    auto PreCalc() -> void;

    std::vector<std::vector<int>> maptype;
    auto PreMap() -> void;

    std::vector<std::vector<int>> frag_atom;
    std::vector<std::array<int, 2>> exclusion;
    auto PreFrag() -> void;

    // 正式计算
    auto PrepareBasicInput(const std::vector<int> &frag_idx, const vec3 *pos,
                           const int client_idx)
        -> std::tuple<std::vector<int>, std::vector<double>, std::vector<int>>;
    auto FindAtominNames(const int frag_idx, const std::vector<int> &frag,
                         const std::string name) -> int;
    auto AddHydrogen(const vec3 pos_main, const vec3 pos_con,
                     const double length) -> std::array<double, 3>;
    auto AddPrevHydrogen(const vec3 *pos, const int res_main,
                         const int res_prev) -> CapHydrogen;
    auto AddPostHydrogen(const vec3 *pos, const int res_main,
                         const int res_post) -> CapHydrogen;

    // coul/lj
    auto ComputePair(const vec3 *pos, const int idxi,
                     const int idxj) -> std::tuple<double, std::vector<double>>;
};

inline EEGMFCCCalculator::EEGMFCCCalculator(
    const toolkit::INI_V2 &ini_outside, const toolkit::Topology &topo_outside)
    : ini(ini_outside), topo(topo_outside) {}

inline EEGMFCCCalculator::~EEGMFCCCalculator() {
    std::cout << "SERVER: job finish, close listen and clients." << std::endl;
    for (const int c : connections) {
        uds::Sendui32(c, "SERVER", uds::STATUS_TERMINAL);
    }
    for (const int c : connections) { close(c); }
    close(listen_fd);
}

inline auto EEGMFCCCalculator::Initialize() -> void {
    InitNonbonded();
    InitClient();
    PreFrag();
    PreCalc();
    PreMap();
    std::cout << "Initialized EEGMFCCCalculator." << std::endl;
};

inline auto EEGMFCCCalculator::InitNonbonded() -> void {
    switch (nonbonded_method) {
    case toolkit::NonbondedMethod::NoCutoff:
    case toolkit::NonbondedMethod::LJPME:
        pair_function = nonbonded::ComputePairAll;
        break;
    case toolkit::NonbondedMethod::CutoffNonPeriodic:
    case toolkit::NonbondedMethod::CutoffPeriodic:
        pair_function = nonbonded::ComputePairCutoff;
        break;
    case toolkit::NonbondedMethod::Ewald:
    case toolkit::NonbondedMethod::PME:
        pair_function = nonbonded::ComputePairEwaldPme;
        break;
    }
}

inline auto EEGMFCCCalculator::InitClient() -> void {
    const int listen_fd = uds::server::StartServer(client_socket);
    if (listen_fd < 0) return;

    for (int i = 0; i < num_clients; ++i) {
        const int connection = uds::server::AcceptConnection(listen_fd);
        uds::ui32 client_status;
        uds::Receiveui32(connection, "SERVER", client_status);
        if (client_status != uds::STATUS_NORMAL) return;
        connections.emplace_back(connection);
        std::cout << "Client " << i << " connected and initialized."
                  << std::endl;
    }
}

inline auto EEGMFCCCalculator::PreFrag() -> void {
    const std::size_t num_residues =
        *(std::max_element(residues.begin(), residues.end())) + 1;
    frag_atom.resize(num_residues);
    for (std::size_t i = 0; i < residues.size(); ++i) {
        auto res = residues[i];
        if (names[i] == "O3'") {
            bool flag = true;
            for (const auto &region : regions) {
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
        frag_atom[res].emplace_back(i);
    }

    // 根据frag_atom和regions中最大一个的编号来知道需计算范围中有多少原子
    std::size_t max_global_idx = 0;
    for (std::size_t i = 0; i < regions.size(); ++i) {
        for (int ii = regions[i].begin; ii <= regions[i].end; ++ii) {
            for (auto atom_global_idx : frag_atom[ii]) {
                max_global_idx = std::max(
                    max_global_idx, static_cast<std::size_t>(atom_global_idx));
            }
        }
    }
    N = max_global_idx + 1;

    for (std::size_t i = 0; i < regions.size(); ++i) {
        int res_begin = regions[i].begin;
        int res_end = regions[i].end;

        // 残基内
        for (int ii = res_begin; ii <= res_end; ++ii) {
            // std::cout << "Remove: " << ii << std::endl;
            const auto &fragi = frag_atom[ii];
            for (int ni = 0; ni < fragi.size(); ++ni) {
                for (int nj = ni + 1; nj < fragi.size(); ++nj) {
                    exclusion.push_back({fragi[ni], fragi[nj]});
                }
            }
        }

        // 残基间
        for (int ii = res_begin; ii <= res_end - 1; ++ii) {
            for (int jj = ii + 1; jj <= ii + 2 and jj <= res_end; ++jj) {
                // std::cout << "Remove: " << ii << " " << jj << std::endl;
                const auto &fragi = frag_atom[ii];
                const auto &fragj = frag_atom[jj];
                for (auto atomi : fragi) {
                    for (auto atomj : fragj) {
                        exclusion.push_back({atomi, atomj});
                    }
                }
            }
        }

        // 去除掉i与i+3...的，看是否为0
        /*
        for (int ii = res_begin; ii <= res_end - 3; ++ii) {
            for (int jj = ii + 3; jj <= res_end; ++jj) {
                std::cout << "Remove: " << ii << " " << jj << std::endl;
                const auto &fragi = frag_atom[ii];
                const auto &fragj = frag_atom[jj];
                for (auto atomi : fragi) {
                    for (auto atomj : fragj) {
                        exclusion.push_back({atomi, atomj});
                    }
                }
            }
        }
        */
    }
    std::cout << "PreFraged regions." << std::endl;
}

inline auto EEGMFCCCalculator::PreCalc() -> void {
    qq_table.resize(N * N);
    _Pragma("omp parallel for") for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = i; j < N; ++j) {
            const double value = charges[i] * charges[j] *
                                 toolkit::unit::HATREE2KJ /
                                 toolkit::unit::NANOMETER2BOHR;
            qq_table[i * N + j] = value;
            if (i != j) { qq_table[j * N + i] = value; }
        }
    }

    lj1.resize(N * N);
    lj2.resize(N * N);
    lj3.resize(N * N);
    lj4.resize(N * N);
    _Pragma("omp parallel for") for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = i; j < N; ++j) {
            const double epsilon_ij = std::sqrt(epsilon[i] * epsilon[j]);
            const double sigma_ij = (sigma[i] + sigma[j]) / 2;
            const double sigma2 = sigma_ij * sigma_ij;
            const double sigma6 = sigma2 * sigma2 * sigma2;
            const double sigma12 = sigma6 * sigma6;

            const int idx1 = i * N + j;
            const int idx2 = j * N + i;

            const double lj3_val = 4.0 * epsilon_ij * sigma12;
            const double lj4_val = 4.0 * epsilon_ij * sigma6;
            const double lj1_val = 24.0 * 2.0 * epsilon_ij * sigma12;
            const double lj2_val = 24.0 * epsilon_ij * sigma6;

            lj3[idx1] = lj3_val;
            lj4[idx1] = lj4_val;
            lj1[idx1] = lj1_val;
            lj2[idx1] = lj2_val;
            if (i != j) {
                lj3[idx2] = lj3_val;
                lj4[idx2] = lj4_val;
                lj1[idx2] = lj1_val;
                lj2[idx2] = lj2_val;
            }
        }
    }

    _Pragma("omp parallel for") for (int i = 0; i < topo.expair.size(); ++i) {
        const auto p1 = topo.expair[i][0];
        const auto p2 = topo.expair[i][1];
        if (p1 >= N or p2 >= N) continue;

        const auto chargeProd = topo.expair_charge_prod[i];
        const auto epsilon = topo.expair_epsilon[i];
        const auto sigma = topo.expair_sigma[i];

        const int idx1 = p1 * N + p2;
        const int idx2 = p2 * N + p1;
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
    std::cout << "PreCalced coulomb/lj matrixes." << std::endl;
}

inline auto EEGMFCCCalculator::PreMap() -> void {
    maptype.resize(client_type_map.size());
    for (int i = 0; i < client_type_map.size(); ++i) {
        maptype[i].resize(N);
        for (std::size_t t = 0; t < N; ++t) {
            maptype[i][t] = client_type_map[i].at(type[t]);
        }
    }
    std::cout << "PreMapped types." << std::endl;
}
#endif
