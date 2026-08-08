#pragma once
#ifndef PRO_CALC_H
#define PRO_CALC_H

#include "calculator.h"
#include "info.h"
#include "ini.h"
#include "uds.h"
#include "unit.h"

#include <vector>

#include <algorithm>
#include <cmath>

class ProteinCalculator : public Calculator {
  public:
    ProteinCalculator(const toolkit::INI_V2 &ini_outside,
                      const toolkit::Topology &topo_outide);
    ~ProteinCalculator();

    auto Initialize() -> void override;
    auto Execute(const std::vector<double> &box, const double *pos_ptr,
                 double *force_ptr, bool need_energy,
                 bool need_force) -> double override;

  private:
    toolkit::INI_V2 ini;
    const std::vector<toolkit::Region> regions = ini.regions;
    const int &num_clients = ini.num_clients;
    const std::string &client_socket = ini.client_socket;
    const std::vector<std::map<int, int>> client_type_map = ini.client_type_map;

    const bool pbc = ini.pbc;
    const double cutoff = ini.cutoff;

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

    const double CHLength = 0.109;
    const double NHLength = 0.101;
    struct GhostH {
        int root;
        std::vector<int> con;
        double blength;
    };

    std::vector<std::vector<std::vector<int>>> peptides;
    std::vector<std::vector<std::vector<GhostH>>> peptides_addh;
    std::vector<std::vector<std::vector<int>>> acenmes;
    std::vector<std::vector<std::vector<GhostH>>> acenmes_addh;
    auto PreFrag() -> void;

    std::vector<std::array<int, 2>> interaction;
    auto PreInteractionMatrix() -> void;

    auto FindAtominNames(const int frag_idx, const std::vector<int> &frag,
                         const std::string name) -> int;

    // 正式计算
    auto PrepareBasicInput(const vec3 *pos, const std::vector<int> &pep,
                           const int client_idx)
        -> std::tuple<std::vector<int>, std::vector<double>, std::vector<int>>;
    auto AddHydrogen(const vec3 pos_main, const vec3 pos_con,
                     const double length) -> std::array<double, 3>;

    // coul/lj
    auto
    ComputePair(const vec3 *pos, const int idxi, const int idxj,
                const double cutoff) -> std::tuple<double, std::vector<double>>;

    auto ComputeCoulomb(const double rinv,
                        const double qq_prod) -> std::array<double, 2>;
    auto ComputeCoulombErf(const double r, const double rinv,
                           const double qq_prod) -> std::array<double, 2>;
    auto ComputeCoulombErfc(const double r, const double rinv,
                            const double qq_prod) -> std::array<double, 2>;
    auto ComputeLj(const double r2inv, const double lj1, const double lj2,
                   const double lj3, const double lj4) -> std::array<double, 2>;
};

inline ProteinCalculator::ProteinCalculator(
    const toolkit::INI_V2 &ini_outside, const toolkit::Topology &topo_outside)
    : ini(ini_outside), topo(topo_outside) {}

inline ProteinCalculator::~ProteinCalculator() {
    std::cout << "SERVER: job finish, close listen and clients." << std::endl;
    for (const int c : connections) {
        uds::Sendui32(c, "SERVER", uds::STATUS_TERMINAL);
    }
    for (const int c : connections) { close(c); }
    close(listen_fd);
}

inline auto ProteinCalculator::Initialize() -> void {
    InitClient();
    PreFrag();
    PreCalc();
    PreMap();
    PreInteractionMatrix();
    std::cout << "Initialized ProteinCalculator." << std::endl;
};

inline auto ProteinCalculator::InitClient() -> void {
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

inline auto ProteinCalculator::PreFrag() -> void {
    // 分块方法参考论文
    const std::size_t num_residues =
        *(std::max_element(residues.begin(), residues.end())) + 1;

    frag_atom.resize(num_residues);
    for (std::size_t i = 0; i < residues.size(); ++i) {
        frag_atom[residues[i]].emplace_back(i);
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
    std::cout << "Region size: " << N << std::endl;

    peptides.resize(regions.size());
    peptides_addh.resize(regions.size());
    acenmes.resize(regions.size());
    acenmes_addh.resize(regions.size());
    // 已知每个residue有哪一些原子，找特定原子
    // 1. 确定每一个分块实原子的有哪一些
    // 2. 确定每一个分块加氢两面的原子有哪一些

    for (int i = 0; i < regions.size(); ++i) {
        const int res_begin = regions[i].begin;
        const int res_end = regions[i].end;
        const int num_region_res = res_end - res_begin + 1;

        peptides[i].resize(num_region_res - 2);
        peptides_addh[i].resize(num_region_res - 2);
        acenmes[i].resize(num_region_res - 3);
        acenmes_addh[i].resize(num_region_res - 3);

        // 常规1-6, 0开始即0-5, 遍历范围1-4
        // 两头分别是ACE和NME的封端，都跳过
        for (int ii = res_begin + 1; ii <= res_end - 1; ++ii) {
            const auto &res_prev = frag_atom[ii - 1];
            const auto &res_main = frag_atom[ii];
            const auto &res_post = frag_atom[ii + 1];

            // ii 从1开始，第一个必为0
            auto &pep = peptides[i][ii - 1];
            auto &pep_h = peptides_addh[i][ii - 1];

            if (ii == res_begin + 1) {
                // 头部特例
                pep.insert(pep.end(), res_prev.begin(), res_prev.end());
            } else {
                // 上一个残基作ACE封端，原子C,O,CA,HA
                pep.emplace_back(FindAtominNames(ii - 1, res_prev, "C"));
                pep.emplace_back(FindAtominNames(ii - 1, res_prev, "O"));
                pep.emplace_back(FindAtominNames(ii - 1, res_prev, "CA"));

                // 上一个残基连在CA上的HA,CB,N
                // 找不到HA的情况：GLY，有HA2和HA3取代HA和CA
                if (FindAtominNames(ii - 1, res_prev, "HA") == -999) {
                    std::cout << "Indicate frag " << ii - 1 << " a GLY."
                              << std::endl;
                    pep_h.emplace_back(
                        GhostH{FindAtominNames(ii - 1, res_prev, "CA"),
                               {FindAtominNames(ii - 1, res_prev, "HA2"),
                                FindAtominNames(ii - 1, res_prev, "HA3"),
                                FindAtominNames(ii - 1, res_prev, "N")},
                               CHLength});
                } else {
                    pep_h.emplace_back(
                        GhostH{FindAtominNames(ii - 1, res_prev, "CA"),
                               {FindAtominNames(ii - 1, res_prev, "HA"),
                                FindAtominNames(ii - 1, res_prev, "CB"),
                                FindAtominNames(ii - 1, res_prev, "N")},
                               CHLength});
                }
            }

            // 本残基加入全部
            pep.insert(pep.end(), res_main.begin(), res_main.end());

            if (ii == res_end - 1) {
                // 尾部特例
                pep.insert(pep.end(), res_post.begin(), res_post.end());
            } else {
                // 下一个残基作NME封端，原子N,H,CA,HA
                pep.emplace_back(FindAtominNames(ii + 1, res_post, "CA"));
                pep.emplace_back(FindAtominNames(ii + 1, res_post, "N"));

                // 下一个残基连在N上的H
                // 找不到的情况：PRO，CD取代H
                if (FindAtominNames(ii + 1, res_post, "H") == -999) {
                    std::cout << "Indicate frag " << ii + 1 << " a PRO."
                              << std::endl;
                    pep_h.emplace_back(
                        GhostH{FindAtominNames(ii + 1, res_post, "N"),
                               {FindAtominNames(ii + 1, res_post, "CD")},
                               NHLength});
                } else {
                    pep.emplace_back(FindAtominNames(ii + 1, res_post, "H"));
                }

                // 下一个残基连在CA上的HA,CB,C
                if (FindAtominNames(ii + 1, res_post, "HA") == -999) {
                    std::cout << "Indicate frag " << ii + 1 << " a GLY."
                              << std::endl;
                    pep_h.emplace_back(
                        GhostH{FindAtominNames(ii + 1, res_post, "CA"),
                               {FindAtominNames(ii + 1, res_post, "HA2"),
                                FindAtominNames(ii + 1, res_post, "HA3"),
                                FindAtominNames(ii + 1, res_post, "C")},
                               CHLength});
                } else {
                    pep_h.emplace_back(
                        GhostH{FindAtominNames(ii + 1, res_post, "CA"),
                               {FindAtominNames(ii + 1, res_post, "HA"),
                                FindAtominNames(ii + 1, res_post, "CB"),
                                FindAtominNames(ii + 1, res_post, "C")},
                               CHLength});
                }
            }

            // 为序号-2供NME方原子
            if (ii != res_begin + 1) {
                acenmes[i][ii - 2].emplace_back(
                    FindAtominNames(ii, res_main, "CA"));
                acenmes[i][ii - 2].emplace_back(
                    FindAtominNames(ii, res_main, "N"));

                if (FindAtominNames(ii, res_main, "H") == -999) {
                    std::cout << "Indicate frag " << ii << " a PRO."
                              << std::endl;
                    acenmes_addh[i][ii - 2].emplace_back(
                        GhostH{FindAtominNames(ii, res_main, "N"),
                               {FindAtominNames(ii, res_main, "CD")},
                               NHLength});
                } else {
                    acenmes[i][ii - 2].emplace_back(
                        FindAtominNames(ii, res_main, "H"));
                }

                if (FindAtominNames(ii, res_main, "HA") == -999) {
                    std::cout << "Indicate frag " << ii << " a GLY."
                              << std::endl;
                    acenmes_addh[i][ii - 2].emplace_back(
                        GhostH{FindAtominNames(ii, res_main, "CA"),
                               {FindAtominNames(ii, res_main, "HA2"),
                                FindAtominNames(ii, res_main, "HA3"),
                                FindAtominNames(ii, res_main, "C")},
                               CHLength});
                } else {
                    acenmes_addh[i][ii - 2].emplace_back(
                        GhostH{FindAtominNames(ii, res_main, "CA"),
                               {FindAtominNames(ii, res_main, "HA"),
                                FindAtominNames(ii, res_main, "CB"),
                                FindAtominNames(ii, res_main, "C")},
                               CHLength});
                }
            }

            // 为序号-1供ACE方原子
            if (ii != res_end - 1) {
                acenmes[i][ii - 1].emplace_back(
                    FindAtominNames(ii, res_main, "C"));
                acenmes[i][ii - 1].emplace_back(
                    FindAtominNames(ii, res_main, "O"));
                acenmes[i][ii - 1].emplace_back(
                    FindAtominNames(ii, res_main, "CA"));

                if (FindAtominNames(ii, res_main, "HA") == -999) {
                    std::cout << "Indicate frag " << ii << " a GLY."
                              << std::endl;
                    acenmes_addh[i][ii - 1].emplace_back(
                        GhostH{FindAtominNames(ii, res_main, "CA"),
                               {FindAtominNames(ii, res_main, "HA2"),
                                FindAtominNames(ii, res_main, "HA3"),
                                FindAtominNames(ii, res_main, "N")},
                               CHLength});
                } else {
                    acenmes_addh[i][ii - 1].emplace_back(
                        GhostH{FindAtominNames(ii, res_main, "CA"),
                               {FindAtominNames(ii, res_main, "HA"),
                                FindAtominNames(ii, res_main, "CB"),
                                FindAtominNames(ii, res_main, "N")},
                               CHLength});
                }
            }
        }
    }

    std::cout << "PreFraged regions." << std::endl;
}

inline auto ProteinCalculator::PreCalc() -> void {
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

inline auto ProteinCalculator::PreMap() -> void {
    maptype.resize(client_type_map.size());
    for (int i = 0; i < client_type_map.size(); ++i) {
        maptype[i].resize(N);
        for (std::size_t t = 0; t < N; ++t) {
            maptype[i][t] = client_type_map[i].at(type[t]);
        }
    }
    std::cout << "PreMapped types." << std::endl;
}

inline auto ProteinCalculator::FindAtominNames(const int frag_idx,
                                               const std::vector<int> &frag,
                                               const std::string name) -> int {
    for (std::size_t i = 0; i < frag.size(); ++i) {
        if (names[frag[i]] == name) return frag[i];
    }
    std::cout << name << " not found in residue " << frag_idx
              << ", return -999." << std::endl;
    return -999;
}

inline auto ProteinCalculator::PreInteractionMatrix() -> void {
    // 相互作用矩阵
    std::vector<std::vector<int>> interaction_matrix;
    interaction_matrix.assign(N, std::vector<int>(N, 0));

    auto AddInteraction = [](std::vector<std::vector<int>> &matrix,
                             const std::vector<int> &particles,
                             const int factor) -> void {
        for (std::size_t iti = 0; iti < particles.size() - 1; ++iti) {
            for (std::size_t itj = iti + 1; itj < particles.size(); ++itj) {
                auto [low, high] = std::minmax(particles[iti], particles[itj]);
                matrix[low][high] += factor;
            }
        }
    };

    for (int i = 0; i < regions.size(); ++i) {
        const auto &peps = peptides[i];
        for (int ii = 0; ii < peps.size(); ++ii) {
            AddInteraction(interaction_matrix, peps[ii], 1);
        }

        const auto &ans = acenmes[i];
        for (int ii = 0; ii < ans.size(); ++ii) {
            AddInteraction(interaction_matrix, ans[ii], -1);
        }
    }

    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            if (interaction_matrix[i][j] == 1) {
                interaction.push_back({i, j});
            }
        }
    }

    std::cout << "PreInteracted." << std::endl;
}
#endif
