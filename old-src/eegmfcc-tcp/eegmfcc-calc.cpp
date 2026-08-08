#include "eegmfcc-calc.h"
#include "unit.h"
#define SERVER_CLIENT_CXX_IMPLEMENT
#include "ipc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <utility>

#include <fstream>
#include <iomanip>

EEGMFCCCalculator::EEGMFCCCalculator(const toolkit::INIsetup &ini_outside,
                                     const toolkit::Topology &topo_outside)
    : ini(ini_outside), topo(topo_outside) {}

EEGMFCCCalculator::~EEGMFCCCalculator() {
    std::cout << "SERVER: job finish, close listen and clients." << std::endl;
    close(listen_fd);
    for (const int c : connections) {
        ipc::Sendui32(c, "SERVER", ipc::STATUS_TERMINAL);
    }
    for (const int c : connections) { close(c); }
}

auto EEGMFCCCalculator::Initialize() -> void {
    InitClient();
    PreCalc();
    PreMap();
    PreFrag();
    std::cout << "SUCCESS: Initialize EEGMFCCCalculator." << std::endl;
};

auto EEGMFCCCalculator::InitClient() -> void {
    const ipc::ui8 local_endian = ipc::LocalEndianness();
    listen_fd = ipc::server::StartServer(port);
    if (listen_fd < 0) return;

    for (int i = 0; i < num_clients; ++i) {
        const int connection = ipc::server::AcceptConnection(listen_fd);
        ipc::SetTCPNoDelay(connection, "SERVER");
        if (!ipc::server::SendInitConfig(
                connection, {local_endian, true, static_cast<ipc::ui32>(i),
                             static_cast<ipc::ui32>(model_threads[i]),
                             static_cast<ipc::ui32>(client_models[i].size()),
                             client_models[i]}))
            return;

        ipc::ui32 client_status;
        ipc::Receiveui32(connection, "SERVER", client_status);
        if (client_status != ipc::STATUS_NORMAL) return;
        connections.emplace_back(connection);
    }
}

auto EEGMFCCCalculator::PreCalc() -> void {
    qq_table.resize(N * N);
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            qq_table[i * N + j] = qq_table[j * N + i] =
                charges[i] * charges[j] * toolkit::unit::HATREE2KJ /
                toolkit::unit::NANOMETER2BOHR;
        }
    }

    lj1.resize(N * N);
    lj2.resize(N * N);
    lj3.resize(N * N);
    lj4.resize(N * N);
    _Pragma("omp simd") for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            const int idx1 = i * N + j;
            const int idx2 = j * N + i;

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
    std::cout << "SUCCESS: PreCalc matrixes!" << std::endl;
}

auto EEGMFCCCalculator::PreMap() -> void {
    maptype.resize(client_type_map.size());
    for (const auto t : type) {
        for (int i = 0; i < client_type_map.size(); ++i) {
            maptype[i].emplace_back(client_type_map[i].at(t));
        }
    }

    std::cout << "SUCCESS: PreMap types!" << std::endl;
}

auto EEGMFCCCalculator::PreFrag() -> void {
    const size_t num_residues =
        *(std::max_element(residues.begin(), residues.end())) + 1;
    frag_atom.resize(num_residues);
    for (size_t i = 0; i < residues.size(); ++i) {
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

    exclusion.resize(regions.size());
    for (size_t i = 0; i < regions.size(); ++i) {
        int res_begin = regions[i].begin;
        int res_end = regions[i].end;

        for (int ii = res_begin; ii <= res_end - 1; ++ii) {
            const auto &frag_i = frag_atom[ii];
            for (int jj = ii + 1; jj <= ii + 2 and jj <= res_end; ++jj) {
                const auto &frag_j = frag_atom[jj];
                for (auto atom_i : frag_i) {
                    for (auto atom_j : frag_j) {
                        exclusion[i].push_back({atom_i, atom_j});
                    }
                }
            }
        }
    }
    std::cout << "SUCCESS: PreFrag regions!" << std::endl;
}

auto EEGMFCCCalculator::PrepareBasicInput(const std::vector<int> &frag_idx,
                                          const vec3 *pos, const int client_idx)
    -> std::tuple<std::vector<int>, std::vector<double>, std::vector<int>> {
    std::vector<int> idx_;
    std::vector<double> coord_;
    std::vector<int> type_;

    for (const auto idx : frag_idx) {
        const auto &frag = frag_atom[idx];
        for (const auto atom : frag) {
            idx_.emplace_back(atom);
            coord_.emplace_back(pos[atom][0]);
            coord_.emplace_back(pos[atom][1]);
            coord_.emplace_back(pos[atom][2]);
            type_.emplace_back(maptype[client_idx][atom]);
        }
    }

    return std::make_tuple(idx_, coord_, type_);
}

auto EEGMFCCCalculator::FindAtominNames(const int frag_idx,
                                        const std::vector<int> &frag,
                                        const std::string name) -> int {
    for (size_t i = 0; i < frag.size(); ++i) {
        if (names[frag[i]] == name) return frag[i];
    }
    throw std::runtime_error("Atom " + name + " not found in frag " +
                             std::to_string(frag_idx));
}

auto EEGMFCCCalculator::AddHydrogen(const vec3 pos_main, const vec3 pos_con,
                                    const double length)
    -> std::array<double, 3> {
    double dx = pos_con[0] - pos_main[0];
    double dy = pos_con[1] - pos_main[1];
    double dz = pos_con[2] - pos_main[2];

    double distance = std::sqrt(dx * dx + dy * dy + dz * dz);

    double change_x = dx * length / distance;
    double change_y = dy * length / distance;
    double change_z = dz * length / distance;

    return {pos_main[0] + change_x, pos_main[1] + change_y,
            pos_main[2] + change_z};
}

auto EEGMFCCCalculator::AddPrevHydrogen(const vec3 *pos, const int res_main,
                                        const int res_prev)
    -> std::array<double, 3> {
    auto &frag_main = frag_atom[res_main];
    auto &frag_prev = frag_atom[res_prev];

    // 找到两个残基中对应的原子
    const int atom_main = FindAtominNames(res_main, frag_main, "OP3");
    const int atom_prev = FindAtominNames(res_prev, frag_prev, "C3'");
    const vec3 pos_main = pos[atom_main];
    const vec3 pos_prev = pos[atom_prev];

    const double OHLength = 0.098;
    return AddHydrogen(pos_main, pos_prev, OHLength);
}

auto EEGMFCCCalculator::AddPostHydrogen(const vec3 *pos, const int res_main,
                                        const int res_post)
    -> std::array<double, 3> {
    auto &frag_main = frag_atom[res_main];
    auto &frag_post = frag_atom[res_post];

    const int atom_main = FindAtominNames(res_main, frag_main, "C3'");
    const int atom_post = FindAtominNames(res_post, frag_post, "OP3");
    const vec3 pos_main = pos[atom_main];
    const vec3 pos_post = pos[atom_post];

    const double CHLength = 0.109;
    return AddHydrogen(pos_main, pos_post, CHLength);
}

auto EEGMFCCCalculator::ComputePair(const double rsq, const double qq_prod,
                                    const double lj1, const double lj2,
                                    const double lj3, const double lj4)
    -> std::array<double, 2> {
    const double r2inv = 1.0 / rsq;
    const double r6inv = r2inv * r2inv * r2inv;

    const double e_coul = qq_prod * sqrt(r2inv);
    const double f_coul = e_coul;

    const double e_lj = r6inv * (lj3 * r6inv - lj4);
    const double f_lj = r6inv * (lj1 * r6inv - lj2);

    const double epair = e_coul + e_lj;
    const double fpair = (f_coul + f_lj) * r2inv;
    return {epair, fpair};
}

auto EEGMFCCCalculator::ComputePairNoCutoff(const vec3 *pos, const int idxi,
                                            const int idxj, const double cutoff)
    -> std::tuple<bool, double, std::vector<double>> {
    const double dx = pos[idxi][0] - pos[idxj][0];
    const double dy = pos[idxi][1] - pos[idxj][1];
    const double dz = pos[idxi][2] - pos[idxj][2];
    const double rsq = dx * dx + dy * dy + dz * dz;

    const size_t idx = idxi * N + idxj;
    const auto efpair =
        ComputePair(rsq, qq_table[idx], lj1[idx], lj2[idx], lj3[idx], lj4[idx]);
    const double &epair = efpair[0];
    const double &fpair = efpair[1];

    const double fxi = fpair * dx;
    const double fyi = fpair * dy;
    const double fzi = fpair * dz;
    const std::vector<double> coord_ = {fxi, fyi, fzi, -fxi, -fyi, -fzi};

    return std::make_tuple(true, epair, coord_);
}

auto EEGMFCCCalculator::ComputePairCutoff(const vec3 *pos, const int idxi,
                                          const int idxj, const double cutoff)
    -> std::tuple<bool, double, std::vector<double>> {
    const double dx = pos[idxi][0] - pos[idxj][0];
    const double dy = pos[idxi][1] - pos[idxj][1];
    const double dz = pos[idxi][2] - pos[idxj][2];
    const double rsq = dx * dx + dy * dy + dz * dz;
    if (rsq > cutoff * cutoff) {
        std::vector<double> force_ = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        return std::make_tuple(false, 0.0, force_);
    }

    const size_t idx = idxi * N + idxj;
    const auto efpair =
        ComputePair(rsq, qq_table[idx], lj1[idx], lj2[idx], lj3[idx], lj4[idx]);
    const double &epair = efpair[0];
    const double &fpair = efpair[1];

    const double fxi = fpair * dx;
    const double fyi = fpair * dy;
    const double fzi = fpair * dz;
    const std::vector<double> coord_ = {fxi, fyi, fzi, -fxi, -fyi, -fzi};

    return std::make_tuple(true, epair, coord_);
}

auto DumpXYZ(const std::string &filename, const std::vector<double> &coords,
             const std::vector<int> &types) -> void {
    size_t n = coords.size() / 3;
    std::ofstream fout(filename);

    std::map<int, std::string> mace_type2element = {
        {6, "C"}, {1, "H"}, {7, "N"}, {8, "O"}, {15, "P"}};
    fout << n << "\n";
    fout << "Generated for debug\n";
    fout << std::fixed << std::setprecision(7);
    for (size_t i = 0; i < n; ++i) {
        int t = types[i];
        std::string elem = mace_type2element[t];
        fout << elem << " "
             << coords[3 * i + 0] * toolkit::unit::NANOMETER2ANGSTROM << " "
             << coords[3 * i + 1] * toolkit::unit::NANOMETER2ANGSTROM << " "
             << coords[3 * i + 2] * toolkit::unit::NANOMETER2ANGSTROM << "\n";
    }
}

auto EEGMFCCCalculator::Execute(const std::vector<double> &box,
                                const double *pos_ptr, double *force_ptr,
                                bool need_energy, bool need_force) -> double {
    const vec3 *pos = reinterpret_cast<const vec3 *>(pos_ptr);
    vec3 *force = reinterpret_cast<vec3 *>(force_ptr);

    /*
    for (int i = 0; i < topo.n; ++i) {
        std::cout << "[" << force[i][0] << ", " << force[i][1] << ", " <<
    force[i][2] << "]"
                  << std::endl;
    }
    */

    double x_sum = 0.0;
    double y_sum = 0.0;
    double z_sum = 0.0;
    double frag_x_sum = 0.0;
    double frag_y_sum = 0.0;
    double frag_z_sum = 0.0;

    auto AppendHydrogen =
        [&](std::vector<double> &coord_, std::vector<int> &type_,
            const std::array<double, 3> &H_, const int client_idx) {
            coord_.emplace_back(H_[0]);
            coord_.emplace_back(H_[1]);
            coord_.emplace_back(H_[2]);
            type_.emplace_back(client_type_map[client_idx].at(1));
        };

    auto AccumulateForces = [&](const std::vector<double> &force_,
                                std::vector<int> &particles_,
                                const double factor) {
        const std::size_t n = particles_.size();
        _Pragma("omp simd") for (size_t nn = 0; nn < particles_.size(); ++nn) {
            auto idx = particles_[nn];
            double fx = factor * force_[3 * nn + 0];
            double fy = factor * force_[3 * nn + 1];
            double fz = factor * force_[3 * nn + 2];
            force[idx][0] += fx;
            force[idx][1] += fy;
            force[idx][2] += fz;
            x_sum += fx;
            y_sum += fy;
            z_sum += fz;
        }
    };

    double eegmfcc_energy = 0.0;
    // 对每一个regions进行处理，将其待计算的部分统一缓存

    std::vector<std::vector<std::vector<int>>> batch_particles;
    std::vector<std::vector<ipc::InputMessage>> batch_input;
    std::vector<std::vector<int>> batch_accum;
    batch_particles.resize(num_clients);
    batch_input.resize(num_clients);
    batch_accum.resize(num_clients);

    for (int i = 0; i < regions.size(); ++i) {
        const int res_begin = regions[i].begin;
        const int res_end = regions[i].end;
        const int client_idx = regions[i].client_index;

        // 对regions中的 mainbody进行处理
        for (int ii = res_begin + 1; ii <= res_end - 1; ++ii) {
            std::vector<int> particles_;
            std::vector<double> coord_;
            std::vector<int> type_;

            // 准备基本的原子
            std::tie(particles_, coord_, type_) =
                PrepareBasicInput({ii - 1, ii, ii + 1}, pos, client_idx);

            // 加氢
            if (ii != res_begin + 1) {
                const auto h_prev = AddPrevHydrogen(pos, ii - 1, ii - 2);
                AppendHydrogen(coord_, type_, h_prev, client_idx);
            }
            if (ii != res_end - 1) {
                const auto h_post = AddPostHydrogen(pos, ii + 1, ii + 2);
                AppendHydrogen(coord_, type_, h_post, client_idx);
            }

            // DumpXYZ("./debug/capbody_" + std::to_string(ii) + ".xyz", coord_,
            // type_);
            batch_accum[client_idx].emplace_back(1);
            batch_particles[client_idx].emplace_back(std::move(particles_));
            batch_input[client_idx].push_back(
                {static_cast<ipc::ui32>(type_.size()), box, type_, coord_});
        }

        // 对 concap进行处理
        for (int ii = res_begin + 1; ii <= res_end - 2; ++ii) {
            std::vector<int> particles_;
            std::vector<double> coord_;
            std::vector<int> type_;

            std::tie(particles_, coord_, type_) =
                PrepareBasicInput({ii, ii + 1}, pos, client_idx);
            const auto h_prev = AddPrevHydrogen(pos, ii, ii - 1);
            const auto h_post = AddPostHydrogen(pos, ii + 1, ii + 2);
            AppendHydrogen(coord_, type_, h_prev, client_idx);
            AppendHydrogen(coord_, type_, h_post, client_idx);

            // DumpXYZ("./debug/concap_" + std::to_string(ii) + ".xyz", coord_,
            // type_);
            batch_accum[client_idx].emplace_back(-1);
            batch_particles[client_idx].emplace_back(std::move(particles_));
            batch_input[client_idx].push_back(
                {static_cast<ipc::ui32>(type_.size()), box, type_, coord_});
        }

        double pair_energy = 0.0;
        auto ComputeAtomPairCutoff = [&](const int atom_i, const int atom_j) {
            std::vector<int> particles_ = {atom_i, atom_j};
            bool addon;
            double energy_;
            std::vector<double> force_;
            std::tie(addon, energy_, force_) =
                ComputePairCutoff(pos, atom_i, atom_j, cutoff);

            if (addon == false) return;
            pair_energy -= energy_;
            AccumulateForces(force_, particles_, -1);
        };

        for (int k = 0; k < exclusion[i].size(); ++k) {
            const auto &exclude = exclusion[i][k];
            ComputeAtomPairCutoff(exclude[0], exclude[1]);
        }
        eegmfcc_energy += pair_energy;
    }

    for (int i = 0; i < num_clients; ++i) {
        const int client_fd = connections[i];
        double client_energy = 0.0;

        if (!ipc::Sendui32(client_fd, "SERVER", ipc::STATUS_NORMAL)) break;
        if (!ipc::Sendui32(client_fd, "SERVER",
                           static_cast<ipc::ui32>(batch_input[i].size())))
            break;
        for (int nn = 0; nn < batch_input[i].size(); ++nn) {
            ipc::server::SendInput(client_fd, std::move(batch_input[i][nn]));
        }

        for (int nn = 0; nn < batch_input[i].size(); ++nn) {
            ipc::OutputMessage output;
            ipc::server::ReceiveOutput(client_fd, output);
            client_energy += output.energy * batch_accum[i][nn];

            if (!need_force or batch_particles[i].empty()) continue;
            AccumulateForces(output.force, batch_particles[i][nn],
                             batch_accum[i][nn]);

            /*
            for (int ee = 0; ee < batch_particles[nn].size(); ++ee) {
                frag_x_sum += output.force[3 * ee + 0] * batch_accum[nn] *
                              toolkit::unit::EV_ANGSTROM2HATREE_BOHR;
                frag_y_sum += output.force[3 * ee + 1] * batch_accum[nn] *
                              toolkit::unit::EV_ANGSTROM2HATREE_BOHR;
                frag_z_sum += output.force[3 * ee + 2] * batch_accum[nn] *
                              toolkit::unit::EV_ANGSTROM2HATREE_BOHR;
            }
            */
        }
        eegmfcc_energy += client_energy;
    }

    if (need_energy == false) eegmfcc_energy = 0.0;

    /*
    std::cout << "frag+pair sum = ["
              << x_sum / toolkit::unit::HATREE2KJ /
    toolkit::unit::NANOMETER2BOHR << ", "
              << y_sum / toolkit::unit::HATREE2KJ /
    toolkit::unit::NANOMETER2BOHR << ", "
              << z_sum / toolkit::unit::HATREE2KJ /
    toolkit::unit::NANOMETER2BOHR << "]\n"
              << std::flush;
    std::cout << "prue frag sum = [" << frag_x_sum << ", " << frag_y_sum << ", "
    << frag_z_sum
              << "]\n"
              << std::flush;
    */

    /*
    const auto begin = std::chrono::high_resolution_clock::now();
    const auto end = std::chrono::high_resolution_clock::now();
    std::cout << "INFO: Command Time: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(end -
    begin).count() << " ms"
              << std::endl;
    */

    return eegmfcc_energy;
}
