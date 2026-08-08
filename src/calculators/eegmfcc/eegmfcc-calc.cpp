#include "eegmfcc-calc.h"
#include "uds.h"
#include "unit.h"

#include <utility>

#include <fstream>
#include <iomanip>

auto EEGMFCCCalculator::PrepareBasicInput(const std::vector<int> &frag_idx,
                                          const vec3 *pos, const int client_idx)
    -> std::tuple<std::vector<int>, std::vector<double>, std::vector<int>> {
    std::vector<int> idx_;
    std::vector<double> coord_;
    std::vector<int> type_;

    std::size_t total_atoms = 0;
    for (const auto idx : frag_idx) { total_atoms += frag_atom[idx].size(); }
    idx_.reserve(total_atoms);
    coord_.reserve(total_atoms * 3);
    type_.reserve(total_atoms);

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
    for (std::size_t i = 0; i < frag.size(); ++i) {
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

auto ComputePair(const double rsq, const double qq_prod, const double lj1,
                 const double lj2, const double lj3,
                 const double lj4) -> std::array<double, 2> {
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

auto EEGMFCCCalculator::ComputeCoulomb(const double rinv, const double qq_prod)
    -> std::array<double, 2> {
    const double e_coul = qq_prod * rinv;
    const double f_coul = e_coul;

    return {e_coul, f_coul};
}

constexpr double PI = 3.141592653589793;
constexpr double TWO_OVER_SQRT_PI = 1.128379167095513;

inline auto fast_erfc(double x, double expsq) -> double {
    const double p = 0.3275911;
    const double a1 = 0.254829592;
    const double a2 = -0.284496736;
    const double a3 = 1.421413741;
    const double a4 = -1.453152027;
    const double a5 = 1.061405429;

    double t = 1.0 / (1.0 + p * x);
    double poly = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))));
    return poly * expsq;
}

auto EEGMFCCCalculator::ComputeCoulombErf(const double r, const double rinv,
                                          const double qq_prod)
    -> std::array<double, 2> {

    const double x = topo.pme_alpha * r;
    const double expsq = std::exp(-x * x);
    const double erfc_val = fast_erfc(x, expsq);
    const double erf_val = 1.0 - erfc_val;

    const double prefactor = qq_prod * rinv;
    const double e_erf = prefactor * erf_val;
    const double f_erf = prefactor * (erf_val - TWO_OVER_SQRT_PI * x * expsq);

    return {e_erf, f_erf};
}

auto EEGMFCCCalculator::ComputeCoulombErfc(const double r, const double rinv,
                                           const double qq_prod)
    -> std::array<double, 2> {

    const double x = topo.pme_alpha * r;
    const double expsq = std::exp(-x * x);
    const double erfc_val = fast_erfc(x, expsq);

    const double prefactor = qq_prod * rinv;
    const double e_erfc = prefactor * erfc_val;
    const double f_erfc = prefactor * (erfc_val + TWO_OVER_SQRT_PI * x * expsq);

    return {e_erfc, f_erfc};
}

auto EEGMFCCCalculator::ComputeLj(const double r2inv, const double lj1,
                                  const double lj2, const double lj3,
                                  const double lj4) -> std::array<double, 2> {
    const double r6inv = r2inv * r2inv * r2inv;
    const double e_lj = r6inv * (lj3 * r6inv - lj4);
    const double f_lj = r6inv * (lj1 * r6inv - lj2);

    return {e_lj, f_lj};
}

auto EEGMFCCCalculator::ComputePair(const vec3 *pos, const int idxi,
                                    const int idxj, const double cutoff)
    -> std::tuple<double, std::vector<double>> {
    const double dx = pos[idxi][0] - pos[idxj][0];
    const double dy = pos[idxi][1] - pos[idxj][1];
    const double dz = pos[idxi][2] - pos[idxj][2];

    const double rsq = dx * dx + dy * dy + dz * dz;
    const double cutsq = cutoff * cutoff;
    if (rsq >= cutsq) { return {0.0, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}}; }

    const std::size_t idx = idxi * N + idxj;

    const double r = std::sqrt(rsq);
    const double rinv = 1.0 / r;
    const double r2inv = rinv * rinv;

    const auto eflj = ComputeLj(r2inv, lj1[idx], lj2[idx], lj3[idx], lj4[idx]);
    const auto efcoul = ComputeCoulomb(rinv, qq_table[idx]);

    const auto epair = eflj[0] + efcoul[0];
    const auto fpair = (eflj[1] + efcoul[1]) * r2inv;

    const double fxi = fpair * dx;
    const double fyi = fpair * dy;
    const double fzi = fpair * dz;
    const std::vector<double> forces_ = {fxi, fyi, fzi, -fxi, -fyi, -fzi};

    return std::make_tuple(epair, forces_);
}

auto DumpXYZ(const std::string &filename, const std::vector<double> &coords,
             const std::vector<int> &types) -> void {
    std::size_t n = coords.size() / 3;
    std::ofstream fout(filename);

    std::map<int, std::string> mace_type2element = {
        {6, "C"}, {1, "H"}, {7, "N"}, {8, "O"}, {15, "P"}};
    fout << n << "\n";
    fout << "Generated for debug\n";
    fout << std::fixed << std::setprecision(7);
    for (std::size_t i = 0; i < n; ++i) {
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

    auto AppendHydrogen =
        [&](std::vector<double> &coord_, std::vector<int> &type_,
            const std::array<double, 3> &H_, const int client_idx) {
            coord_.emplace_back(H_[0]);
            coord_.emplace_back(H_[1]);
            coord_.emplace_back(H_[2]);
            type_.emplace_back(client_type_map[client_idx].at(1));
        };

    auto AccumulateForces = [&force](const std::vector<double> &force_,
                                     const std::vector<int> &particles_,
                                     const double factor) {
        for (std::size_t nn = 0; nn < particles_.size(); ++nn) {
            auto idx = particles_[nn];
            double fx = factor * force_[3 * nn + 0];
            double fy = factor * force_[3 * nn + 1];
            double fz = factor * force_[3 * nn + 2];
            force[idx][0] += fx;
            force[idx][1] += fy;
            force[idx][2] += fz;
        }
    };

    double eegmfcc_energy = 0.0;
    // 对每一个regions进行处理，将其待计算的部分统一缓存

    std::vector<std::vector<std::vector<int>>> batch_particles;
    std::vector<std::vector<uds::InputMessage>> batch_input;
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
            // 准备基本的原子
            auto [particles_, coord_, type_] =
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

            DumpXYZ("./debug/capbody_" + std::to_string(ii) + ".xyz", coord_,
                    type_);
            batch_accum[client_idx].emplace_back(1);
            batch_particles[client_idx].emplace_back(std::move(particles_));
            batch_input[client_idx].push_back(
                {static_cast<uds::ui32>(type_.size()), box, type_, coord_});
        }

        // 对 concap进行处理
        for (int ii = res_begin + 1; ii <= res_end - 2; ++ii) {
            auto [particles_, coord_, type_] =
                PrepareBasicInput({ii, ii + 1}, pos, client_idx);
            const auto h_prev = AddPrevHydrogen(pos, ii, ii - 1);
            const auto h_post = AddPostHydrogen(pos, ii + 1, ii + 2);
            AppendHydrogen(coord_, type_, h_prev, client_idx);
            AppendHydrogen(coord_, type_, h_post, client_idx);

            DumpXYZ("./debug/concap_" + std::to_string(ii) + ".xyz", coord_,
                    type_);
            batch_accum[client_idx].emplace_back(-1);
            batch_particles[client_idx].emplace_back(std::move(particles_));
            batch_input[client_idx].push_back(
                {static_cast<uds::ui32>(type_.size()), box, type_, coord_});
        }
    }

    for (int i = 0; i < num_clients; ++i) {
        const int client_fd = connections[i];
        double client_energy = 0.0;

        if (!uds::Sendui32(client_fd, "SERVER", uds::STATUS_NORMAL)) break;
        if (!uds::Sendui32(client_fd, "SERVER",
                           static_cast<uds::ui32>(batch_input[i].size())))
            break;
        for (int nn = 0; nn < batch_input[i].size(); ++nn) {
            uds::server::SendInput(client_fd, std::move(batch_input[i][nn]));
        }

        for (int nn = 0; nn < batch_input[i].size(); ++nn) {
            uds::OutputMessage output;
            uds::server::ReceiveOutput(client_fd, output);

            client_energy += output.energy * batch_accum[i][nn];
            if (!need_force or batch_particles[i].empty()) continue;
            AccumulateForces(output.force, batch_particles[i][nn],
                             batch_accum[i][nn]);
        }
        eegmfcc_energy += client_energy;
    }

    double pair_energy = 0.0;
    for (int k = 0; k < exclusion.size(); ++k) {
        const auto &exclude = exclusion[k];
        const std::vector<int> particles_ = {exclude[0], exclude[1]};

        const auto [energy_, force_] =
            ComputePair(pos, exclude[0], exclude[1], cutoff);
        pair_energy -= energy_;
        AccumulateForces(force_, particles_, -1);
    }
    eegmfcc_energy += pair_energy;

    if (need_energy == false) eegmfcc_energy = 0.0;
    return eegmfcc_energy;
}
