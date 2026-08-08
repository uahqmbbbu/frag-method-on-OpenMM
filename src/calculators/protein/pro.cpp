#include "pro.h"

#include <iomanip>

auto ProteinCalculator::PrepareBasicInput(const vec3 *pos,
                                          const std::vector<int> &pep,
                                          const int client_idx)
    -> std::tuple<std::vector<int>, std::vector<double>, std::vector<int>> {

    std::vector<int> idx_;
    std::vector<double> coord_;
    std::vector<int> type_;

    std::size_t total_atoms = pep.size();
    idx_.reserve(total_atoms);
    coord_.reserve(total_atoms * 3);
    type_.reserve(total_atoms);

    for (const auto atom : pep) {
        idx_.emplace_back(atom);
        coord_.emplace_back(pos[atom][0]);
        coord_.emplace_back(pos[atom][1]);
        coord_.emplace_back(pos[atom][2]);
        type_.emplace_back(maptype[client_idx][atom]);
    }

    return std::make_tuple(idx_, coord_, type_);
}

auto ProteinCalculator::AddHydrogen(const vec3 pos_main, const vec3 pos_con,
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

auto DumpXYZ(const std::string &filename, const std::vector<double> &coords,
             const std::vector<int> &types) -> void {
    std::size_t n = coords.size() / 3;
    std::ofstream fout(filename);

    std::map<int, std::string> hotpp_type2element = {
        {0, "H"}, {1, "C"}, {2, "N"}, {3, "O"}, {4, "S"}};
    fout << n << "\n";
    fout << "Generated for debug\n";
    fout << std::fixed << std::setprecision(7);
    for (std::size_t i = 0; i < n; ++i) {
        int t = types[i];
        std::string elem = hotpp_type2element[t];
        fout << elem << " "
             << coords[3 * i + 0] * toolkit::unit::NANOMETER2ANGSTROM << " "
             << coords[3 * i + 1] * toolkit::unit::NANOMETER2ANGSTROM << " "
             << coords[3 * i + 2] * toolkit::unit::NANOMETER2ANGSTROM << "\n";
    }
}

auto ProteinCalculator::ComputeCoulomb(const double rinv, const double qq_prod)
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

auto ProteinCalculator::ComputeCoulombErf(const double r, const double rinv,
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

auto ProteinCalculator::ComputeCoulombErfc(const double r, const double rinv,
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

auto ProteinCalculator::ComputeLj(const double r2inv, const double lj1,
                                  const double lj2, const double lj3,
                                  const double lj4) -> std::array<double, 2> {
    const double r6inv = r2inv * r2inv * r2inv;
    const double e_lj = r6inv * (lj3 * r6inv - lj4);
    const double f_lj = r6inv * (lj1 * r6inv - lj2);

    return {e_lj, f_lj};
}

auto ProteinCalculator::ComputePair(const vec3 *pos, const int idxi,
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

    // clang-format off
    /*
    std::cout << std::left << std::setw(4) << idxi + 1 << " "
              << std::left << std::setw(4) << idxj + 1 << " "
              << std::fixed << std::right << std::setw(5) << std::setprecision(3) << r * toolkit::unit::NANOMETER2ANGSTROM << " "
              << std::right << std::setw(12) << std::setprecision(7) << -eflj[0] / toolkit::unit::KCAL2KJ
              << std::right << std::setw(12) << std::setprecision(7) << -efcoul[0] / toolkit::unit::KCAL2KJ
              << std::endl;
    */
    // clang-format on

    return std::make_tuple(epair, forces_);
}

auto ProteinCalculator::Execute(const std::vector<double> &box,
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

    double protein_energy = 0.0;

    std::vector<std::vector<std::vector<int>>> batch_particles;
    std::vector<std::vector<uds::InputMessage>> batch_input;
    std::vector<std::vector<int>> batch_accum;
    batch_particles.resize(num_clients);
    batch_input.resize(num_clients);
    batch_accum.resize(num_clients);

    for (int i = 0; i < regions.size(); ++i) {
        const int client_idx = regions[i].client_index;

        // 先peptides
        const auto &peps = peptides[i];
        const auto &peps_addhs = peptides_addh[i];
        for (int ii = 0; ii < peps.size(); ++ii) {
            auto [particles_, coord_, type_] =
                PrepareBasicInput(pos, peps[ii], client_idx);
            // 输出对应碎片要补上的氢
            for (const auto &addh : peps_addhs[ii]) {
                // root确定，把con都补上
                const int r = addh.root;
                for (auto c : addh.con) {
                    const auto h = AddHydrogen(pos[r], pos[c], addh.blength);
                    AppendHydrogen(coord_, type_, h, client_idx);
                }
            }

            DumpXYZ("./debug/pep-" + std::to_string(ii) + ".xyz", coord_,
                    type_);

            batch_accum[client_idx].emplace_back(1);
            batch_particles[client_idx].emplace_back(std::move(particles_));
            batch_input[client_idx].push_back(
                {static_cast<uds::ui32>(type_.size()), box, type_, coord_});
        }

        // 再ace nmes
        const auto &ans = acenmes[i];
        const auto &ans_addhs = acenmes_addh[i];
        for (int ii = 0; ii < ans.size(); ++ii) {
            auto [particles_, coord_, type_] =
                PrepareBasicInput(pos, ans[ii], client_idx);

            for (const auto &addh : ans_addhs[ii]) {
                const int r = addh.root;
                for (auto c : addh.con) {
                    const auto h = AddHydrogen(pos[r], pos[c], addh.blength);
                    AppendHydrogen(coord_, type_, h, client_idx);
                }
            }

            DumpXYZ("./debug/an-" + std::to_string(ii) + ".xyz", coord_, type_);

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
        protein_energy += client_energy;
    }

    double pair_energy = 0.0;
    // _Pragma("omp parallel for simd reduction(+:pair_energy)")
    for (int k = 0; k < interaction.size(); ++k) {
        const auto &exclude = interaction[k];
        const std::vector<int> particles_ = {exclude[0], exclude[1]};

        const auto [energy_, force_] =
            ComputePair(pos, exclude[0], exclude[1], cutoff);
        pair_energy -= energy_;
        AccumulateForces(force_, particles_, -1);
    }
    protein_energy += pair_energy;

    if (need_energy == false) protein_energy = 0.0;
    return protein_energy;
}
