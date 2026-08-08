#include "unit.h"

#include "traj.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <openmm/State.h>

using OpenMM::Vec3;

namespace toolkit {
namespace traj {
auto TrajWriter::Type2Element() -> void {
    static const std::map<int, std::string> type2element = {
        {1, "H"},   {6, "C"},  {7, "N"},   {8, "O"},
        {11, "Na"}, {15, "P"}, {17, "Cl"}, {19, "K"}};

    elements.reserve(types.size());
    for (const auto t : types) {
        try {
            elements.emplace_back(type2element.at(t));
        } catch (const std::out_of_range &) { elements.emplace_back("X"); }
    }
}

auto TrajWriter::SetUnitCell(bool enable) -> void {
    pbc = enable;
    if (format == Format::DCD && filestream.is_open()) {
        auto current_pos = filestream.tellp();
        // DCD Header 偏移量计算:
        // 4 (84字节标记) + 4 ("CORD") + 10 * 4 (前10个icontrol整数) = 48
        filestream.seekp(48);
        int32_t flag = enable ? 1 : 0;
        filestream.write(reinterpret_cast<const char *>(&flag), 4);
        filestream.seekp(current_pos); // 跳回原位
    }
}

auto TrajWriter::XYZ(const OpenMM::State &state, const int step) -> void {
    const std::vector<Vec3> &positions = state.getPositions();
    std::size_t n = positions.size();
    filestream << n << "\n";
    filestream << "step " << step << std::fixed;
    const double ep = state.getPotentialEnergy() / unit::EV2KJ;
    const double ek = state.getKineticEnergy() / unit::EV2KJ;
    const double et = ep + ek;
    filestream << "  "
               << "Ek: " << std::setw(12) << std::setprecision(7) << ek << " eV"
               << "  "
               << "Ep: " << std::setw(12) << std::setprecision(7) << ep << " eV"
               << "  "
               << "Et: " << std::setw(12) << std::setprecision(7) << et << " eV"
               << "\n";

    for (std::size_t i = 0; i < n; ++i) {
        // clang-format off
        filestream << std::setw(3) << std::left
            << elements[i]
            << std::setw(12) << std::right << std::setprecision(7)
            << positions[i][0] * unit::NANOMETER2ANGSTROM << " "
            << std::setw(12) << std::right << std::setprecision(7)
            << positions[i][1] * unit::NANOMETER2ANGSTROM << " "
            << std::setw(12) << std::right << std::setprecision(7)
            << positions[i][2] * unit::NANOMETER2ANGSTROM << "\n";
        // clang-format on
    }
    filestream << std::flush;
}

auto TrajWriter::ExtXYZ(const OpenMM::State &state, const int step) -> void {
    const std::vector<Vec3> &positions = state.getPositions();
    const std::vector<Vec3> &forces = state.getForces();
    std::size_t n = positions.size();
    filestream << n << "\n";
    filestream << "step " << step << std::fixed;
    const double ep = state.getPotentialEnergy() / unit::EV2KJ;
    const double ek = state.getKineticEnergy() / unit::EV2KJ;
    const double et = ep + ek;
    filestream << "  "
               << "Ek: " << std::setw(12) << std::setprecision(7) << ek << " eV"
               << "  "
               << "Ep: " << std::setw(12) << std::setprecision(7) << ep << " eV"
               << "  "
               << "Et: " << std::setw(12) << std::setprecision(7) << et << " eV"
               << "\n";

    for (std::size_t i = 0; i < n; ++i) {
        // clang-format off
        filestream << std::setw(3) << std::left
            << elements[i]
            << std::setw(12) << std::right << std::setprecision(7)
            << positions[i][0] * unit::NANOMETER2ANGSTROM << " "
            << std::setw(12) << std::right << std::setprecision(7)
            << positions[i][1] * unit::NANOMETER2ANGSTROM << " "
            << std::setw(12) << std::right << std::setprecision(7)
            << positions[i][2] * unit::NANOMETER2ANGSTROM << " "
            << std::setw(12) << std::right << std::setprecision(7)
            << forces[i][0] * unit::KJ_NANOMETER2EV_ANGSTROM << " "
            << std::setw(12) << std::right << std::setprecision(7)
            << forces[i][1] * unit::KJ_NANOMETER2EV_ANGSTROM << " "
            << std::setw(12) << std::right << std::setprecision(7)
            << forces[i][2] * unit::KJ_NANOMETER2EV_ANGSTROM << "\n";
        // clang-format on
    }
    filestream << std::flush;
}

auto TrajWriter::DCDHead() -> void {
    // Record 1: Control Info
    int32_t icontrol[20] = {0};
    icontrol[0] = 0;   // 帧数
    icontrol[1] = 1;   // istart
    icontrol[2] = 1;   // nsavc
    icontrol[8] = 0;   // 自由原子数
    icontrol[19] = 24; // version

    int32_t b84 = 84;
    filestream.write(reinterpret_cast<const char *>(&b84), 4);
    filestream.write("CORD", 4);
    filestream.write(reinterpret_cast<const char *>(icontrol), 80);
    filestream.write(reinterpret_cast<const char *>(&b84), 4);

    // Record 2: Title Block (2x80 chars)
    int32_t ntitle = 2;
    char title[160] = {0};
    std::snprintf(title, 80, "meika Trajectory DCD Writer");
    std::snprintf(title + 80, 80, "Frame range applied");

    int32_t b164 = 164;
    filestream.write(reinterpret_cast<const char *>(&b164), 4);
    filestream.write(reinterpret_cast<const char *>(&ntitle), 4);
    filestream.write(title, 160);
    filestream.write(reinterpret_cast<const char *>(&b164), 4);

    // Record 3: Atoms
    int32_t b4 = 4;
    filestream.write(reinterpret_cast<const char *>(&b4), 4);
    filestream.write(reinterpret_cast<const char *>(&natoms), 4);
    filestream.write(reinterpret_cast<const char *>(&b4), 4);
}

auto TrajWriter::DCDFrame(const OpenMM::State &state) -> void {
    if (pbc) {
        Vec3 a, b, c;
        state.getPeriodicBoxVectors(a, b, c);

        // 计算长度并转换为埃
        double la = std::sqrt(a.dot(a)) * unit::NANOMETER2ANGSTROM;
        double lb = std::sqrt(b.dot(b)) * unit::NANOMETER2ANGSTROM;
        double lc = std::sqrt(c.dot(c)) * unit::NANOMETER2ANGSTROM;

        double cos_alpha = (lb * lc > 0) ? (b.dot(c) / (lb * lc)) : 0.0;
        double cos_beta = (la * lc > 0) ? (a.dot(c) / (la * lc)) : 0.0;
        double cos_gamma = (la * lb > 0) ? (a.dot(b) / (la * lb)) : 0.0;

        double unitcell[6] = {la, cos_gamma, lb, cos_beta, cos_alpha, lc};

        int32_t b48 = 48;
        filestream.write(reinterpret_cast<const char *>(&b48), 4);
        filestream.write(reinterpret_cast<const char *>(unitcell), 48);
        filestream.write(reinterpret_cast<const char *>(&b48), 4);
    }

    const std::vector<Vec3> &positions = state.getPositions();
    for (int i = 0; i < natoms; ++i) {
        dcdx[i] =
            static_cast<float>(positions[i][0] * unit::NANOMETER2ANGSTROM);
        dcdy[i] =
            static_cast<float>(positions[i][1] * unit::NANOMETER2ANGSTROM);
        dcdz[i] =
            static_cast<float>(positions[i][2] * unit::NANOMETER2ANGSTROM);
    }

    auto write_rec = [this](const float *data) {
        int32_t b = natoms * 4;
        filestream.write(reinterpret_cast<const char *>(&b), 4);
        filestream.write(reinterpret_cast<const char *>(data), b);
        filestream.write(reinterpret_cast<const char *>(&b), 4);
    };

    write_rec(dcdx.data());
    write_rec(dcdy.data());
    write_rec(dcdz.data());

    frame_count++;
    // 更新 Header 中的帧数
    auto current_pos = filestream.tellp();
    filestream.seekp(8);
    filestream.write(reinterpret_cast<const char *>(&frame_count), 4);
    filestream.seekp(current_pos);
}
} // namespace traj
} // namespace toolkit
