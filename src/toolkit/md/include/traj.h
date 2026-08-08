#pragma once
#ifndef TRAJ_H_
#define TRAJ_H_

#include <string>
#include <vector>

#include <fstream>

#include <openmm/State.h>
#include <openmm/System.h>

namespace toolkit {
namespace traj {
enum class Format { XYZ, ExtXYZ, DCD };

class TrajWriter {
  public:
    TrajWriter(const std::string &filename, const Format traj_format,
               const std::vector<int> &types_in, const bool pbc_condition)
        : trajname(filename), format(traj_format), types(types_in),
          pbc(pbc_condition) {
        natoms = types.size();
        if (format == Format::DCD) {
            filestream.open(filename, std::ios::binary);
            DCDHead();
            SetUnitCell(pbc_condition);
            dcdx.resize(natoms);
            dcdy.resize(natoms);
            dcdz.resize(natoms);
        } else {
            filestream.open(filename);
            Type2Element();
        }
    }

    ~TrajWriter() = default;

    auto WriteFrame(const OpenMM::State &state, const int step) -> void {
        if (format == Format::DCD) {
            DCDFrame(state);
        } else if (format == Format::XYZ) {
            XYZ(state, step);
        } else if (format == Format::ExtXYZ) {
            ExtXYZ(state, step);
        }
    }

  private:
    std::string trajname;
    std::ofstream filestream;
    Format format;

    int32_t natoms;
    int32_t frame_count = 0;

    std::vector<int> types;
    std::vector<std::string> elements;
    auto Type2Element() -> void;

    bool pbc = false;
    auto SetUnitCell(bool enable) -> void;

    auto XYZ(const OpenMM::State &state, const int step) -> void;
    auto ExtXYZ(const OpenMM::State &state, const int step) -> void;

    std::vector<float> dcdx, dcdy, dcdz;
    auto DCDHead() -> void;
    auto DCDFrame(const OpenMM::State &state) -> void;
};
} // namespace traj
} // namespace toolkit
#endif
