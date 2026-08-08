#pragma once
#ifndef MD_H_
#define MD_H_

#include "ini.h"
#include "prepare.h"
#include "reporter.h"
#include "title.h"
#include "traj.h"
#include "unit.h"

#include <openmm/Context.h>
#include <openmm/Integrator.h>
#include <openmm/State.h>

#include <openmm/LocalEnergyMinimizer.h>

#include <algorithm> // 必须包含
#include <cctype>    // 基础字符处理

#include <chrono>
#include <iomanip>
#include <iostream>

namespace toolkit {
namespace md {
inline auto OutputConfig(OpenMM::State &state,
                         const std::vector<int> &types) -> void {
    traj::TrajWriter traj("current-state.extxyz", traj::Format::ExtXYZ, types,
                          false);
    traj.WriteFrame(state, 1);
}

inline auto SinglePoint(OpenMM::Integrator *integrator,
                        OpenMM::Context &context,
                        const std::vector<int> &types) -> void {
    title::SinglePoint();

    traj::TrajWriter traj("single-point.extxyz", traj::Format::ExtXYZ, types,
                          false);

    std::cout << std::fixed << std::setprecision(7);
    std::cout << "Frag MLP Energy: "
              << context.getState(OpenMM::State::Energy, false, 1 << 1)
                         .getPotentialEnergy() /
                     toolkit::unit::HATREE2KJ
              << std::endl;
    std::cout << "Bond/Angle/Dihedral Energy: "
              << context.getState(OpenMM::State::Energy, false, 1 << 2)
                         .getPotentialEnergy() /
                     toolkit::unit::HATREE2KJ
              << std::endl;
    std::cout << "Nonbonded Energy: "
              << context.getState(OpenMM::State::Energy, false, 1 << 3)
                         .getPotentialEnergy() /
                     toolkit::unit::HATREE2KJ
              << std::endl;
    std::cout << "CMMotionRemover Energy: "
              << context.getState(OpenMM::State::Energy, false, 1 << 4)
                         .getPotentialEnergy() /
                     toolkit::unit::HATREE2KJ
              << std::endl;

    const OpenMM::State state =
        context.getState(OpenMM::State::Energy | OpenMM::State::Positions |
                         OpenMM::State::Forces);
    const OpenMM::System &system = context.getSystem();
    const double system_mass = prepare::GetSystemMass(system);

    std::cout << reporter::Log(state, system, 1, 0, system_mass);
    traj.WriteFrame(state, 1);
    std::cout << std::endl;
}

inline auto Dynamics(OpenMM::Integrator *integrator, OpenMM::Context &context,
                     const INI_V2 &ini, const std::vector<int> &types) -> void {
    title::Dynamics();

    std::string tf = ini.traj_format;
    std::transform(tf.begin(), tf.end(), tf.begin(),
                   [](unsigned char c) { return std::tolower(c); });

    traj::Format fo;
    if (tf == "dcd") fo = traj::Format::DCD;
    if (tf == "extxyz") fo = traj::Format::ExtXYZ;
    if (tf == "xyz") fo = traj::Format::XYZ;
    traj::TrajWriter traj(ini.traj, fo, types, ini.pbc);

    // 能量最小化
    if (ini.minimize) {
        double tolerance = 10.0;
        int max_iteration = 10000;
        std::cout << "Minimizing..." << std::endl;
        OpenMM::LocalEnergyMinimizer::minimize(context, tolerance,
                                               max_iteration);
        std::cout << "Minimize Success." << std::endl;
    }

    // 模拟
    std::cout << "Running Dynamics" << std::endl;

    for (int i = 0; i < ini.steps; i += ini.interval) {
        const auto begin = std::chrono::high_resolution_clock::now();
        integrator->step(ini.interval);
        const auto end = std::chrono::high_resolution_clock::now();
        const auto duration = end - begin;
        const double seconds = std::chrono::duration<double>(duration).count();

        const OpenMM::State state = context.getState(
            OpenMM::State::Energy | OpenMM::State::Positions |
                OpenMM::State::Velocities | OpenMM::State::Forces |
                OpenMM::State::Parameters,
            true);
        const OpenMM::System &system = context.getSystem();
        const double system_mass = prepare::GetSystemMass(system);

        traj.WriteFrame(state, i + ini.interval);
        reporter::Restart(&state, ini.restart);
        std::cout << reporter::Log(state, system, i + ini.interval, seconds,
                                   system_mass);
        std::cout << std::endl;
    }
}
} // namespace md
} // namespace toolkit
#endif
