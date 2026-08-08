#pragma once
#ifndef PREPARE_H_
#define PREPARE_H_

#include "info.h"

#include <set>
#include <sstream>
#include <vector>

#include <openmm/Force.h>
#include <openmm/Integrator.h>
#include <openmm/Platform.h>
#include <openmm/System.h>

#include <openmm/CMMotionRemover.h>
#include <openmm/HarmonicAngleForce.h>
#include <openmm/HarmonicBondForce.h>
#include <openmm/NonbondedForce.h>
#include <openmm/PeriodicTorsionForce.h>

#include <openmm/serialization/XmlSerializer.h>

namespace toolkit {
namespace prepare {
auto PrepareTopo(const OpenMM::System &system,
                 std::vector<AtomInfo> &info) -> Topology;

auto RegionAtoms(const std::vector<Region> &regions,
                 const std::vector<AtomInfo> &info)
    -> std::vector<std::set<int>>;
auto RemoveBond(OpenMM::System &init_system,
                const std::vector<std::set<int>> &exclusion) -> void;
auto RemoveAngle(OpenMM::System &init_system,
                 const std::vector<std::set<int>> &exclusion) -> void;
auto RemoveDihedral(OpenMM::System &init_system,
                    const std::vector<std::set<int>> &exclusion) -> void;
auto RemoveNonbonded(OpenMM::System &init_system,
                     const std::vector<std::set<int>> &exclusion) -> void;

auto CleanSystem(const OpenMM::System &init_system,
                 const std::vector<std::set<int>> &exclusion) -> OpenMM::System;

inline auto
PrepareInfomation(const std::string &info_file) -> std::vector<AtomInfo> {
    std::vector<AtomInfo> info = ReadSystemInfo(info_file);
    for (auto &i_ : info) { i_.Element2Type(); }

    return info;
}

inline auto DiagnoseEnvironment() -> void {
    // OpenMM 8.x 之后的 API: 检查所有可用的 Platform
    std::vector<std::string> platform_names;
    int num_platforms = OpenMM::Platform::getNumPlatforms();
    std::cout << "Total Platforms registered in OpenMM core: " << num_platforms
              << "\n";

    for (int i = 0; i < num_platforms; ++i) {
        std::string name = OpenMM::Platform::getPlatform(i).getName();
        std::cout << "Found Platform: " << name << "\n";
    }
    std::cout << std::flush;
}

inline auto PrepareSystem(const std::string &system_file) -> OpenMM::System {
    std::ifstream system_xml(system_file);
    if (!system_xml) {
        throw std::runtime_error("ERROR: System XML not opened!");
    }
    OpenMM::System system(
        *OpenMM::XmlSerializer::deserialize<OpenMM::System>(system_xml));
    std::cout << "Read Python setup system." << std::endl;
    return system;
}

inline auto SerializeSystem(const OpenMM::System &system,
                            std::ostream &output) -> void {
    OpenMM::XmlSerializer::serialize(&system, "System", output);
}

inline auto
SerializeSystemToString(const OpenMM::System &system) -> std::string {
    std::ostringstream oss;
    OpenMM::XmlSerializer::serialize(&system, "System", oss);
    return oss.str();
}

inline auto
PrepareIntegrator(const std::string &integrator_file) -> OpenMM::Integrator * {
    std::ifstream integrator_xml(integrator_file);
    if (!integrator_xml) {
        throw std::runtime_error("ERROR: Integrator XML not opened!");
    }
    OpenMM::Integrator *integrator(
        OpenMM::XmlSerializer::deserialize<OpenMM::Integrator>(integrator_xml));
    std::cout << "Read Python setup integrator." << std::endl;
    return integrator;
}

inline auto PrepareInitState(const std::string &state_file,
                             OpenMM::Context &context) -> void {
    std::ifstream init_state_xml(state_file);
    if (!init_state_xml) {
        throw std::runtime_error("ERROR: State XML not opened!");
    }
    OpenMM::State *init_state(
        OpenMM::XmlSerializer::deserialize<OpenMM::State>(init_state_xml));
    context.setState(*init_state);
    delete init_state;
    std::cout << "Read Python setup initial state and apply to context."
              << std::endl;
}

inline auto GetSystemMass(const OpenMM::System &system) -> double {
    double mass = 0.0;
    for (std::size_t i = 0; i < system.getNumParticles(); ++i) {
        mass += system.getParticleMass(i);
    }
    return mass;
}

inline auto FindForce(OpenMM::System &system,
                      const std::string &name) -> OpenMM::Force * {
    for (int i = 0; i < system.getNumForces(); ++i) {
        OpenMM::Force &force = system.getForce(i);
        if (force.getName() == name) return &force;
    }
    return nullptr;
}

inline auto FindConstForce(const OpenMM::System &system,
                           const std::string &name) -> const OpenMM::Force * {
    for (int i = 0; i < system.getNumForces(); ++i) {
        const OpenMM::Force &force = system.getForce(i);
        if (force.getName() == name) return &force;
    }
    return nullptr;
}

} // namespace prepare
} // namespace toolkit
#endif
