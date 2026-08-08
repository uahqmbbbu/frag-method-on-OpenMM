#pragma once
#ifndef EXTEND_H_
#define EXTEND_H_

#include "info.h"

#include <openmm/Force.h>
#include <openmm/System.h>

#include <openmm/CMMotionRemover.h>
#include <openmm/HarmonicAngleForce.h>
#include <openmm/HarmonicBondForce.h>
#include <openmm/NonbondedForce.h>
#include <openmm/PeriodicTorsionForce.h>

namespace toolkit {
namespace extend {
auto ExtendSystem(const OpenMM::System &init_system,
                  const std::vector<Region> &regions,
                  const std::vector<AtomInfo> &info) -> OpenMM::System;
auto ExtendState(const std::string &state_file, OpenMM::Context &context,
                 const std::vector<Region> &regions,
                 const std::vector<AtomInfo> &info) -> void;
auto ExtendTypes(const std::vector<Region> &regions,
                 const std::vector<AtomInfo> &info) -> std::vector<int>;
} // namespace extend
} // namespace toolkit
#endif
