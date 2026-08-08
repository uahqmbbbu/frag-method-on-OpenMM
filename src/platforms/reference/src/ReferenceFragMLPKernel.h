#pragma once
#ifndef OPENMM_REFERENCE_FragMLPKERNEL_H_
#define OPENMM_REFERENCE_FragMLPKERNEL_H_

#include "calculator.h"

#include "FragMLPForce.h"
#include "FragMLPKernel.h"

#include <openmm/System.h>
#include <openmm/reference/ReferencePlatform.h>

namespace FragMLP {
// FragMLPForce 的 Reference 平台（CPU）实现。
class ReferenceFragMLPKernel : public FragMLPKernel {
  public:
    ReferenceFragMLPKernel(std::string name, const OpenMM::Platform &platform);
    ~ReferenceFragMLPKernel() override;
    auto initialize(const OpenMM::System &system, const FragMLPForce &force)
        -> void override;
    auto execute(OpenMM::ContextImpl &context, bool includeForces,
                 bool includeEnergy, int groups) -> double override;

  private:
    double box_size;
    Calculator *calculator;
};
} // namespace FragMLP

#endif // OPENMM_REFERENCE_FragMLPKERNEL_H_
