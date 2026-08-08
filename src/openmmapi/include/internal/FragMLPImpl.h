#pragma once
#ifndef OPENMM_FragMLPIMPL_H_
#define OPENMM_FragMLPIMPL_H_

#include "FragMLPForce.h"
#include "FragMLPKernel.h"
#include "windowsExportFragMLP.h"

#include <openmm/Kernel.h>
#include <openmm/internal/ForceImpl.h>

namespace FragMLP {
class OPENMM_EXPORT_FragMLP FragMLPImpl : public OpenMM::ForceImpl {
  public:
    explicit FragMLPImpl(const FragMLPForce &owner);
    ~FragMLPImpl() override = default;

    auto initialize(OpenMM::ContextImpl &context) -> void override;
    auto getOwner() const -> const FragMLPForce & override { return owner; }

    auto updateContextState(OpenMM::ContextImpl &context, bool &forcesInvalid)
        -> void override {}

    auto calcForcesAndEnergy(OpenMM::ContextImpl &context, bool includeForces,
                             bool includeEnergy, int groups) -> double override;

    auto getDefaultParameters() -> std::map<std::string, double> override {
        return std::map<std::string, double>();
    }
    auto getKernelNames() -> std::vector<std::string> override {
        return {FragMLPKernel::Name()};
    }

  private:
    const FragMLPForce &owner; // 引用原 Force
    OpenMM::Kernel kernel;     // 由 Platform 创建的 Kernel 实例
};
} // namespace FragMLP

#endif // OPENMM_FragMLPIMPL_H_
