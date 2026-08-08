#ifndef OPENMM_FragMLPKERNEL_H_
#define OPENMM_FragMLPKERNEL_H_

#include "FragMLPForce.h"

#include <openmm/KernelImpl.h>
#include <openmm/Platform.h>
#include <openmm/System.h>

namespace FragMLP {
// FragMLPForce 的抽象内核基类。
// 定义了所有平台（Reference, Cuda, OpenCL）必须实现的纯虚函数。
class FragMLPKernel : public OpenMM::KernelImpl {
  public:
    static std::string Name() { return "FragMLPForce"; }

    FragMLPKernel(std::string name, const OpenMM::Platform &platform)
        : KernelImpl(name, platform) {}
    ~FragMLPKernel() override = default;

    virtual auto initialize(const OpenMM::System &system,
                            const FragMLPForce &force) -> void = 0;

    virtual auto execute(OpenMM::ContextImpl &context, bool includeForces,
                         bool includeEnergy, int groups) -> double = 0;
};
} // namespace FragMLP

#endif // OPENMM_FragMLPKERNEL_H_
