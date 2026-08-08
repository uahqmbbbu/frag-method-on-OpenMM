#include "FragMLPImpl.h"
#include "FragMLPForce.h"
#include "FragMLPKernel.h"

#include <openmm/Force.h>
#include <openmm/OpenMMException.h>
#include <openmm/Platform.h>
#include <openmm/internal/ContextImpl.h>

using namespace FragMLP;

FragMLPImpl::FragMLPImpl(const FragMLPForce &owner) : owner(owner) {}

auto FragMLPImpl::initialize(OpenMM::ContextImpl &context) -> void {
    OpenMM::Platform &platform = context.getPlatform();

    try {
        kernel = platform.createKernel(FragMLPKernel::Name(), context);
        kernel.getAs<FragMLPKernel>().initialize(context.getSystem(), owner);
    } catch (OpenMM::OpenMMException &ex) {
        throw OpenMM::OpenMMException("FragMLPForce could not create kernel: " +
                                      std::string(ex.what()));
    }
}

auto FragMLPImpl::calcForcesAndEnergy(OpenMM::ContextImpl &context,
                                      bool includeForces, bool includeEnergy,
                                      int groups) -> double {
    if ((groups & (1 << owner.getForceGroup())) != 0) {
        return kernel.getAs<FragMLPKernel>().execute(context, includeForces,
                                                     includeEnergy, groups);
    }
    return 0.0;
}
