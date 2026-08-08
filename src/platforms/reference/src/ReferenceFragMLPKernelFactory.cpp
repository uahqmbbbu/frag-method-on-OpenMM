#include "ReferenceFragMLPKernelFactory.h"
#include "ReferenceFragMLPKernel.h"

#include <openmm/OpenMMException.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/reference/ReferencePlatform.h>

using OpenMM::Platform;
using OpenMM::ReferencePlatform;

extern "C" OPENMM_EXPORT void registerPlatforms() {}

extern "C" OPENMM_EXPORT void registerKernelFactories() {
    for (int i = 0; i < Platform::getNumPlatforms(); ++i) {
        Platform &platform = Platform::getPlatform(i);
        if (dynamic_cast<ReferencePlatform *>(&platform) != NULL) {
            OpenMM::ReferenceFragMLPKernelFactory *factory =
                new OpenMM::ReferenceFragMLPKernelFactory();
            platform.registerKernelFactory(FragMLP::FragMLPKernel::Name(),
                                           factory);
        }
    }
}

extern "C" OPENMM_EXPORT void registerReferenceFragMLPKernelFactories() {
    registerKernelFactories();
}

auto OpenMM::ReferenceFragMLPKernelFactory::createKernelImpl(
    std::string name, const Platform &platform, ContextImpl &context) const
    -> KernelImpl * {
    ReferencePlatform::PlatformData &data =
        *static_cast<ReferencePlatform::PlatformData *>(
            context.getPlatformData());
    if (name == FragMLP::FragMLPKernel::Name())
        return new FragMLP::ReferenceFragMLPKernel(name, platform);
    throw OpenMMException(
        (std::string("Tried to create kernel with illegal kernel name '") +
         name + "'")
            .c_str());
}
