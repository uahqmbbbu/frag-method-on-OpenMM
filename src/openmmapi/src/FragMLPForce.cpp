#include "FragMLPForce.h"
#include "FragMLPImpl.h"

FragMLP::FragMLPForce::~FragMLPForce() {}

auto FragMLP::FragMLPForce::createImpl() const -> OpenMM::ForceImpl * {
    return new FragMLPImpl(*this);
}
