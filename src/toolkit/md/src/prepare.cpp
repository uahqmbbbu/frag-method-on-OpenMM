#include "prepare.h"
#include "info.h"

#include <cmath>

namespace toolkit {
namespace prepare {
auto PrepareTopo(const OpenMM::System &system,
                 std::vector<AtomInfo> &info) -> Topology {
    const OpenMM::NonbondedForce *nb =
        dynamic_cast<const OpenMM::NonbondedForce *>(
            FindConstForce(system, "NonbondedForce"));

    const int nnb = nb->getNumParticles();
    for (int i = 0; i < nnb; ++i) {
        double charge, sigma, epsilon;
        nb->getParticleParameters(i, charge, sigma, epsilon);
        info[i].charge = charge;
        info[i].sigma = sigma;
        info[i].epsilon = epsilon;
    }

    auto topo = Info2Topo(info);
    std::set<int> expair; // 获得需得到的exception
    const int nex = nb->getNumExceptions();
    for (int i = 0; i < nex; ++i) {
        int p1, p2;
        double chargeProd, sigma, epsilon;
        nb->getExceptionParameters(i, p1, p2, chargeProd, sigma, epsilon);
        expair.insert(i);
    }

    for (const auto p : expair) {
        int p1, p2;
        double chargeProd, sigma, epsilon;
        nb->getExceptionParameters(p, p1, p2, chargeProd, sigma, epsilon);
        if (p1 > p2) std::swap(p1, p2);

        topo.expair.push_back({p1, p2});
        topo.expair_charge_prod.emplace_back(chargeProd);
        topo.expair_epsilon.emplace_back(epsilon);
        topo.expair_sigma.emplace_back(sigma);
    }

    double tol = nb->getEwaldErrorTolerance();
    double cutoff = nb->getCutoffDistance();

    double alpha = (1.0 / cutoff) * std::sqrt(-std::log(2.0 * tol));
    topo.pme_alpha = alpha; // nm^-1

    return topo;
}

auto RegionAtoms(const std::vector<Region> &regions,
                 const std::vector<AtomInfo> &info)
    -> std::vector<std::set<int>> {
    std::vector<std::set<int>> region_atoms(regions.size());
    for (const auto &atom_info : info) {
        auto &res = atom_info.res_idx;
        for (std::size_t i = 0; i < regions.size(); ++i) {
            auto &region = regions[i];
            if (region.begin <= res and res <= region.end) {
                region_atoms[i].insert(atom_info.index);
            }
        }
    }
    return region_atoms;
}

auto RemoveBond(OpenMM::System &init_system,
                const std::vector<std::set<int>> &exclusion) -> void {
    OpenMM::HarmonicBondForce *bonds =
        dynamic_cast<OpenMM::HarmonicBondForce *>(
            FindForce(init_system, "HarmonicBondForce"));

    const int nbonds = bonds->getNumBonds();
    for (int i = 0; i < nbonds; ++i) {
        int p1, p2;
        double length, k;
        bonds->getBondParameters(i, p1, p2, length, k);
        for (const auto &ex : exclusion) {
            if (ex.count(p1) and ex.count(p2)) {
                bonds->setBondParameters(i, p1, p2, length, 0.0);
            }
        }
    }
}

auto RemoveAngle(OpenMM::System &init_system,
                 const std::vector<std::set<int>> &exclusion) -> void {
    OpenMM::HarmonicAngleForce *angles =
        dynamic_cast<OpenMM::HarmonicAngleForce *>(
            FindForce(init_system, "HarmonicAngleForce"));

    const int nangles = angles->getNumAngles();
    for (int i = 0; i < nangles; ++i) {
        int p1, p2, p3;
        double angle, k;
        angles->getAngleParameters(i, p1, p2, p3, angle, k);
        for (const auto &ex : exclusion) {
            if (ex.count(p1) and ex.count(p2) and ex.count(p3)) {
                angles->setAngleParameters(i, p1, p2, p3, angle, 0.0);
            }
        }
    }
}

auto RemoveDihedral(OpenMM::System &init_system,
                    const std::vector<std::set<int>> &exclusion) -> void {

    OpenMM::PeriodicTorsionForce *dihedrals =
        dynamic_cast<OpenMM::PeriodicTorsionForce *>(
            FindForce(init_system, "PeriodicTorsionForce"));

    const int ndihedrals = dihedrals->getNumTorsions();
    for (int i = 0; i < ndihedrals; ++i) {
        int p1, p2, p3, p4, period;
        double phase, k;
        dihedrals->getTorsionParameters(i, p1, p2, p3, p4, period, phase, k);
        for (const auto &ex : exclusion) {
            if (ex.count(p1) and ex.count(p2) and ex.count(p3) and
                ex.count(p4)) {
                dihedrals->setTorsionParameters(i, p1, p2, p3, p4, period,
                                                phase, 0.0);
            }
        }
    }
}

auto RemoveNonbonded(OpenMM::System &init_system,
                     const std::vector<std::set<int>> &exclusion) -> void {
    OpenMM::NonbondedForce *nonbonded = dynamic_cast<OpenMM::NonbondedForce *>(
        FindForce(init_system, "NonbondedForce"));

    for (int i = 0; i < exclusion.size(); ++i) {
        // 清空区域内部
        const auto &ex = exclusion[i];
        for (auto iti = ex.begin(); iti != ex.end(); ++iti) {
            for (auto itj = std::next(iti); itj != ex.end(); ++itj) {
                nonbonded->addException(*iti, *itj, 0.0, 1.0, 0.0, true);
            }
        }

        // 清空区域间
        for (int j = i + 1; j < exclusion.size(); ++j) {
            const auto &ex1 = exclusion[i];
            const auto &ex2 = exclusion[j];
            for (auto it1 = ex1.begin(); it1 != ex1.end(); ++it1) {
                for (auto it2 = ex2.begin(); it2 != ex2.end(); ++it2) {
                    nonbonded->addException(*it1, *it2, 0.0, 1.0, 0.0, true);
                }
            }
        }
    }
}
} // namespace prepare
} // namespace toolkit
