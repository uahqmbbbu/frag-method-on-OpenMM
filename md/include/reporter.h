#pragma once
#ifndef REPORTER_H_
#define REPORTER_H_

#include "unit.h"

#include <string>

#include <cmath>

#include <fstream>
#include <iomanip>
#include <iostream>

#include <openmm/State.h>
#include <openmm/System.h>

#include <openmm/serialization/XmlSerializer.h>

namespace toolkit {
namespace reporter {

auto Log(const OpenMM::State &state, const OpenMM::System &system,
         const int step, const double cost, const double system_mass)
    -> std::string;
auto Restart(const OpenMM::State *state, const std::string &restart) -> void;

inline auto Log(const OpenMM::State &state, const OpenMM::System &system,
                const int step, const double cost, const double mass)
    -> std::string {
    std::ostringstream oss;

    const double ep = state.getPotentialEnergy() / toolkit::unit::HATREE2KJ;
    const double ek = state.getKineticEnergy() / toolkit::unit::HATREE2KJ;
    const double et = ep + ek;

    const int degrees_freedom =
        system.getNumParticles() * 3 - system.getNumConstraints();
    const double temperature = (2.0 * state.getKineticEnergy() * 1000.0) /
                               (degrees_freedom * 8.3144621);

    const double volume = state.getPeriodicBoxVolume();
    const double density =
        mass / toolkit::unit::CONST_AVOGADRO /
        (volume * std::pow(toolkit::unit::NANOMETER2CENTIMETER, 3));

    oss << std::fixed;
    oss << std::left << std::setw(7) << "Step" << std::right << std::setw(15)
        << step << " " << std::setw(7) << " ";
    oss << std::left << std::setw(7) << "Time" << std::right << std::setw(15)
        << std::setprecision(4) << state.getTime() << " " << std::left
        << std::setw(7) << "ps";
    oss << std::left << std::setw(7) << "Cost" << std::right << std::setw(15)
        << std::setprecision(2) << cost << " " << std::left << std::setw(7)
        << "seconds"
        << "\n";

    oss << std::left << std::setw(7) << "Ek" << std::right << std::setw(15)
        << std::setprecision(7) << ek << " " << std::left << std::setw(7)
        << "Eh";
    oss << std::left << std::setw(7) << "Ep" << std::right << std::setw(15)
        << std::setprecision(7) << ep << " " << std::left << std::setw(7)
        << "Eh";
    oss << std::left << std::setw(7) << "Et" << std::right << std::setw(15)
        << std::setprecision(7) << et << " " << std::left << std::setw(7)
        << "Eh"
        << "\n";
    oss << std::left << std::setw(7) << "Temp" << std::right << std::setw(15)
        << std::setprecision(7) << temperature << " " << std::left
        << std::setw(7) << "K";
    oss << std::left << std::setw(7) << "Volume" << std::right << std::setw(15)
        << std::setprecision(7) << volume << " " << std::left << std::setw(7)
        << "nm^3";
    oss << std::left << std::setw(7) << "Density" << std::right << std::setw(15)
        << std::setprecision(7) << density << " " << std::left << std::setw(7)
        << "g*cm-3"
        << "\n";

    return oss.str();
}

inline auto Restart(const OpenMM::State *state, const std::string &restart)
    -> void {
    std::ofstream res(restart);
    OpenMM::XmlSerializer::serialize(state, "Restart State", res);
}
} // namespace reporter
} // namespace toolkit

#endif
