#pragma once
#ifndef NONBONDED_CALC_H_
#define NONBONDED_CALC_H_

#include <array>
#include <cmath>

namespace nonbonded {
template <int InversePower>
inline auto ComputeCoulomb(const double rpinv,
                           const double qq_prod) -> std::array<double, 2> {
    static_assert(InversePower == 1 or InversePower == 2,
                  "ComputeCoulomb supports r^-1 or r^-2 input");

    double rinv;
    if constexpr (InversePower == 1) {
        rinv = rpinv;
    } else {
        rinv = std::sqrt(rpinv);
    }

    const double e_coul = qq_prod * rinv;
    return {e_coul, e_coul};
}

template <int InversePower>
inline auto ComputeLj(const double rpinv, const double lj1, const double lj2,
                      const double lj3,
                      const double lj4) -> std::array<double, 2> {
    static_assert(InversePower == 1 or InversePower == 2 or InversePower == 6,
                  "ComputeLj supports r^-1, r^-2, or r^-6 input");

    double r6inv;
    if constexpr (InversePower == 1) {
        const double r2inv = rpinv * rpinv;
        r6inv = r2inv * r2inv * r2inv;
    } else if constexpr (InversePower == 2) {
        r6inv = rpinv * rpinv * rpinv;
    } else {
        r6inv = rpinv;
    }

    const double e_lj = r6inv * (lj3 * r6inv - lj4);
    const double f_lj = r6inv * (lj1 * r6inv - lj2);
    return {e_lj, f_lj};
}

using PairFunction = std::array<double, 2> (*)(double, double, double, double,
                                               double, double, double);

inline auto ComputePairAll(const double rsq, const double, const double qq_prod,
                           const double lj1, const double lj2, const double lj3,
                           const double lj4) -> std::array<double, 2> {
    const double r2inv = 1.0 / rsq;
    const auto coulomb = ComputeCoulomb<2>(r2inv, qq_prod);
    const auto lj = ComputeLj<2>(r2inv, lj1, lj2, lj3, lj4);
    return {coulomb[0] + lj[0], (coulomb[1] + lj[1]) * r2inv};
}

inline auto ComputePairCutoff(const double rsq, const double cutsq,
                              const double qq_prod, const double lj1,
                              const double lj2, const double lj3,
                              const double lj4) -> std::array<double, 2> {
    if (rsq >= cutsq) return {0.0, 0.0};
    return ComputePairAll(rsq, cutsq, qq_prod, lj1, lj2, lj3, lj4);
}

inline auto ComputePairEwaldPme(const double rsq, const double cutsq,
                                const double qq_prod, const double lj1,
                                const double lj2, const double lj3,
                                const double lj4) -> std::array<double, 2> {
    const double r2inv = 1.0 / rsq;
    const auto coulomb = ComputeCoulomb<2>(r2inv, qq_prod);

    double energy = coulomb[0];
    double force = coulomb[1];
    if (rsq < cutsq) {
        const auto lj = ComputeLj<2>(r2inv, lj1, lj2, lj3, lj4);
        energy += lj[0];
        force += lj[1];
    }
    return {energy, force * r2inv};
}

constexpr double TWO_OVER_SQRT_PI = 1.128379167095513;

inline auto fast_erfc(double x, double expsq) -> double {
    const double p = 0.3275911;
    const double a1 = 0.254829592;
    const double a2 = -0.284496736;
    const double a3 = 1.421413741;
    const double a4 = -1.453152027;
    const double a5 = 1.061405429;

    double t = 1.0 / (1.0 + p * x);
    double poly = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))));
    return poly * expsq;
}

inline auto ComputeCoulombErf(double r, double rinv, double qq_prod,
                              double alpha) -> std::array<double, 2> {
    const double x = alpha * r;
    const double expsq = std::exp(-x * x);
    const double erfc_val = fast_erfc(x, expsq);
    const double erf_val = 1.0 - erfc_val;

    const double prefactor = qq_prod * rinv;
    const double e_erf = prefactor * erf_val;
    const double f_erf = prefactor * (erf_val - TWO_OVER_SQRT_PI * x * expsq);

    return {e_erf, f_erf};
}

inline auto ComputeCoulombErfc(double r, double rinv, double qq_prod,
                               const double alpha) -> std::array<double, 2> {
    const double x = alpha * r;
    const double expsq = std::exp(-x * x);
    const double erfc_val = fast_erfc(x, expsq);

    const double prefactor = qq_prod * rinv;
    const double e_erfc = prefactor * erfc_val;
    const double f_erfc = prefactor * (erfc_val + TWO_OVER_SQRT_PI * x * expsq);

    return {e_erfc, f_erfc};
}
} // namespace nonbonded

#endif
