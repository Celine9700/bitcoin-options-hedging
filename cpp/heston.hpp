// Heston's stochastic volatility model on a forward: price, delta and variance sensitivity from one integral,
// least-squares calibration, and Andersen's quadratic-exponential Monte Carlo as an independent check.
#pragma once
#include "black76.hpp"

#include <array>
#include <complex>
#include <cstdint>
#include <random>
#include <vector>

namespace heston {

struct Params {
    double v0, kappa, theta, xi, rho;  // variance now, pull-back speed, long-run variance, vol of variance, correlation
};

struct Value {
    double price, delta, dv;  // undiscounted call price, change per unit of forward, change per unit of v0
};

using Complex = std::complex<double>;

// log E[(F_T / F)^{iz}] split as A + B v0. This is the form that keeps the complex logarithm on one branch
// (Albrecher et al., "The little Heston trap").
struct Exponent {
    Complex a, b;
};

inline Exponent exponent(const Params& p, Complex z, double t) {
    const Complex iz{-z.imag(), z.real()};
    const double xi2 = p.xi * p.xi;
    const Complex beta = p.kappa - p.rho * p.xi * iz;
    const Complex d = std::sqrt(beta * beta + xi2 * (iz + z * z));
    const Complex g = (beta - d) / (beta + d), e = std::exp(-d * t);
    return {p.kappa * p.theta / xi2 * ((beta - d) * t - 2.0 * std::log((1.0 - g * e) / (1.0 - g))),
            (beta - d) / xi2 * (1.0 - e) / (1.0 - g * e)};
}

inline double mean_variance(const Params& p, double t) {  // average expected variance to time t
    const double x = p.kappa * t;
    return p.theta + (p.v0 - p.theta) * (x > 1e-8 ? -std::expm1(-x) / x : 1.0);
}

template <int N>
struct Rule {  // Gauss-Legendre on [0, 1]
    std::array<double, N> x{}, w{};
    Rule() {
        for (int i = 0; i < N; ++i) {
            double z = std::cos(std::numbers::pi * (i + 0.75) / (N + 0.5)), slope = 1;
            for (int it = 0; it < 100; ++it) {
                double p0 = 1, p1 = 0;
                for (int j = 0; j < N; ++j) {
                    const double p2 = p1;
                    p1 = p0;
                    p0 = ((2 * j + 1) * z * p1 - j * p2) / (j + 1);
                }
                slope = N * (z * p0 - p1) / (z * z - 1);
                const double step = p0 / slope;
                z -= step;
                if (std::abs(step) < 1e-15) break;
            }
            x[static_cast<std::size_t>(i)] = (1 - z) / 2;
            w[static_cast<std::size_t>(i)] = 1 / ((1 - z * z) * slope * slope);
        }
    }
};

}  // namespace heston
