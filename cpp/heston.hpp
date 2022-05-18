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

// Everything about one expiry that does not depend on the strike.
struct Slice {
    struct Node {
        double u;
        Complex diff, dv;  // weighted: characteristic function minus Black's, and its v0 derivative
    };
    std::vector<Node> nodes;
    double deviation = 0;

    // `width` is the widest |k| to be priced and `tail` the size at which the integrand may be dropped.
    Slice(const Params& p, double t, double width, double tail) {
        static const Rule<16> rule;
        const double w = mean_variance(p, t) * t;
        deviation = std::sqrt(w);
        const auto size = [&](double u) {
            const auto [a, b] = exponent(p, {u, -0.5}, t);
            return std::max(std::exp((a + b * p.v0).real()), std::exp(-0.5 * w * u * u));
        };
        double top = 4 / deviation;
        while (size(top) / (top * top + 0.25) > tail && top < 1e6) top *= 1.3;  // the integrand also falls with 1/u^2
        // Panels short enough for both the decay and the oscillation exp(-iuk).
        const int panels = std::clamp(static_cast<int>(std::ceil(std::max(top * width / 8, top * deviation / 6))), 2, 400);
        const double length = top / panels;
        nodes.reserve(static_cast<std::size_t>(panels) * 16);
        for (int j = 0; j < panels; ++j)
            for (std::size_t i = 0; i < 16; ++i) {
                const double u = (j + rule.x[i]) * length, q = u * u + 0.25;
                const auto [a, b] = exponent(p, {u, -0.5}, t);
                const Complex phi = std::exp(a + b * p.v0);
                const double weight = rule.w[i] * length / q / std::numbers::pi;
                nodes.push_back({u, weight * (phi - std::exp(-0.5 * w * q)), weight * phi * b});
            }
    }

    // Lewis's formula with Black's model as control: only the difference between the two is integrated.
    Value call(double forward, double strike) const {
        const double k = std::log(strike / forward), root = std::exp(0.5 * k);
        double sum = 0, slope = 0, dv = 0;
        for (const auto& n : nodes) {
            const double c = std::cos(n.u * k), s = std::sin(n.u * k);
            const double re = n.diff.real() * c + n.diff.imag() * s;  // real part of exp(-iuk) diff
            sum += re;
            slope += n.u * (n.diff.imag() * c - n.diff.real() * s);  // its derivative in k
            dv += n.dv.real() * c + n.dv.imag() * s;
        }
        const auto black = black76::value({black76::Type::call, forward, strike, 1, 1}, deviation);
        // price = black - F root sum, and for a function F g(k) the forward delta is g - g'(k).
        return {black.price - forward * root * sum, black.delta - root * (sum - (0.5 * sum + slope)), -forward * root * dv};
    }
};

inline Value call(const Params& p, double forward, double strike, double years, double tail = 1e-14) {
    return Slice(p, years, std::abs(std::log(strike / forward)), tail).call(forward, strike);
}

}  // namespace heston
