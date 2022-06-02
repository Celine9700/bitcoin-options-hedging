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

struct Quote {
    double years, k, vol, weight;
};

struct Fit {
    Params p;
    double rmse_vol;
    int iterations;
    bool at_bound;
};

inline constexpr std::array<double, 5> kLow{0.0025, 0.1, 0.0025, 0.05, -0.95}, kHigh{6.0, 40.0, 4.0, 12.0, 0.95};

// Levenberg-Marquardt on price errors divided by Black vega, which are volatility errors to first order.
// Quotes must be sorted by expiry.
inline Fit calibrate(const std::vector<Quote>& quotes) {
    if (quotes.size() < 10) throw std::invalid_argument("too few quotes to calibrate");
    using Vec = std::array<double, 5>;
    struct Target {
        double strike, price, scale;
    };
    std::vector<Target> targets;
    double total = 0, level = 0;
    for (const auto& q : quotes) total += q.weight, level += q.weight * q.vol * q.vol;
    level /= total;
    for (const auto& q : quotes) {
        const auto b = black76::value({black76::Type::call, 1, std::exp(q.k), 1, q.years}, q.vol);
        targets.push_back({std::exp(q.k), b.price, std::sqrt(q.weight / total) / b.vega});
    }
    const auto decode = [](const Vec& x) {  // a smooth map from all real numbers into the bounds
        const auto at = [&](std::size_t i, bool logs) {
            const double s = 1 / (1 + std::exp(-x[i]));
            return logs ? kLow[i] * std::pow(kHigh[i] / kLow[i], s) : kLow[i] + (kHigh[i] - kLow[i]) * s;
        };
        return Params{at(0, true), at(1, true), at(2, true), at(3, true), at(4, false)};
    };
    const auto encode = [](const Params& p) {
        const Vec v{p.v0, p.kappa, p.theta, p.xi, p.rho};
        Vec x;
        for (std::size_t i = 0; i < 5; ++i) {
            const double s = i < 4 ? std::log(v[i] / kLow[i]) / std::log(kHigh[i] / kLow[i]) : (v[i] - kLow[i]) / (kHigh[i] - kLow[i]);
            const double c = std::clamp(s, 0.02, 0.98);
            x[i] = std::log(c / (1 - c));
        }
        return x;
    };
    const auto residuals = [&](const Vec& x, std::vector<double>& r) {
        const Params p = decode(x);
        r.resize(quotes.size());
        double sum = 0;
        for (std::size_t i = 0; i < quotes.size();) {
            std::size_t end = i;
            double width = 0;
            for (; end < quotes.size() && quotes[end].years == quotes[i].years; ++end) width = std::max(width, std::abs(quotes[end].k));
            const Slice s(p, quotes[i].years, width, 1e-7);
            for (; i < end; ++i) {
                r[i] = (s.call(1, targets[i].strike).price - targets[i].price) * targets[i].scale;
                sum += r[i] * r[i];
            }
        }
        return std::isfinite(sum) ? sum : 1e9;
    };
    Vec best{};
    double least = std::numeric_limits<double>::infinity();
    int used = 0;
    for (const auto& start : {Params{level, 3, level, 1.5, -0.1}, Params{level, 12, level, 4, -0.1}}) {
        Vec x = encode(start);
        std::vector<double> r, moved;
        std::array<std::vector<double>, 5> jac;
        double now = residuals(x, r), damping = 1e-2;
        for (int it = 0; it < 60; ++it, ++used) {
            for (std::size_t j = 0; j < 5; ++j) {
                Vec y = x;
                y[j] += 1e-5;
                residuals(y, jac[j]);
                for (std::size_t i = 0; i < r.size(); ++i) jac[j][i] = (jac[j][i] - r[i]) / 1e-5;
            }
            std::array<std::array<double, 6>, 5> normal{};
            for (std::size_t a = 0; a < 5; ++a) {
                for (std::size_t b = 0; b < 5; ++b)
                    for (std::size_t i = 0; i < r.size(); ++i) normal[a][b] += jac[a][i] * jac[b][i];
                for (std::size_t i = 0; i < r.size(); ++i) normal[a][5] -= jac[a][i] * r[i];
            }
            bool improved = false;
            double gain = 0;
            for (int attempt = 0; attempt < 10 && !improved; ++attempt) {
                auto m = normal;
                for (std::size_t a = 0; a < 5; ++a) m[a][a] += damping * (m[a][a] + 1e-9);
                for (std::size_t c = 0; c < 5; ++c) {  // elimination with row exchange
                    std::size_t pivot = c;
                    for (std::size_t a = c + 1; a < 5; ++a)
                        if (std::abs(m[a][c]) > std::abs(m[pivot][c])) pivot = a;
                    std::swap(m[c], m[pivot]);
                    for (std::size_t a = 0; a < 5; ++a)
                        if (a != c)
                            for (std::size_t f = m[a][c] == 0 ? 0 : 1, b = 5; f == 1 && b + 1 > c; --b) m[a][b] -= m[a][c] / m[c][c] * m[c][b];
                }
                Vec y = x;
                for (std::size_t a = 0; a < 5; ++a) y[a] = std::clamp(x[a] + std::clamp(m[a][5] / m[a][a], -2.0, 2.0), -8.0, 8.0);
                const double next = residuals(y, moved);
                if (next < now) {
                    gain = (now - next) / now;
                    x = y, now = next, r = moved, improved = true;
                    damping = std::max(damping / 5, 1e-9);
                } else {
                    damping *= 5;
                }
            }
            if (!improved || gain < 1e-6) break;
        }
        if (now < least) least = now, best = x;
    }
    bool bound = false;
    for (const double x : best) bound = bound || std::abs(x) > 5;
    return {decode(best), std::sqrt(least), used, bound};
}

struct Estimate {
    double mean, error;
};

// Call prices by simulation (Andersen 2008, central discretisation). Shares no code with the integral above.
inline std::vector<Estimate> simulate(const Params& p, double forward, const std::vector<double>& strikes, double years, int steps,
                                      int paths, std::uint64_t seed) {
    std::mt19937_64 engine(seed);
    std::normal_distribution<double> normal;
    std::uniform_real_distribution<double> uniform;
    const double h = years / steps, e = std::exp(-p.kappa * h);
    const double k1 = 0.5 * h * (p.kappa * p.rho / p.xi - 0.5) - p.rho / p.xi, k2 = 0.5 * h * (p.kappa * p.rho / p.xi - 0.5) + p.rho / p.xi;
    const double k0 = -p.rho * p.kappa * p.theta / p.xi * h, k3 = 0.5 * h * (1 - p.rho * p.rho);
    std::vector<double> sum(strikes.size()), square(strikes.size());
    for (int n = 0; n < paths; ++n) {
        double v = p.v0, x = 0;
        for (int s = 0; s < steps; ++s) {
            const double m = p.theta + (v - p.theta) * e;
            const double s2 = v * p.xi * p.xi * e / p.kappa * (1 - e) + p.theta * p.xi * p.xi / (2 * p.kappa) * (1 - e) * (1 - e);
            const double psi = s2 / (m * m);
            double next;
            if (psi <= 1.5) {
                const double b2 = 2 / psi - 1 + std::sqrt(2 / psi) * std::sqrt(2 / psi - 1), z = std::sqrt(b2) + normal(engine);
                next = m / (1 + b2) * z * z;
            } else {
                const double q = (psi - 1) / (psi + 1), beta = (1 - q) / m, u = uniform(engine);
                next = u <= q ? 0 : std::log((1 - q) / (1 - u)) / beta;
            }
            x += k0 + k1 * v + k2 * next + std::sqrt(k3 * (v + next)) * normal(engine);
            v = next;
        }
        const double end = forward * std::exp(x);
        for (std::size_t i = 0; i < strikes.size(); ++i) {
            const double pay = std::max(end - strikes[i], 0.0) - (end - forward);  // the forward itself is the control
            sum[i] += pay, square[i] += pay * pay;
        }
    }
    std::vector<Estimate> out;
    for (std::size_t i = 0; i < strikes.size(); ++i) {
        const double mean = sum[i] / paths;
        out.push_back({mean, std::sqrt((square[i] / paths - mean * mean) / paths)});
    }
    return out;
}

}  // namespace heston
