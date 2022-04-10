// One raw SVI curve per expiry, kept free of butterfly and calendar arbitrage on a grid.
// k is log(strike / forward) and w is total variance, volatility squared times years.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace svi {

// Gatheral's raw SVI: w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2))
struct Svi {
    double a, b, rho, m, sigma;

    double root(double k) const { return std::sqrt((k - m) * (k - m) + sigma * sigma); }
    double variance(double k) const { return a + b * (rho * (k - m) + root(k)); }
    // Proportional to the probability density at k. Below zero, some butterfly spread has a negative price.
    double density_factor(double k) const {
        const double h = root(k), w = a + b * (rho * (k - m) + h);
        if (!(w > 0)) return -1;
        const double d = b * (rho + (k - m) / h), x = 1 - k * d / (2 * w);
        return x * x - d * d / 4 * (1 / w + 0.25) + b * sigma * sigma / (2 * h * h * h);
    }
    double volatility(double k, double years) const { return std::sqrt(variance(k) / years); }
};

struct Point {
    double k, vol, weight;
};

inline constexpr double kEdge = 1.5, kStep = 0.03;

struct Arbitrage {
    double least_density = std::numeric_limits<double>::infinity();   // smallest density factor
    double least_calendar = std::numeric_limits<double>::infinity();  // smallest rise in variance to the next expiry
    double wing_slope = 0;                                            // must not exceed 2
    bool free() const { return least_density >= 0 && least_calendar >= 0 && wing_slope <= 2; }
};

inline Arbitrage check(const Svi& s, const Svi* after, double step = kStep / 6) {
    Arbitrage out;
    // Three times as fine near the forward, where the curves bend.
    for (double k = -kEdge; k <= kEdge + 1e-9; k += std::abs(k + 1e-9) < 0.3 ? step / 3 : step) {
        out.least_density = std::min(out.least_density, s.density_factor(k));
        if (after) out.least_calendar = std::min(out.least_calendar, after->variance(k) - s.variance(k));
    }
    // The density of a short expiry turns within a few hundredths of k, so look closely around its centre too.
    for (int i = -50; i <= 50; ++i) {
        const double k = s.m + 5 * s.sigma * i / 50;
        if (std::abs(k) <= kEdge) out.least_density = std::min(out.least_density, s.density_factor(k));
    }
    out.wing_slope = s.b * (1 + std::abs(s.rho));
    return out;
}

using Vec = std::array<double, 5>;

// Nelder and Mead's simplex search. Derivative-free, so the penalties below may have corners.
template <class F>
Vec minimise(F&& f, Vec x, double size, int steps) {
    std::array<std::pair<double, Vec>, 6> s;
    s[0] = {f(x), x};
    for (std::size_t i = 0; i < 5; ++i) {
        Vec y = x;
        y[i] += size;
        s[i + 1] = {f(y), y};
    }
    const auto order = [&] { std::ranges::sort(s, {}, &std::pair<double, Vec>::first); };
    order();
    for (int n = 0; n < steps && s[5].first - s[0].first > 1e-9 * s[0].first + 1e-14; ++n) {
        Vec centre{};
        for (std::size_t i = 0; i < 5; ++i)
            for (std::size_t j = 0; j < 5; ++j) centre[j] += s[i].second[j] / 5;
        const auto along = [&](double t) {
            Vec y;
            for (std::size_t j = 0; j < 5; ++j) y[j] = centre[j] + t * (s[5].second[j] - centre[j]);
            return std::pair{f(y), y};
        };
        const auto reflected = along(-1);
        if (reflected.first < s[0].first) {
            s[5] = std::min(reflected, along(-2));
        } else if (reflected.first < s[4].first) {
            s[5] = reflected;
        } else {
            const auto inner = reflected.first < s[5].first ? along(-0.5) : along(0.5);
            if (inner.first < std::min(reflected.first, s[5].first)) {
                s[5] = inner;
            } else {
                for (std::size_t i = 1; i < 6; ++i) {
                    for (std::size_t j = 0; j < 5; ++j) s[i].second[j] = (s[i].second[j] + s[0].second[j]) / 2;
                    s[i].first = f(s[i].second);
                }
            }
        }
        order();
    }
    return s[0].second;
}

}  // namespace svi
