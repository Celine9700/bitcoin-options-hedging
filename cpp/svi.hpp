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

    double variance(double k) const { return a + b * (rho * (k - m) + std::hypot(k - m, sigma)); }
    double slope(double k) const { return b * (rho + (k - m) / std::hypot(k - m, sigma)); }
    double curvature(double k) const { return b * sigma * sigma / std::pow(std::hypot(k - m, sigma), 3); }
    // Proportional to the probability density at k. Below zero, some butterfly spread has a negative price.
    double density_factor(double k) const {
        const double w = variance(k), d = slope(k), x = 1 - k * d / (2 * w);
        return x * x - d * d / 4 * (1 / w + 0.25) + curvature(k) / 2;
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
        out.least_density = std::min(out.least_density, s.variance(k) > 0 ? s.density_factor(k) : -1.0);
        if (after) out.least_calendar = std::min(out.least_calendar, after->variance(k) - s.variance(k));
    }
    // The density of a short expiry turns within a few hundredths of k, so look closely around its centre too.
    for (int i = -50; i <= 50; ++i) {
        const double k = s.m + 5 * s.sigma * i / 50;
        if (std::abs(k) <= kEdge) out.least_density = std::min(out.least_density, s.variance(k) > 0 ? s.density_factor(k) : -1.0);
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

// Weighted least squares in volatility. Infeasible curves pay a penalty.
inline Svi fit(const std::vector<Point>& points, double years, const Svi* after) {
    if (points.size() < 6) throw std::invalid_argument("at least six points are needed for five parameters");
    // Free variables: log of the lowest variance, log b, atanh rho, m, log sigma. All real numbers are allowed.
    const auto decode = [](const Vec& x) {
        const double b = std::exp(x[1]), rho = std::tanh(x[2]), sigma = std::exp(x[4]);
        return Svi{std::exp(x[0]) - b * sigma * std::sqrt(1 - rho * rho), b, rho, x[3], sigma};
    };
    double lowest = points[0].vol, total = 0;
    for (const auto& p : points) lowest = std::min(lowest, p.vol), total += p.weight;
    const auto loss = [&](const Vec& x) {
        const Svi s = decode(x);
        double error = 0, broken = 0;
        for (const auto& p : points) {
            const double d = s.volatility(p.k, years) - p.vol;
            error += p.weight * d * d / total;
        }
        const Arbitrage a = check(s, after, kStep);
        const auto below = [&](double value, double margin) { broken += std::max(0.0, margin - value); };
        below(a.least_density, 1e-3);
        if (after) below(a.least_calendar / years, 1e-4);
        below(2 - a.wing_slope, 1e-3);
        const double out = error + broken;
        return std::isfinite(out) ? out : 1e9;
    };
    Vec best{};
    double least = std::numeric_limits<double>::infinity();
    const double root = lowest * std::sqrt(years);
    for (const double skew : {-0.4, 0.4}) {
        Vec x{std::log(root * root), std::log(0.5 * root), skew, 0, std::log(std::max(2 * root, 0.02))};
        for (const double size : {0.3, 0.1, 0.03}) x = minimise(loss, x, size, 400);  // restarts escape a flat simplex
        if (const double l = loss(x); l < least) least = l, best = x;
    }
    return decode(best);
}

}  // namespace svi
