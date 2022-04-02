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

}  // namespace svi
