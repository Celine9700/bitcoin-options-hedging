#include "black76.hpp"
#include "svi.hpp"

#include <iostream>

namespace {
int failures = 0, checks = 0;
void near(double got, double want, double tolerance, const char* what) {
    ++checks;
    if (!(std::abs(got - want) <= tolerance)) ++failures, std::cerr << what << ": got " << got << ", want " << want << '\n';
}
void yes(bool ok, const char* what) {
    ++checks;
    if (!ok) ++failures, std::cerr << what << '\n';
}
using black76::Type;
}  // namespace

int main() {
    std::cerr.precision(15);
    for (const double strike : {60.0, 90.0, 100.0, 115.0, 200.0})
        for (const double years : {0.01, 0.1, 1.0})
            for (const double vol : {0.2, 0.6, 1.5}) {
                const auto at = [&](Type t, double f, double v) { return black76::value({t, f, strike, 1, years}, v); };
                const auto c = at(Type::call, 100, vol), p = at(Type::put, 100, vol);
                near(c.price - p.price, 100 - strike, 1e-11, "Black put-call parity");
                near(c.delta - p.delta, 1, 1e-13, "Black delta parity");
                near(c.delta, (at(Type::call, 100.001, vol).price - at(Type::call, 99.999, vol).price) / 0.002, 1e-6, "Black delta");
                near(c.vega, (at(Type::call, 100, vol + 1e-5).price - at(Type::call, 100, vol - 1e-5).price) / 2e-5, 1e-5, "Black vega");
            }
    {
        const svi::Svi good{0.02, 0.1, -0.3, 0.02, 0.15};
        yes(svi::check(good, nullptr).free(), "a mild curve has no butterfly");
        // Axel Vogt's well-known curve, which does have one.
        yes(svi::check({-0.0410, 0.1331, 0.3060, 0.3586, 0.4153}, nullptr).least_density < 0, "Vogt's curve is caught");
        auto lower = good;
        lower.a -= 0.001;
        yes(!svi::check(good, &lower).free(), "falling variance is caught");
        std::vector<svi::Point> points;
        for (int i = -8; i <= 8; ++i) points.push_back({0.05 * i, good.volatility(0.05 * i, 0.1), 1});
        const auto s = svi::fit(points, 0.1, nullptr);
        for (const auto& p : points) near(s.volatility(p.k, 0.1), p.vol, 2e-3, "SVI recovers its own curve");
        const auto held = svi::fit(points, 0.1, &lower);
        yes(svi::check(held, &lower).free(), "the fit respects the later expiry");
    }
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures != 0;
}
