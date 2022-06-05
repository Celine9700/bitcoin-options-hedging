#include "heston.hpp"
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

    // Reference prices published by Alan Lewis: S = 100, r = 1%, q = 2%, one year.
    {
        const heston::Params p{0.04, 4, 0.25, 1, -0.5};
        const double forward = 100 * std::exp(-0.01), discount = std::exp(-0.01);
        const std::array<std::array<double, 3>, 5> reference{{{80, 26.774758743998854, 7.958878113256768},
                                                              {90, 20.933349000596710, 12.017966707346304},
                                                              {100, 16.070154917028834, 17.055270961270109},
                                                              {110, 12.132211516709845, 23.017825898442800},
                                                              {120, 9.024913483457836, 29.811026202682471}}};
        for (const auto& [strike, call, put] : reference) {
            const auto v = heston::call(p, forward, strike, 1);
            near(discount * v.price, call, 1e-10, "Heston published call");
            near(discount * (v.price - forward + strike), put, 1e-10, "Heston published put");
        }
        const std::vector<double> strikes{80, 100, 120};
        const auto mc = heston::simulate(p, forward, strikes, 1, 100, 60000, 7);
        for (std::size_t i = 0; i < 3; ++i) near(mc[i].mean, heston::call(p, forward, strikes[i], 1).price, 4 * mc[i].error + 0.01, "Heston Monte Carlo");
    }
    for (const auto& p : {heston::Params{0.3, 3, 0.35, 1.5, -0.3}, heston::Params{0.5, 15, 0.3, 6, 0.4}})
        for (const double years : {3 / 365., 30 / 365., 0.7})
            for (const double strike : {0.8, 1.0, 1.25}) {
                const auto v = heston::call(p, 1, strike, years);
                const double h = 1e-4;
                near(v.delta, (heston::call(p, 1 + h, strike, years).price - heston::call(p, 1 - h, strike, years).price) / (2 * h), 1e-6, "Heston delta");
                auto up = p, down = p;
                up.v0 += h, down.v0 -= h;
                near(v.dv, (heston::call(up, 1, strike, years).price - heston::call(down, 1, strike, years).price) / (2 * h), 1e-6, "Heston dv");
            }
    for (const double strike : {0.7, 1.0, 1.4}) {  // almost constant variance
        const auto v = heston::call({0.36, 1, 0.36, 1e-3, 0}, 1, strike, 0.5);
        const auto b = black76::value({Type::call, 1, strike, 1, 0.5}, 0.6);
        near(v.price, b.price, 1e-6, "Heston limit price");
        near(v.delta, b.delta, 1e-5, "Heston limit delta");
    }
    {  // calibration recovers the prices that made the quotes
        const heston::Params p{0.25, 3, 0.35, 1.8, -0.25};
        std::vector<heston::Quote> quotes;
        for (const double t : {5 / 365., 20 / 365., 60 / 365., 180 / 365.})
            for (int i = -6; i <= 6; ++i) {
                const double k = 0.35 * i * std::sqrt(t);
                quotes.push_back({t, k, black76::implied_volatility({Type::call, 1, std::exp(k), 1, t}, heston::call(p, 1, std::exp(k), t).price), 1});
            }
        const auto f = heston::calibrate(quotes);
        yes(f.rmse_vol < 1e-4, "Heston calibration error");
        near(f.p.v0, p.v0, 2e-3, "Heston calibration v0");
        near(f.p.rho, p.rho, 1e-2, "Heston calibration rho");
        near(f.p.xi, p.xi, 0.05, "Heston calibration xi");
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
