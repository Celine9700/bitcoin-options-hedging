// The fast part of the study. Every mode reads plain text from standard input or its arguments and writes CSV.
//   engine surfaces            rows "time expiry years k vol weight", sorted by time then years
//   engine heston              rows "v0 kappa theta xi rho years k": call price, delta and dv for a forward of 1
//   engine black               rows "type forward strike years vol": price, delta, vega
//   engine simulate            discrete hedging error in a simulated Black world
//   engine bench               speed
#include "heston.hpp"
#include "svi.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

namespace {

struct Row {
    long long time;
    std::string expiry;
    double years, k, vol, weight;
};

std::string build(const std::vector<Row>& rows) {
    std::ostringstream out;
    out.precision(12);
    struct Curve {
        std::string expiry;
        double years;
        std::vector<svi::Point> points;
        svi::Svi s{};
    };
    std::vector<Curve> curves;
    for (const auto& r : rows) {
        if (curves.empty() || curves.back().expiry != r.expiry) curves.push_back({r.expiry, r.years, {}, {}});
        curves.back().points.push_back({r.k, r.vol, r.weight});
    }
    // Last expiry first: a short expiry is not traded at far strikes, so where two curves would cross the shorter one gives way.
    const svi::Svi* after = nullptr;
    for (auto c = curves.rbegin(); c != curves.rend(); ++c) {
        if (c->points.size() < 6) continue;
        c->s = svi::fit(c->points, c->years, after);
        const auto a = svi::check(c->s, after);
        double error = 0, total = 0;
        for (const auto& p : c->points) error += p.weight * std::pow(c->s.volatility(p.k, c->years) - p.vol, 2), total += p.weight;
        out << "svi," << rows[0].time << ',' << c->expiry << ',' << c->years << ',' << c->points.size() << ',' << c->s.a << ',' << c->s.b << ','
            << c->s.rho << ',' << c->s.m << ',' << c->s.sigma << ',' << std::sqrt(error / total) << ',' << a.free() << '\n';
        after = &c->s;
    }
    std::vector<heston::Quote> quotes;
    for (const auto& r : rows)
        if (r.years >= 2.0 / 365) quotes.push_back({r.years, r.k, r.vol, r.weight});
    if (quotes.size() >= 20) {
        const auto f = heston::calibrate(quotes);
        out << "heston," << rows[0].time << ",," << quotes.back().years << ',' << quotes.size() << ',' << f.p.v0 << ',' << f.p.kappa << ','
            << f.p.theta << ',' << f.p.xi << ',' << f.p.rho << ',' << f.rmse_vol << ',' << !f.at_bound << '\n';
    }
    return out.str();
}

void surfaces(unsigned threads) {
    std::vector<std::vector<Row>> times;
    Row r;
    while (std::cin >> r.time >> r.expiry >> r.years >> r.k >> r.vol >> r.weight) {
        if (times.empty() || times.back()[0].time != r.time) times.emplace_back();
        times.back().push_back(r);
    }
    if (!std::cin.eof()) throw std::invalid_argument("a surface row could not be read");
    std::vector<std::string> out(times.size());
    {
        std::vector<std::jthread> pool;
        for (unsigned t = 0; t < threads; ++t)
            pool.emplace_back([&, t] {
                for (std::size_t i = t; i < times.size(); i += threads) out[i] = build(times[i]);
            });
    }
    std::cout << "model,time,expiry,years,points,p1,p2,p3,p4,p5,rmse_vol,ok\n";
    for (const auto& s : out) std::cout << s;
}

void price_heston() {
    heston::Params p{};
    double years, k;
    std::cout.precision(14);
    std::cout << "price,delta,dv\n";
    while (std::cin >> p.v0 >> p.kappa >> p.theta >> p.xi >> p.rho >> years >> k) {
        const auto v = heston::call(p, 1, std::exp(k), years, 1e-10);
        std::cout << v.price << ',' << v.delta << ',' << v.dv << '\n';
    }
}

void price_black() {
    std::string type;
    double forward, strike, years, vol;
    std::cout.precision(17);
    std::cout << "price,delta,vega\n";
    while (std::cin >> type >> forward >> strike >> years >> vol) {
        const auto v = black76::value({type == "C" ? black76::Type::call : black76::Type::put, forward, strike, 1, years}, vol);
        std::cout << v.price << ',' << v.delta << ',' << v.vega << '\n';
    }
}

// Sell one at-the-money call, hedge it at N equally spaced times at its true volatility, pay a cost on every trade.
void simulate(int paths) {
    constexpr double years = 30.0 / 365, vol = 0.5, cost = 5.5e-4;
    std::printf("hedges,error_sd,error_sd_se,theory_sd,mean_cost,theory_cost\n");
    for (const int n : {1, 2, 4, 8, 15, 30, 60, 120, 240, 480}) {
        std::mt19937_64 engine(20261225);
        std::normal_distribution<double> normal;
        const double h = years / n;
        double sum = 0, square = 0, fourth = 0, paid = 0;
        const auto start = black76::value({black76::Type::call, 1, 1, 1, years}, vol);
        for (int i = 0; i < paths; ++i) {
            double f = 1, delta = start.delta, cash = start.price - delta * f, fees = cost * delta;
            for (int s = 1; s <= n; ++s) {
                f *= std::exp(-0.5 * vol * vol * h + vol * std::sqrt(h) * normal(engine));
                const double next = s < n ? black76::value({black76::Type::call, f, 1, 1, years - s * h}, vol).delta : 0;
                cash -= (next - delta) * f;
                fees += cost * std::abs(next - delta) * f;
                delta = next;
            }
            const double error = cash - std::max(f - 1, 0.0);
            sum += error, square += error * error, fourth += error * error * error * error, paid += fees;
        }
        const double m = sum / paths, var = square / paths - m * m, sd = std::sqrt(var);
        // Derman and Kamal: standard deviation about sqrt(pi/4) vega vol / sqrt(N).
        const double theory = std::sqrt(std::numbers::pi / 4) * start.vega * vol / std::sqrt(n);
        // Expected |change in delta| per step is gamma F vol sqrt(2h/pi), and gamma F^2 averages to its starting value.
        const double gamma = start.vega / (vol * years);
        const double theory_cost = cost * (start.delta + 0.5 + gamma * vol * std::sqrt(2 * h / std::numbers::pi) * (n - 1));
        std::printf("%d,%.8f,%.8f,%.8f,%.8f,%.8f\n", n, sd, std::sqrt((fourth / paths - var * var) / paths) / (2 * sd), theory, paid / paths, theory_cost);
    }
}

void bench() {
    using clock = std::chrono::steady_clock;
    const auto time = [](const char* name, int n, auto&& f) {
        std::array<double, 7> t{};
        double keep = 0;
        for (auto& x : t) {
            const auto a = clock::now();
            for (int i = 0; i < n; ++i) keep += f(i);
            x = std::chrono::duration<double, std::nano>(clock::now() - a).count() / n;
        }
        std::ranges::sort(t);
        std::printf("%s,%.1f,%.1f,%.1f,%d\n", name, t[3], t[0], t[6], keep == 0.123 ? 1 : 0);
    };
    const heston::Params p{0.25, 3, 0.3, 1.5, -0.2};
    std::vector<heston::Quote> quotes;
    std::vector<svi::Point> points;
    for (const double t : {7 / 365., 14 / 365., 30 / 365., 60 / 365., 90 / 365., 180 / 365., 270 / 365.}) {
        const heston::Slice s(p, t, 1, 1e-12);
        for (int i = -10; i <= 10; ++i) {
            const double k = 0.25 * i * std::sqrt(t), strike = std::exp(k);
            const double v = black76::implied_volatility({black76::Type::call, 1, strike, 1, t}, s.call(1, strike).price);
            quotes.push_back({t, k, v, 1});
            if (t == 30 / 365.) points.push_back({k, v, 1});
        }
    }
    std::printf("operation,median_ns,fastest_ns,slowest_ns,unused\n");
    time("black_price_delta_vega", 200000, [](int i) { return black76::value({black76::Type::call, 1, 0.8 + 1e-6 * i, 1, 0.1}, 0.5).price; });
    time("black_implied_volatility", 50000, [](int i) { return black76::implied_volatility({black76::Type::call, 1, 1.1, 1, 0.1}, 0.02 + 1e-7 * i); });
    time("heston_price_delta_dv", 2000, [&](int i) { return heston::call(p, 1, 0.8 + 1e-4 * i, 0.1, 1e-10).price; });
    time("svi_fit_21_points", 5, [&](int) { return svi::fit(points, 30 / 365., nullptr).a; });
    time("heston_calibration_147_quotes", 3, [&](int) { return heston::calibrate(quotes).p.v0; });
}

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    const std::string mode = argc > 1 ? argv[1] : "";
    try {
        if (mode == "surfaces") surfaces(argc > 2 ? static_cast<unsigned>(std::stoul(argv[2])) : 2);
        else if (mode == "heston") price_heston();
        else if (mode == "black") price_black();
        else if (mode == "simulate") simulate(argc > 2 ? std::stoi(argv[2]) : 100000);
        else if (mode == "bench") bench();
        else return std::cerr << "modes: surfaces, heston, black, simulate, bench\n", 2;
    } catch (const std::exception& e) {
        return std::cerr << e.what() << '\n', 1;
    }
}
