// The fast part of the study. Every mode reads plain text from standard input or its arguments and writes CSV.
//   engine surfaces            rows "time expiry years k vol weight", sorted by time then years
//   engine heston              rows "v0 kappa theta xi rho years k": call price, delta and dv for a forward of 1
//   engine black               rows "type forward strike years vol": price, delta, vega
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

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    const std::string mode = argc > 1 ? argv[1] : "";
    try {
        if (mode == "surfaces") surfaces(argc > 2 ? static_cast<unsigned>(std::stoul(argv[2])) : 2);
        else if (mode == "heston") price_heston();
        else if (mode == "black") price_black();
        else return std::cerr << "modes: surfaces, heston, black\n", 2;
    } catch (const std::exception& e) {
        return std::cerr << e.what() << '\n', 1;
    }
}
