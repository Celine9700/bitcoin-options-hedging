// The fast part of the study. Every mode reads plain text from standard input or its arguments and writes CSV.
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
        if (mode == "heston") price_heston();
        else if (mode == "black") price_black();
        else return std::cerr << "modes: heston, black\n", 2;
    } catch (const std::exception& e) {
        return std::cerr << e.what() << '\n', 1;
    }
}
