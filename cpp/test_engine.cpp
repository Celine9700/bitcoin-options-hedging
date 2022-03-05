#include "black76.hpp"

#include <iostream>

namespace {
int failures = 0, checks = 0;
void near(double got, double want, double tolerance, const char* what) {
    ++checks;
    if (!(std::abs(got - want) <= tolerance)) ++failures, std::cerr << what << ": got " << got << ", want " << want << '\n';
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
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures != 0;
}
