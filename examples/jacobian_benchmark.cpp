// Time the coordinate and evaluator overhead with a constant-cost model.
// This benchmark has no wall-clock pass threshold.
#include "eonopt/core.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

int main() {
    using namespace eonopt;
    using Clock = std::chrono::steady_clock;
    constexpr std::size_t repetitions = 5;
    std::cout << "parameters,calls_per_jacobian,median_ms\n";
    for (std::size_t n : {128u, 512u, 1024u}) {
        std::vector<Parameter> parameters;
        for (std::size_t j = 0; j < n; ++j)
            parameters.push_back({std::to_string(j), 0.01, 100., Scale::logarithmic});
        Evaluator evaluator(ParameterSpace(std::move(parameters)),
                            [](const Vector& x) { return Vector{x[0]}; });
        const Vector u(n, 0.5);
        Vector times;
        for (std::size_t r = 0; r < repetitions; ++r) {
            const auto start = Clock::now();
            const Matrix J = jacobian(evaluator, u, 1e-5, true);
            const auto elapsed = Clock::now() - start;
            times.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
            if (J.size() != 1 || J.front().size() != n || evaluator.calls() != (r+1)*(2*n+1))
                throw std::runtime_error("incorrect Jacobian shape or callback count");
            for (std::size_t j = 0; j < n; ++j)
                if (!(std::abs(J[0][j] - (j == 0 ? 1. : 0.)) < 1e-8))
                    throw std::runtime_error("incorrect physical derivative");
        }
        std::sort(times.begin(), times.end());
        std::cout << n << ',' << evaluator.calls()/repetitions << ',' << times[repetitions/2] << '\n';
    }
}
