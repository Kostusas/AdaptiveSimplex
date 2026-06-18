#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex_examples/two_peak_function.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

int repetitions_from_args(int argc, char** argv) {
    for (int index = 1; index + 1 < argc; ++index) {
        if (std::string(argv[index]) == "--repetitions") {
            return std::max(1, std::atoi(argv[index + 1]));
        }
    }
    return 5;
}

} // namespace

int main(int argc, char** argv) {
    namespace adaptive = adaptivesimplex::adaptive;
    namespace core = adaptivesimplex::core;
    namespace examples = adaptivesimplex::examples;
    using Clock = std::chrono::steady_clock;

    try {
        const int repetitions = repetitions_from_args(argc, argv);
        const auto function = examples::TwoPeakFunction2D{};
        const double exact = function.exact_integral();

        for (int repetition = 0; repetition < repetitions; ++repetition) {
            auto geometry = examples::two_peak_geometry();
            auto cache = core::VertexCache<double>{};
            auto integrand = examples::make_two_peak_integrand(cache, function);

            const auto start = Clock::now();
            const auto result = adaptive::run(geometry, integrand, examples::two_peak_options());
            const auto stop = Clock::now();
            const auto elapsed = std::chrono::duration<double, std::milli>(stop - start).count();
            const double seconds = elapsed / 1000.0;

            std::cout << std::setprecision(17);
            std::cout << "{\"benchmark\":\"two_peak\",";
            std::cout << "\"repetition\":" << repetition << ",";
            std::cout << "\"elapsed_ms\":" << elapsed << ",";
            std::cout << "\"refinements\":" << result.refinements << ",";
            std::cout << "\"evaluations\":" << result.evaluations << ",";
            std::cout << "\"refinements_per_second\":"
                      << (seconds > 0.0 ? static_cast<double>(result.refinements) / seconds : 0.0)
                      << ",";
            std::cout << "\"vertex_evaluations_per_second\":"
                      << (seconds > 0.0 ? static_cast<double>(result.evaluations) / seconds : 0.0)
                      << ",";
            std::cout << "\"absolute_error\":" << std::abs(result.integral - exact) << ",";
            std::cout << "\"estimated_error\":" << result.stopping_error << ",";
            std::cout << "\"active_simplices\":" << geometry.simplices().n_active() << ",";
            std::cout << "\"cached_vertices\":" << cache.size() << "}\n";

            if (!result.converged) {
                return 1;
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
