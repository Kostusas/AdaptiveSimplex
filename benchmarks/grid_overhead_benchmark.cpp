#include "adaptivesimplex/core/root_mesh.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

int repetitions_from_args(int argc, char** argv) {
    for (int index = 1; index + 1 < argc; ++index) {
        if (std::string(argv[index]) == "--repetitions") {
            return std::max(1, std::atoi(argv[index + 1]));
        }
    }
    return 5;
}

int rounds_from_args(int argc, char** argv) {
    for (int index = 1; index + 1 < argc; ++index) {
        if (std::string(argv[index]) == "--rounds") {
            return std::max(1, std::atoi(argv[index + 1]));
        }
    }
    return 9;
}

} // namespace

int main(int argc, char** argv) {
    namespace core = adaptivesimplex::core;
    using Clock = std::chrono::steady_clock;

    try {
        const int repetitions = repetitions_from_args(argc, argv);
        const int rounds = rounds_from_args(argc, argv);

        for (int repetition = 0; repetition < repetitions; ++repetition) {
            const auto start = Clock::now();
            auto geometry = core::root_geometry(2, 2);
            const auto initial_simplices = geometry.simplices().size();

            for (int round = 0; round < rounds; ++round) {
                const auto active = geometry.simplices().active_simplices();
                std::vector<core::SimplexId> selected(active.begin(), active.end());
                geometry.refine_active(selected);
            }
            const auto stop = Clock::now();

            const auto total_simplices = geometry.simplices().size();
            const auto created_simplices = total_simplices - initial_simplices;
            const auto elapsed = std::chrono::duration<double, std::milli>(stop - start).count();
            const double ns_per_created_simplex =
                created_simplices == 0
                    ? 0.0
                    : elapsed * 1'000'000.0 / static_cast<double>(created_simplices);

            std::cout << std::setprecision(17);
            std::cout << "{\"benchmark\":\"grid_overhead\",";
            std::cout << "\"repetition\":" << repetition << ",";
            std::cout << "\"rounds\":" << rounds << ",";
            std::cout << "\"elapsed_ms\":" << elapsed << ",";
            std::cout << "\"active_simplices\":" << geometry.simplices().n_active() << ",";
            std::cout << "\"total_simplices\":" << total_simplices << ",";
            std::cout << "\"vertices\":" << geometry.vertices().size() << ",";
            std::cout << "\"created_simplices\":" << created_simplices << ",";
            std::cout << "\"ns_per_created_simplex\":" << ns_per_created_simplex << "}\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
