#include "level_set_benchmark_common.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace bench = adaptivesimplex::benchmarks;
namespace core = adaptivesimplex::core;
namespace cut = adaptivesimplex::cut;

using Clock = std::chrono::steady_clock;

enum class DimensionFilter {
    all,
    two,
    three,
};

int repetitions_from_args(int argc, char** argv) {
    for (int index = 1; index + 1 < argc; ++index) {
        if (std::string(argv[index]) == "--repetitions") {
            return std::max(1, std::atoi(argv[index + 1]));
        }
    }
    return 5;
}

DimensionFilter dimension_from_args(int argc, char** argv) {
    for (int index = 1; index + 1 < argc; ++index) {
        if (std::string(argv[index]) != "--dimension") {
            continue;
        }
        const auto value = std::string(argv[index + 1]);
        if (value == "all") {
            return DimensionFilter::all;
        }
        if (value == "2") {
            return DimensionFilter::two;
        }
        if (value == "3") {
            return DimensionFilter::three;
        }
        throw std::runtime_error("--dimension must be one of: all, 2, 3");
    }
    return DimensionFilter::all;
}

template <size_t Dimension>
std::vector<int> default_rounds() {
    if constexpr (Dimension == 2) {
        return {1, 2, 3, 4, 5, 6, 7, 8};
    } else {
        return {1, 2, 3, 4, 5};
    }
}

template <size_t Dimension>
void run_case(int rounds, int repetition) {
    const auto build_start = Clock::now();
    auto geometry = core::root_geometry(Dimension, 2);
    for (int round = 0; round < rounds; ++round) {
        const auto active = geometry.simplices().active_simplices();
        const auto selected = std::vector<core::SimplexId>(active.begin(), active.end());
        geometry.refine_active(selected);
    }
    const auto build_stop = Clock::now();

    const auto function = bench::default_level_set<Dimension>();
    auto cache = core::VertexCache<bench::LevelSetBenchVertex>{};

    const auto fill_start = Clock::now();
    for (auto vertex_id = core::VertexId{0}; vertex_id < geometry.vertices().size(); ++vertex_id) {
        cache.insert(vertex_id, bench::evaluate_vertex_value(geometry, vertex_id, function));
    }
    const auto fill_stop = Clock::now();

    const auto active = geometry.simplices().active_simplices();
    const auto active_simplices = std::vector<core::SimplexId>(active.begin(), active.end());

    double volume = 0.0;
    const auto cut_start = Clock::now();
    for (const auto simplex_id : active_simplices) {
        const auto moments = cut::simplex_moments(
            geometry,
            simplex_id,
            [&](core::VertexId vertex_id) {
                return cache.get(vertex_id).level_value;
            },
            cut::LevelOptions{.level = function.level()}
        );
        volume += moments.volume;
    }
    const auto cut_stop = Clock::now();

    const auto build_mesh_ms =
        std::chrono::duration<double, std::milli>(build_stop - build_start).count();
    const auto fill_cache_ms =
        std::chrono::duration<double, std::milli>(fill_stop - fill_start).count();
    const auto cut_all_simplices_ms =
        std::chrono::duration<double, std::milli>(cut_stop - cut_start).count();
    const auto vertices = geometry.vertices().size();
    const auto active_count = active_simplices.size();
    const double ns_per_vertex =
        vertices == 0 ? 0.0 : fill_cache_ms * 1'000'000.0 / static_cast<double>(vertices);
    const double ns_per_cut =
        active_count == 0
            ? 0.0
            : cut_all_simplices_ms * 1'000'000.0 / static_cast<double>(active_count);
    const double exact = function.exact_volume();

    std::cout << std::setprecision(17);
    std::cout << "{\"benchmark\":\"level_set_overhead\",";
    std::cout << "\"dimension\":" << Dimension << ",";
    std::cout << "\"repetition\":" << repetition << ",";
    std::cout << "\"rounds\":" << rounds << ",";
    std::cout << "\"build_mesh_ms\":" << build_mesh_ms << ",";
    std::cout << "\"fill_cache_ms\":" << fill_cache_ms << ",";
    std::cout << "\"cut_all_simplices_ms\":" << cut_all_simplices_ms << ",";
    std::cout << "\"vertices\":" << vertices << ",";
    std::cout << "\"active_simplices\":" << active_count << ",";
    std::cout << "\"total_simplices\":" << geometry.simplices().size() << ",";
    std::cout << "\"volume\":" << volume << ",";
    std::cout << "\"exact\":" << exact << ",";
    std::cout << "\"absolute_error\":" << std::abs(volume - exact) << ",";
    std::cout << "\"ns_per_vertex_cache_fill\":" << ns_per_vertex << ",";
    std::cout << "\"ns_per_cut_simplex\":" << ns_per_cut << "}\n";
}

template <size_t Dimension>
void run_dimension(int repetitions) {
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        for (const auto rounds : default_rounds<Dimension>()) {
            run_case<Dimension>(rounds, repetition);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const int repetitions = repetitions_from_args(argc, argv);
        const auto dimension = dimension_from_args(argc, argv);

        if (dimension == DimensionFilter::all || dimension == DimensionFilter::two) {
            run_dimension<2>(repetitions);
        }
        if (dimension == DimensionFilter::all || dimension == DimensionFilter::three) {
            run_dimension<3>(repetitions);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
