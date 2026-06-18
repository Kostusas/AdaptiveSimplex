#include "level_set_benchmark_common.h"

#include "adaptivesimplex/adaptive/adaptive_loop.h"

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

namespace adaptive = adaptivesimplex::adaptive;
namespace bench = adaptivesimplex::benchmarks;
namespace core = adaptivesimplex::core;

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
struct RunCapture {
    bool saw_event = false;
    std::int64_t evaluations = 0;
    std::int64_t refinements = 0;
    double estimated_error = 0.0;
    bench::LevelSetBenchValue integral{};

    void observe(const adaptive::StepEvent<bench::LevelSetBenchValue>& event) {
        saw_event = true;
        evaluations = event.evaluations;
        refinements = event.refinements;
        estimated_error = event.stopping_error;
        integral = event.integral;
    }
};

template <size_t Dimension>
void run_case(size_t budget, int repetition) {
    auto geometry = core::root_geometry(Dimension, 2);
    auto cache = core::VertexCache<bench::LevelSetBenchVertex>{};
    auto function = bench::default_level_set<Dimension>();
    auto integrand = bench::LevelSetBenchIntegrand<Dimension>{cache, function};
    auto capture = RunCapture<Dimension>{};
    auto converged = false;

    const auto options = adaptive::Options{
        .target_error = 1e-300,
        .max_refinements = static_cast<std::int64_t>(budget),
        .preview_depth = 2,
        .min_refinement_batch_size = 1,
        .max_refinement_batch_size = 4,
    };

    const auto start = Clock::now();
    try {
        const auto result = adaptive::run(
            geometry, integrand, options,
            [&](const adaptive::StepEvent<bench::LevelSetBenchValue>& event) {
                capture.observe(event);
            });
        converged = result.converged;
    } catch (const std::runtime_error& error) {
        const auto message = std::string(error.what());
        if (!capture.saw_event || message.find("did not converge") == std::string::npos) {
            throw;
        }
        converged = false;
    }
    const auto stop = Clock::now();

    if (!capture.saw_event) {
        throw std::runtime_error("level_set_scaling: adaptive run produced no samples");
    }

    const auto elapsed_ms = std::chrono::duration<double, std::milli>(stop - start).count();
    const double elapsed_seconds = std::max(elapsed_ms / 1000.0, 1e-30);
    const double vertex_rate = static_cast<double>(capture.evaluations) / elapsed_seconds;
    const double cut_rate = static_cast<double>(integrand.cut_calls) / elapsed_seconds;
    const double ns_per_vertex =
        capture.evaluations == 0
            ? 0.0
            : elapsed_ms * 1'000'000.0 / static_cast<double>(capture.evaluations);
    const double ns_per_cut = integrand.cut_calls == 0
                                  ? 0.0
                                  : elapsed_ms * 1'000'000.0 /
                                        static_cast<double>(integrand.cut_calls);
    const double exact = function.exact_volume();
    const double absolute_error = std::abs(capture.integral.integral - exact);

    std::cout << std::setprecision(17);
    std::cout << "{\"benchmark\":\"level_set_scaling\",";
    std::cout << "\"dimension\":" << Dimension << ",";
    std::cout << "\"repetition\":" << repetition << ",";
    std::cout << "\"budget_refinements\":" << budget << ",";
    std::cout << "\"elapsed_ms\":" << elapsed_ms << ",";
    std::cout << "\"evaluations\":" << capture.evaluations << ",";
    std::cout << "\"cached_vertices\":" << cache.size() << ",";
    std::cout << "\"refinements\":" << capture.refinements << ",";
    std::cout << "\"active_simplices\":" << geometry.simplices().n_active() << ",";
    std::cout << "\"total_simplices\":" << geometry.simplices().size() << ",";
    std::cout << "\"cut_calls\":" << integrand.cut_calls << ",";
    std::cout << "\"simplex_value_calls\":" << integrand.simplex_value_calls << ",";
    std::cout << "\"estimate_calls\":" << integrand.estimate_calls << ",";
    std::cout << "\"value\":" << capture.integral.integral << ",";
    std::cout << "\"exact\":" << exact << ",";
    std::cout << "\"absolute_error\":" << absolute_error << ",";
    std::cout << "\"estimated_error\":" << capture.estimated_error << ",";
    std::cout << "\"converged\":" << (converged ? "true" : "false") << ",";
    std::cout << "\"vertex_evaluations_per_second\":" << vertex_rate << ",";
    std::cout << "\"cut_calls_per_second\":" << cut_rate << ",";
    std::cout << "\"ns_per_vertex_evaluation\":" << ns_per_vertex << ",";
    std::cout << "\"ns_per_cut_call\":" << ns_per_cut << "}\n";
}

template <size_t Dimension>
void run_dimension(int repetitions) {
    const std::vector<size_t> budgets = [] {
        if constexpr (Dimension == 2) {
            return std::vector<size_t>{64, 128, 256, 512, 1024, 2048, 4096};
        } else {
            return std::vector<size_t>{32, 64, 128, 256, 512, 1024, 2048};
        }
    }();

    for (int repetition = 0; repetition < repetitions; ++repetition) {
        for (const auto budget : budgets) {
            run_case<Dimension>(budget, repetition);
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
