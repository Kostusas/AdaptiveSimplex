#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex_examples/comparison_trace.h"
#include "adaptivesimplex_examples/level_set_function.h"
#include "adaptivesimplex_examples/readme_renderer.h"
#include "adaptivesimplex_examples/two_peak_function.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace adaptive = adaptivesimplex::adaptive;
namespace core = adaptivesimplex::core;
namespace examples = adaptivesimplex::examples;

std::string option_value(int argc, char** argv, const std::string& name, std::string fallback) {
    for (int index = 1; index + 1 < argc; ++index) {
        if (argv[index] == name) {
            return argv[index + 1];
        }
    }
    return fallback;
}

int option_int(int argc, char** argv, const std::string& name, int fallback) {
    return std::stoi(option_value(argc, argv, name, std::to_string(fallback)));
}

std::string frame_path(const std::filesystem::path& output_dir, size_t frame_index) {
    std::ostringstream name;
    name << "frame_" << std::setw(4) << std::setfill('0') << frame_index << ".ppm";
    return (output_dir / name.str()).string();
}

examples::Snapshot capture_level_set_snapshot(
    const core::Geometry& geometry,
    const core::VertexCache<examples::LevelSetVertexValue>& cache,
    const examples::LevelSetIndicator2D& function,
    const adaptive::StepEvent<examples::LevelSetEstimateValue>& event) {
    examples::Snapshot snapshot;
    snapshot.step = event.step;
    snapshot.work = event.work;
    snapshot.refinements = event.refinements;
    snapshot.value = event.value.integral;
    snapshot.estimated_error = event.error_scalar;
    snapshot.absolute_error = std::abs(event.value.integral - function.exact_integral());
    snapshot.active_simplices = geometry.simplices().n_active();
    snapshot.cached_vertices = cache.size();

    const auto active = geometry.simplices().active_simplices();
    snapshot.triangles.reserve(active.size());
    for (const auto simplex_id : active) {
        const auto& simplex = geometry.simplices().simplex(simplex_id);
        examples::TriangleFrame triangle;
        for (size_t index = 0; index < simplex.vertex_ids.size(); ++index) {
            const auto vertex_id = simplex.vertex_ids[index];
            const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
            triangle.vertices[index] = examples::VertexFrame{
                .x = point[0],
                .y = point[1],
                .value = function(point[0], point[1]),
            };
        }
        snapshot.triangles.push_back(triangle);
    }

    snapshot.evaluated_vertices.reserve(cache.size());
    for (auto vertex_id = core::VertexId{0}; vertex_id < geometry.vertices().size(); ++vertex_id) {
        if (!cache.contains(vertex_id)) {
            continue;
        }
        const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
        snapshot.evaluated_vertices.push_back(examples::VertexFrame{
            .x = point[0],
            .y = point[1],
            .value = function(point[0], point[1]),
        });
    }

    return snapshot;
}

examples::Snapshot capture_two_peak_snapshot(const core::Geometry& geometry,
                                             const core::VertexCache<double>& cache,
                                             const examples::TwoPeakFunction2D& function,
                                             const adaptive::StepEvent<double>& event) {
    examples::Snapshot snapshot;
    snapshot.step = event.step;
    snapshot.work = event.work;
    snapshot.refinements = event.refinements;
    snapshot.value = event.value;
    snapshot.estimated_error = event.error_scalar;
    snapshot.absolute_error = std::abs(event.value - function.exact_integral());
    snapshot.active_simplices = geometry.simplices().n_active();
    snapshot.cached_vertices = cache.size();

    const auto active = geometry.simplices().active_simplices();
    snapshot.triangles.reserve(active.size());
    for (const auto simplex_id : active) {
        const auto& simplex = geometry.simplices().simplex(simplex_id);
        examples::TriangleFrame triangle;
        for (size_t index = 0; index < simplex.vertex_ids.size(); ++index) {
            const auto vertex_id = simplex.vertex_ids[index];
            const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
            triangle.vertices[index] = examples::VertexFrame{
                .x = point[0],
                .y = point[1],
                .value = cache.contains(vertex_id) ? cache.get(vertex_id) : function(point[0], point[1]),
            };
        }
        snapshot.triangles.push_back(triangle);
    }

    snapshot.evaluated_vertices.reserve(cache.size());
    for (auto vertex_id = core::VertexId{0}; vertex_id < geometry.vertices().size(); ++vertex_id) {
        if (!cache.contains(vertex_id)) {
            continue;
        }
        const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
        snapshot.evaluated_vertices.push_back(examples::VertexFrame{
            .x = point[0],
            .y = point[1],
            .value = cache.get(vertex_id),
        });
    }

    return snapshot;
}

template <class RenderCase>
void write_frames(const std::filesystem::path& output_dir, size_t frames, int width, int height,
                  RenderCase render_case) {
    std::filesystem::create_directories(output_dir);
    for (size_t frame = 0; frame < frames; ++frame) {
        render_case(frame, frame_path(output_dir, frame));
    }
}

void print_ffmpeg_commands(const std::string& case_name, const std::filesystem::path& output_dir) {
    const auto palette = std::filesystem::path("docs/generated") / (case_name + "_palette.png");
    const auto gif = std::filesystem::path("docs/assets") / (case_name + "_comparison.gif");
    std::cout << "ffmpeg -y -framerate 12 -i " << (output_dir / "frame_%04d.ppm").string()
              << " -vf \"palettegen\" " << palette.string() << "\n";
    std::cout << "ffmpeg -y -framerate 12 -i " << (output_dir / "frame_%04d.ppm").string()
              << " -i " << palette.string() << " -lavfi \"paletteuse\" " << gif.string()
              << "\n";
}

void run_level_set_case(const std::filesystem::path& output_dir, size_t frames, int width,
                        int height) {
    auto function = examples::LevelSetIndicator2D{};
    auto geometry = examples::level_set_geometry();
    auto cache = core::VertexCache<examples::LevelSetVertexValue>{};
    auto integrand = examples::LevelSetIntegrand{cache, function};

    std::vector<examples::Snapshot> snapshots;
    const auto observer = [&](const adaptive::StepEvent<examples::LevelSetEstimateValue>& event) {
        snapshots.push_back(capture_level_set_snapshot(geometry, cache, function, event));
    };
    const auto result = adaptive::run(geometry, integrand, examples::level_set_options(), observer);
    if (!result.converged || snapshots.empty()) {
        throw std::runtime_error("level-set case did not converge");
    }

    const auto function_grid = examples::sample_function_grid(function, 300, 300);
    const auto regular_grid = examples::regular_grid_series(function, function.exact_integral(), 2, 13);
    const auto max_work = snapshots.back().work;
    const auto visible_regular = examples::visible_regular_grid_points(regular_grid, max_work, 2);

    write_frames(output_dir, frames, width, height, [&](size_t frame, const std::string& path) {
        const size_t source_index = frames <= 1
                                        ? 0
                                        : static_cast<size_t>(std::llround(
                                              static_cast<double>(frame) *
                                              static_cast<double>(snapshots.size() - 1) /
                                              static_cast<double>(frames - 1)
                                          ));
        examples::render_readme_frame(path, examples::ReadmeCaseKind::level_set, function_grid,
                                      snapshots, regular_grid, visible_regular, source_index, 2,
                                      "level-set cut-simplex integration",
                                      examples::InsetCorner::top_left, width, height);
    });
    print_ffmpeg_commands("level_set", output_dir);
}

void run_two_peak_case(const std::filesystem::path& output_dir, size_t frames, int width,
                       int height) {
    auto function = examples::TwoPeakFunction2D{};
    auto geometry = examples::two_peak_geometry();
    auto cache = core::VertexCache<double>{};
    auto integrand = examples::TwoPeakIntegrand{cache, function};

    std::vector<examples::Snapshot> snapshots;
    const auto observer = [&](const adaptive::StepEvent<double>& event) {
        snapshots.push_back(capture_two_peak_snapshot(geometry, cache, function, event));
    };
    const auto result = adaptive::run(geometry, integrand, examples::two_peak_options(), observer);
    if (!result.converged || snapshots.empty()) {
        throw std::runtime_error("two-peak case did not converge");
    }

    const auto function_grid = examples::sample_function_grid(function, 240, 240);
    const auto regular_grid = examples::regular_grid_series(function, function.exact_integral(), 2, 12);
    const auto max_work = snapshots.back().work;
    const auto visible_regular = examples::visible_regular_grid_points(regular_grid, max_work, 2);

    write_frames(output_dir, frames, width, height, [&](size_t frame, const std::string& path) {
        const size_t source_index = frames <= 1
                                        ? 0
                                        : static_cast<size_t>(std::llround(
                                              static_cast<double>(frame) *
                                              static_cast<double>(snapshots.size() - 1) /
                                              static_cast<double>(frames - 1)
                                          ));
        examples::render_readme_frame(path, examples::ReadmeCaseKind::two_peak, function_grid,
                                      snapshots, regular_grid, visible_regular, source_index, 2,
                                      "smooth two-peak integration",
                                      examples::InsetCorner::bottom_left, width, height);
    });
    print_ffmpeg_commands("two_peak", output_dir);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto case_name = option_value(argc, argv, "--case", "level-set");
        const auto output_dir = std::filesystem::path(
            option_value(argc, argv, "--output-dir", "docs/generated/level_set_frames")
        );
        const auto frames = static_cast<size_t>(option_int(argc, argv, "--frames", 96));
        const int width = option_int(argc, argv, "--width", 1000);
        const int height = option_int(argc, argv, "--height", 520);

        if (frames == 0) {
            throw std::runtime_error("--frames must be positive");
        }
        if (width <= 0 || height <= 0) {
            throw std::runtime_error("--width and --height must be positive");
        }

        if (case_name == "level-set") {
            run_level_set_case(output_dir, frames, width, height);
        } else if (case_name == "two-peak") {
            run_two_peak_case(output_dir, frames, width, height);
        } else {
            throw std::runtime_error("unknown --case: " + case_name);
        }

        std::cout << "wrote " << frames << " frames to " << output_dir.string() << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
