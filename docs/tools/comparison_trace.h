#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace adaptivesimplex::docs {

struct VertexFrame {
    double x = 0.0;
    double y = 0.0;
    double value = 0.0;
};

struct TriangleFrame {
    std::array<VertexFrame, 3> vertices;
};

struct Snapshot {
    size_t step = 0;
    std::int64_t evaluations = 0;
    std::int64_t refinements = 0;
    double value = 0.0;
    double estimated_error = 0.0;
    double absolute_error = 0.0;
    size_t active_simplices = 0;
    size_t cached_vertices = 0;
    std::vector<TriangleFrame> triangles;
    std::vector<VertexFrame> evaluated_vertices;
};

struct FunctionGrid {
    size_t width = 0;
    size_t height = 0;
    double min_value = 0.0;
    double max_value = 0.0;
    std::vector<double> values;
};

struct RegularGridPoint {
    size_t level = 0;
    size_t samples = 0;
    double value = 0.0;
    double absolute_error = 0.0;
};

template <class Function>
FunctionGrid sample_function_grid(const Function& function, size_t width, size_t height) {
    FunctionGrid grid;
    grid.width = width;
    grid.height = height;
    grid.min_value = std::numeric_limits<double>::infinity();
    grid.max_value = -std::numeric_limits<double>::infinity();
    grid.values.reserve(width * height);

    for (size_t row = 0; row < height; ++row) {
        const double y = (static_cast<double>(row) + 0.5) / static_cast<double>(height);
        for (size_t column = 0; column < width; ++column) {
            const double x = (static_cast<double>(column) + 0.5) / static_cast<double>(width);
            const double value = function(x, y);
            grid.min_value = std::min(grid.min_value, value);
            grid.max_value = std::max(grid.max_value, value);
            grid.values.push_back(value);
        }
    }

    return grid;
}

template <class Function>
double tensor_trapezoid_integral(const Function& function, size_t cells_per_axis) {
    const double h = 1.0 / static_cast<double>(cells_per_axis);
    double sum = 0.0;

    for (size_t row = 0; row <= cells_per_axis; ++row) {
        const double y = static_cast<double>(row) * h;
        const double y_weight = (row == 0 || row == cells_per_axis) ? 0.5 : 1.0;
        for (size_t column = 0; column <= cells_per_axis; ++column) {
            const double x = static_cast<double>(column) * h;
            const double x_weight = (column == 0 || column == cells_per_axis) ? 0.5 : 1.0;
            sum += x_weight * y_weight * function(x, y);
        }
    }

    return sum * h * h;
}

template <class Function>
std::vector<RegularGridPoint> regular_grid_series(const Function& function, double exact,
                                                  size_t min_level, size_t max_level) {
    std::vector<RegularGridPoint> points;
    points.reserve(max_level >= min_level ? max_level - min_level + 1 : 0);

    for (size_t level = min_level; level <= max_level; ++level) {
        const size_t cells_per_axis = size_t{1} << level;
        const size_t samples = (cells_per_axis + 1) * (cells_per_axis + 1);
        const double value = tensor_trapezoid_integral(function, cells_per_axis);
        points.push_back(RegularGridPoint{
            .level = level,
            .samples = samples,
            .value = value,
            .absolute_error = std::abs(value - exact),
        });
    }

    return points;
}

inline RegularGridPoint uniform_for_budget(std::span<const RegularGridPoint> regular_grid,
                                           std::int64_t evaluations, size_t min_level) {
    RegularGridPoint selected = regular_grid.empty() ? RegularGridPoint{} : regular_grid.front();
    for (const auto& point : regular_grid) {
        if (point.level < min_level) {
            continue;
        }
        if (point.samples <= static_cast<size_t>(std::max<std::int64_t>(0, evaluations))) {
            selected = point;
            continue;
        }
        break;
    }
    return selected;
}

inline std::vector<RegularGridPoint>
visible_regular_grid_points(std::span<const RegularGridPoint> regular_grid,
                            std::int64_t max_evaluations, size_t min_level) {
    std::vector<RegularGridPoint> visible;
    for (const auto& point : regular_grid) {
        if (point.level < min_level) {
            continue;
        }
        visible.push_back(point);
        if (point.samples > static_cast<size_t>(std::max<std::int64_t>(0, max_evaluations))) {
            break;
        }
    }
    return visible;
}

}  // namespace adaptivesimplex::docs
