#pragma once

#include "adaptivesimplex/core/geometry.h"
#include "adaptivesimplex/core/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace adaptivesimplex::cut {

enum class SimplexCutKind {
    empty,
    full,
    partial,
    on_level,
};

struct LevelOptions {
    double level = 0.0;
    double level_tolerance = 1e-14;
};

struct SimplexMoments {
    SimplexCutKind kind = SimplexCutKind::empty;
    double volume = 0.0;
    std::vector<double> barycentric_moments;
};

namespace detail {

struct BarycentricVertex {
    std::vector<double> lambda;
    double level_value = 0.0;
};

struct SplitSimplex {
    std::vector<BarycentricVertex> vertices;
    double volume = 0.0;
};

inline double level_scale(std::span<const double> level_values, double level) {
    double scale = 1.0;
    for (const double level_value : level_values) {
        scale = std::max(scale, std::abs(level_value - level));
    }
    return scale;
}

inline SplitSimplex initial_simplex(double simplex_volume, std::span<const double> level_values,
                                    double level) {
    SplitSimplex simplex;
    simplex.volume = simplex_volume;
    simplex.vertices.resize(level_values.size());
    for (size_t index = 0; index < level_values.size(); ++index) {
        auto& vertex = simplex.vertices[index];
        vertex.lambda.assign(level_values.size(), 0.0);
        vertex.lambda[index] = 1.0;
        vertex.level_value = level_values[index] - level;
    }
    return simplex;
}

inline BarycentricVertex interpolate_zero_crossing(const BarycentricVertex& left,
                                                   const BarycentricVertex& right) {
    const double denominator = left.level_value - right.level_value;
    if (denominator == 0.0) {
        throw std::runtime_error("cut::simplex_moments: invalid zero crossing");
    }

    const double t = left.level_value / denominator;
    BarycentricVertex vertex;
    vertex.lambda.resize(left.lambda.size());
    for (size_t index = 0; index < left.lambda.size(); ++index) {
        vertex.lambda[index] = (1.0 - t) * left.lambda[index] + t * right.lambda[index];
    }
    vertex.level_value = 0.0;
    return vertex;
}

inline void accumulate(const SplitSimplex& simplex, SimplexMoments& moments) {
    const auto nvertices = simplex.vertices.size();
    moments.volume += simplex.volume;

    for (size_t moment_index = 0; moment_index < nvertices; ++moment_index) {
        double lambda_sum = 0.0;
        for (const auto& vertex : simplex.vertices) {
            lambda_sum += vertex.lambda[moment_index];
        }
        moments.barycentric_moments[moment_index] +=
            simplex.volume * lambda_sum / static_cast<double>(nvertices);
    }
}

inline void clip_and_accumulate(const SplitSimplex& simplex, SimplexMoments& moments,
                                double epsilon, size_t depth, size_t max_depth) {
    if (depth > max_depth) {
        throw std::runtime_error("cut::simplex_moments: recursion depth exceeded");
    }

    bool has_positive = false;
    bool has_negative = false;
    size_t negative_index = 0;
    size_t positive_index = 0;

    for (size_t index = 0; index < simplex.vertices.size(); ++index) {
        const double level_value = simplex.vertices[index].level_value;
        if (level_value > epsilon) {
            if (!has_positive) {
                positive_index = index;
            }
            has_positive = true;
        }
        if (level_value < -epsilon) {
            if (!has_negative) {
                negative_index = index;
            }
            has_negative = true;
        }
    }

    if (!has_positive) {
        accumulate(simplex, moments);
        return;
    }
    if (!has_negative) {
        return;
    }

    const auto& negative = simplex.vertices[negative_index];
    const auto& positive = simplex.vertices[positive_index];
    const double denominator = negative.level_value - positive.level_value;
    if (denominator == 0.0) {
        throw std::runtime_error("cut::simplex_moments: invalid split edge");
    }

    const double t = negative.level_value / denominator;
    if (!(t > 0.0 && t < 1.0)) {
        throw std::runtime_error("cut::simplex_moments: split fraction out of range");
    }

    const auto crossing = interpolate_zero_crossing(negative, positive);

    auto inside_side = simplex;
    auto outside_side = simplex;

    inside_side.vertices[positive_index] = crossing;
    outside_side.vertices[negative_index] = crossing;

    inside_side.volume = t * simplex.volume;
    outside_side.volume = (1.0 - t) * simplex.volume;

    clip_and_accumulate(inside_side, moments, epsilon, depth + 1, max_depth);
    clip_and_accumulate(outside_side, moments, epsilon, depth + 1, max_depth);
}

inline SimplexCutKind classify(double cut_volume, double simplex_volume, double tolerance) {
    const double scale = std::max(1.0, std::abs(simplex_volume));
    const double epsilon = tolerance * scale;
    if (cut_volume <= epsilon) {
        return SimplexCutKind::empty;
    }
    if (std::abs(cut_volume - simplex_volume) <= epsilon) {
        return SimplexCutKind::full;
    }
    return SimplexCutKind::partial;
}

}  // namespace detail

inline SimplexMoments simplex_moments(double simplex_volume, std::span<const double> level_values,
                                      LevelOptions options = {}) {
    if (level_values.empty()) {
        throw std::runtime_error("cut::simplex_moments: level_values must not be empty");
    }
    if (!std::isfinite(simplex_volume) || simplex_volume < 0.0) {
        throw std::runtime_error("cut::simplex_moments: simplex_volume must be finite and nonnegative");
    }
    if (!std::isfinite(options.level)) {
        throw std::runtime_error("cut::simplex_moments: level must be finite");
    }
    if (!std::isfinite(options.level_tolerance) || options.level_tolerance < 0.0) {
        throw std::runtime_error(
            "cut::simplex_moments: level_tolerance must be finite and nonnegative"
        );
    }
    for (const double level_value : level_values) {
        if (!std::isfinite(level_value)) {
            throw std::runtime_error("cut::simplex_moments: level values must be finite");
        }
    }

    SimplexMoments moments;
    moments.barycentric_moments.assign(level_values.size(), 0.0);

    const double epsilon = options.level_tolerance *
                           detail::level_scale(level_values, options.level);
    const bool all_on_level = std::all_of(
        level_values.begin(),
        level_values.end(),
        [level = options.level, epsilon](double level_value) {
            return std::abs(level_value - level) <= epsilon;
        }
    );
    if (all_on_level) {
        moments.kind = SimplexCutKind::on_level;
        return moments;
    }

    const auto simplex = detail::initial_simplex(simplex_volume, level_values, options.level);
    const size_t nvertices = level_values.size();
    const size_t max_depth = 4 * nvertices * nvertices;

    detail::clip_and_accumulate(simplex, moments, epsilon, 0, max_depth);
    moments.kind = detail::classify(moments.volume, simplex_volume, options.level_tolerance);
    return moments;
}

template <class LevelValueAtVertex>
SimplexMoments simplex_moments(const core::Geometry& geometry, core::SimplexId simplex_id,
                               LevelValueAtVertex&& level_value_at_vertex,
                               LevelOptions options = {}) {
    const auto& simplex = geometry.simplices().simplex(simplex_id);
    std::vector<double> level_values;
    level_values.reserve(simplex.vertex_ids.size());
    for (const auto vertex_id : simplex.vertex_ids) {
        level_values.push_back(static_cast<double>(level_value_at_vertex(vertex_id)));
    }
    return simplex_moments(simplex.volume, std::span<const double>(level_values.data(),
                                                                   level_values.size()),
                           options);
}

template <class ValueAtVertex>
double integrate_simplex_linear(const core::Geometry& geometry, core::SimplexId simplex_id,
                                const SimplexMoments& moments,
                                ValueAtVertex&& value_at_vertex) {
    const auto& simplex = geometry.simplices().simplex(simplex_id);
    if (moments.barycentric_moments.size() != simplex.vertex_ids.size()) {
        throw std::runtime_error(
            "cut::integrate_simplex_linear: moment count does not match simplex"
        );
    }

    double integral = 0.0;
    for (size_t index = 0; index < simplex.vertex_ids.size(); ++index) {
        integral += static_cast<double>(value_at_vertex(simplex.vertex_ids[index])) *
                    moments.barycentric_moments[index];
    }
    return integral;
}

}  // namespace adaptivesimplex::cut
