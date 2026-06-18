#pragma once

#include "adaptivesimplex/adaptive/types.h"
#include "adaptivesimplex/core/geometry.h"
#include "adaptivesimplex/core/root_mesh.h"
#include "adaptivesimplex/core/vertex_cache.h"
#include "adaptivesimplex/cut.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace adaptivesimplex::benchmarks {

namespace adaptive = adaptivesimplex::adaptive;
namespace core = adaptivesimplex::core;
namespace cut = adaptivesimplex::cut;

inline constexpr double pi = 3.141592653589793238462643383279502884;

struct LevelSetBenchVertex {
    double level_value = 0.0;
};

struct LevelSetBenchValue {
    double integral = 0.0;
    double interface_error = 0.0;

    LevelSetBenchValue& operator+=(const LevelSetBenchValue& other) {
        integral += other.integral;
        interface_error += other.interface_error;
        return *this;
    }

    LevelSetBenchValue& operator-=(const LevelSetBenchValue& other) {
        integral -= other.integral;
        interface_error -= other.interface_error;
        return *this;
    }
};

struct LevelSetBenchStoppingError {
    template <class IntegralValue> using state_type = LevelSetBenchValue;

    template <class IntegralValue> LevelSetBenchValue zero() const {
        return {};
    }

    template <class IntegralValue>
    LevelSetBenchValue contribution(const adaptive::SimplexEstimate<IntegralValue>& estimate) const {
        return estimate.correction;
    }

    template <class IntegralValue>
    void add(LevelSetBenchValue& state, const LevelSetBenchValue& contribution) const {
        state += contribution;
    }

    template <class IntegralValue>
    void remove(LevelSetBenchValue& state, const LevelSetBenchValue& contribution) const {
        state -= contribution;
    }

    template <class IntegralValue> double error(const LevelSetBenchValue& state) const {
        return std::abs(state.integral) + std::max(0.0, state.interface_error);
    }
};

template <size_t Dimension>
struct EllipsoidLevelSet {
    std::array<double, Dimension> center{};
    std::array<double, Dimension> axes{};

    double level() const {
        return 1.0;
    }

    std::array<double, Dimension> rotate(std::span<const double> point) const {
        std::array<double, Dimension> delta{};
        for (size_t index = 0; index < Dimension; ++index) {
            delta[index] = point[index] - center[index];
        }

        if constexpr (Dimension == 2) {
            constexpr double theta = 0.65;
            return {
                std::cos(theta) * delta[0] + std::sin(theta) * delta[1],
                -std::sin(theta) * delta[0] + std::cos(theta) * delta[1],
            };
        } else {
            constexpr double z_angle = 0.55;
            constexpr double y_angle = 0.35;
            constexpr double x_angle = -0.25;

            const double x0 = std::cos(z_angle) * delta[0] - std::sin(z_angle) * delta[1];
            const double y0 = std::sin(z_angle) * delta[0] + std::cos(z_angle) * delta[1];
            const double z0 = delta[2];

            const double x1 = std::cos(y_angle) * x0 + std::sin(y_angle) * z0;
            const double y1 = y0;
            const double z1 = -std::sin(y_angle) * x0 + std::cos(y_angle) * z0;

            return {
                x1,
                std::cos(x_angle) * y1 - std::sin(x_angle) * z1,
                std::sin(x_angle) * y1 + std::cos(x_angle) * z1,
            };
        }
    }

    double level_value(std::span<const double> point) const {
        const auto rotated = rotate(point);
        double sum = 0.0;
        for (size_t index = 0; index < Dimension; ++index) {
            const double scaled = rotated[index] / axes[index];
            sum += scaled * scaled;
        }
        return sum;
    }

    double exact_volume() const {
        if constexpr (Dimension == 2) {
            return pi * axes[0] * axes[1];
        } else {
            return (4.0 / 3.0) * pi * axes[0] * axes[1] * axes[2];
        }
    }
};

template <size_t Dimension>
EllipsoidLevelSet<Dimension> default_level_set();

template <>
inline EllipsoidLevelSet<2> default_level_set<2>() {
    return EllipsoidLevelSet<2>{
        .center = {0.53, 0.47},
        .axes = {0.30, 0.18},
    };
}

template <>
inline EllipsoidLevelSet<3> default_level_set<3>() {
    return EllipsoidLevelSet<3>{
        .center = {0.51, 0.48, 0.54},
        .axes = {0.28, 0.21, 0.17},
    };
}

template <size_t Dimension>
struct LevelSetBenchIntegrand {
    using vertex_value_type = LevelSetBenchVertex;
    using integral_value_type = LevelSetBenchValue;

    core::VertexCache<LevelSetBenchVertex>& vertex_cache;
    EllipsoidLevelSet<Dimension> function;

    mutable std::int64_t cut_calls = 0;
    mutable std::int64_t estimate_calls = 0;
    mutable std::int64_t simplex_value_calls = 0;

    core::VertexCache<LevelSetBenchVertex>& cache() {
        return vertex_cache;
    }

    LevelSetBenchStoppingError stopping_global_error() const {
        return {};
    }

    LevelSetBenchVertex evaluate_vertex(core::Geometry& geometry, core::VertexId vertex_id) const {
        const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
        return LevelSetBenchVertex{
            .level_value = function.level_value(std::span<const double>(point.data(), Dimension)),
        };
    }

    double simplex_value(const core::Geometry& geometry, core::SimplexId simplex_id) const {
        ++simplex_value_calls;
        ++cut_calls;
        const auto moments = cut::simplex_moments(
            geometry,
            simplex_id,
            [&](core::VertexId vertex_id) {
                return vertex_cache.get(vertex_id).level_value;
            },
            cut::LevelOptions{.level = function.level()}
        );
        return moments.volume;
    }

    bool simplex_straddles_interface(const core::Geometry& geometry,
                                     core::SimplexId simplex_id) const {
        const auto& simplex = geometry.simplices().simplex(simplex_id);
        double min_level_value = vertex_cache.get(simplex.vertex_ids.front()).level_value;
        double max_level_value = min_level_value;
        for (const auto vertex_id : simplex.vertex_ids) {
            const double level_value = vertex_cache.get(vertex_id).level_value;
            min_level_value = std::min(min_level_value, level_value);
            max_level_value = std::max(max_level_value, level_value);
        }
        return min_level_value <= function.level() && max_level_value >= function.level();
    }

    double interface_uncertainty(const core::Geometry& geometry,
                                 std::span<const core::SimplexId> simplex_ids) const {
        double uncertainty = 0.0;
        for (const auto simplex_id : simplex_ids) {
            if (simplex_straddles_interface(geometry, simplex_id)) {
                uncertainty += geometry.simplices().simplex(simplex_id).volume;
            }
        }
        return uncertainty;
    }

    std::vector<adaptive::SimplexEstimate<LevelSetBenchValue>>
    estimate_simplices(core::Geometry& geometry, std::span<const core::SimplexId> simplex_ids,
                       std::uint32_t preview_depth) const {
        std::vector<adaptive::SimplexEstimate<LevelSetBenchValue>> estimates;
        estimates.reserve(simplex_ids.size());
        for (const auto simplex_id : simplex_ids) {
            ++estimate_calls;
            const double coarse = simplex_value(geometry, simplex_id);
            double preview = 0.0;
            const auto preview_ids = geometry.preview_active(simplex_id, preview_depth);
            for (const auto preview_id : preview_ids) {
                preview += simplex_value(geometry, preview_id);
            }
            const double integral_correction = preview - coarse;
            const double interface_error = interface_uncertainty(geometry, preview_ids);
            estimates.push_back(adaptive::SimplexEstimate<LevelSetBenchValue>{
                .coarse =
                    LevelSetBenchValue{
                        .integral = coarse,
                        .interface_error = 0.0,
                    },
                .preview =
                    LevelSetBenchValue{
                        .integral = preview,
                        .interface_error = interface_error,
                    },
                .correction =
                    LevelSetBenchValue{
                        .integral = integral_correction,
                        .interface_error = interface_error,
                    },
                .refinement_score = std::abs(integral_correction) + interface_error,
            });
        }
        return estimates;
    }
};

template <size_t Dimension>
LevelSetBenchVertex evaluate_vertex_value(const core::Geometry& geometry,
                                          core::VertexId vertex_id,
                                          const EllipsoidLevelSet<Dimension>& function) {
    const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
    return LevelSetBenchVertex{
        .level_value = function.level_value(std::span<const double>(point.data(), Dimension)),
    };
}

}  // namespace adaptivesimplex::benchmarks
