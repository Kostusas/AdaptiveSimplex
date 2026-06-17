#pragma once

#include "adaptivesimplex/adaptive/types.h"
#include "adaptivesimplex/cut.h"
#include "adaptivesimplex/core/geometry.h"
#include "adaptivesimplex/core/root_mesh.h"
#include "adaptivesimplex/core/vertex_cache.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace adaptivesimplex::examples {

struct LevelSetVertexValue {
    double level_value = 0.0;
    double payload = 1.0;
};

struct LevelSetEstimateValue {
    double integral = 0.0;
    double interface_error = 0.0;

    LevelSetEstimateValue& operator+=(const LevelSetEstimateValue& other) {
        integral += other.integral;
        interface_error += other.interface_error;
        return *this;
    }

    LevelSetEstimateValue& operator-=(const LevelSetEstimateValue& other) {
        integral -= other.integral;
        interface_error -= other.interface_error;
        return *this;
    }
};

class LevelSetIndicator2D {
  public:
    double operator()(double x, double y) const {
        return level_value(x, y) <= level() ? 1.0 : 0.0;
    }

    double level_value(double x, double y) const {
        const double dx = x - center_x_;
        const double dy = y - center_y_;
        const double xr = std::cos(rotation_) * dx + std::sin(rotation_) * dy;
        const double yr = -std::sin(rotation_) * dx + std::cos(rotation_) * dy;
        const double scaled_x = xr / semi_axis_a_;
        const double scaled_y = yr / semi_axis_b_;
        return scaled_x * scaled_x + scaled_y * scaled_y;
    }

    double level() const {
        return 1.0;
    }

    double exact_integral() const {
        return std::acos(-1.0) * semi_axis_a_ * semi_axis_b_;
    }

    double center_x() const {
        return center_x_;
    }
    double center_y() const {
        return center_y_;
    }
    double semi_axis_a() const {
        return semi_axis_a_;
    }
    double semi_axis_b() const {
        return semi_axis_b_;
    }
    double rotation() const {
        return rotation_;
    }

  private:
    static constexpr double center_x_ = 0.53;
    static constexpr double center_y_ = 0.47;
    static constexpr double semi_axis_a_ = 0.30;
    static constexpr double semi_axis_b_ = 0.18;
    static constexpr double rotation_ = 0.65;
};

struct LevelSetIntegrand {
    using vertex_value_type = LevelSetVertexValue;
    using value_type = LevelSetEstimateValue;

    core::VertexCache<LevelSetVertexValue>& vertex_cache;
    LevelSetIndicator2D function;

    core::VertexCache<LevelSetVertexValue>& cache() {
        return vertex_cache;
    }
    LevelSetEstimateValue zero_value() const {
        return {};
    }
    double error_norm(LevelSetEstimateValue correction) const {
        return std::abs(correction.integral) + std::max(0.0, correction.interface_error);
    }

    LevelSetVertexValue evaluate_vertex(core::Geometry& geometry, core::VertexId vertex_id) const {
        const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
        return LevelSetVertexValue{
            .level_value = function.level_value(point[0], point[1]),
            .payload = 1.0,
        };
    }

    double simplex_value(const core::Geometry& geometry, core::SimplexId simplex_id) const {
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

    std::vector<adaptive::Estimate<LevelSetEstimateValue>>
    estimate_simplices(core::Geometry& geometry, std::span<const core::SimplexId> simplex_ids,
                       std::uint32_t preview_depth) const {
        std::vector<adaptive::Estimate<LevelSetEstimateValue>> estimates;
        estimates.reserve(simplex_ids.size());
        for (const auto simplex_id : simplex_ids) {
            const double coarse = simplex_value(geometry, simplex_id);
            double preview = 0.0;
            const auto preview_ids = geometry.preview_active(simplex_id, preview_depth);
            for (const auto preview_id : preview_ids) {
                preview += simplex_value(geometry, preview_id);
            }
            const double integral_correction = preview - coarse;
            const double interface_error = interface_uncertainty(geometry, preview_ids);
            estimates.push_back(adaptive::Estimate<LevelSetEstimateValue>{
                .value =
                    LevelSetEstimateValue{
                        .integral = preview,
                        .interface_error = interface_error,
                    },
                .correction =
                    LevelSetEstimateValue{
                        .integral = integral_correction,
                        .interface_error = interface_error,
                    },
                .indicator = std::abs(integral_correction) + interface_error,
            });
        }
        return estimates;
    }
};

inline core::Geometry level_set_geometry() {
    return core::root_geometry(2, 2);
}

inline adaptive::Options level_set_options() {
    return adaptive::Options{
        .target_error = 5e-3,
        .max_refinements = 2048,
        .preview_depth = 2,
        .min_refinement_batch_size = 1,
        .max_refinement_batch_size = 4,
    };
}

} // namespace adaptivesimplex::examples
