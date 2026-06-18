#pragma once

#include "adaptivesimplex/adaptive/simplex_integrand.h"
#include "adaptivesimplex/cut.h"
#include "adaptivesimplex/core/geometry.h"
#include "adaptivesimplex/core/root_mesh.h"
#include "adaptivesimplex/core/vertex_cache.h"

#include <cmath>
#include <span>

namespace adaptivesimplex::examples {

struct LevelSetVertexValue {
    double level_value = 0.0;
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

inline auto make_level_set_integrand(core::VertexCache<LevelSetVertexValue>& cache,
                                     LevelSetIndicator2D function) {
    return adaptive::simplex_integrand(
        cache,
        [function](std::span<const double> point) {
            return LevelSetVertexValue{
                .level_value = function.level_value(point[0], point[1]),
            };
        },
        [function](const core::Geometry& geometry, core::SimplexId simplex_id,
                   const core::VertexCache<LevelSetVertexValue>& vertex_cache) {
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
    );
}

inline core::Geometry level_set_geometry() {
    return core::root_geometry(2, 2);
}

inline adaptive::Options level_set_options() {
    return adaptive::Options{
        .target_error = 5e-4,
        .max_refinements = 2048,
        .preview_depth = 2,
        .min_refinement_batch_size = 1,
        .max_refinement_batch_size = 4,
    };
}

} // namespace adaptivesimplex::examples
