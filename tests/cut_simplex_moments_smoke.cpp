#include "adaptivesimplex/cut.h"
#include "adaptivesimplex/core/root_mesh.h"
#include "adaptivesimplex/core/vertex_cache.h"

#include <cassert>
#include <cmath>
#include <vector>

namespace {

void assert_near(double actual, double expected, double tolerance = 1e-12) {
    assert(std::abs(actual - expected) <= tolerance);
}

void assert_moment_sum(const adaptivesimplex::cut::SimplexMoments& moments) {
    double sum = 0.0;
    for (const double moment : moments.barycentric_moments) {
        sum += moment;
    }
    assert_near(sum, moments.volume);
}

struct SpectralLike {
    std::vector<double> eigenvalues;
    double weight = 0.0;
};

}  // namespace

int main() {
    namespace core = adaptivesimplex::core;
    namespace cut = adaptivesimplex::cut;

    {
        const std::vector<double> level_values{1.0, 2.0, 3.0};
        const auto moments = cut::simplex_moments(0.5, level_values);
        assert(moments.kind == cut::SimplexCutKind::empty);
        assert_near(moments.volume, 0.0);
        for (const double moment : moments.barycentric_moments) {
            assert_near(moment, 0.0);
        }
        assert_moment_sum(moments);
    }

    {
        const std::vector<double> level_values{-1.0, -2.0, -3.0};
        const auto moments = cut::simplex_moments(0.5, level_values);
        assert(moments.kind == cut::SimplexCutKind::full);
        assert_near(moments.volume, 0.5);
        for (const double moment : moments.barycentric_moments) {
            assert_near(moment, 1.0 / 6.0);
        }
        assert_moment_sum(moments);
    }

    {
        const std::vector<double> inside{-1.0};
        const auto inside_moments = cut::simplex_moments(1.0, inside);
        assert(inside_moments.kind == cut::SimplexCutKind::full);
        assert_near(inside_moments.volume, 1.0);
        assert_near(inside_moments.barycentric_moments[0], 1.0);
        assert_moment_sum(inside_moments);

        const std::vector<double> outside{1.0};
        const auto outside_moments = cut::simplex_moments(1.0, outside);
        assert(outside_moments.kind == cut::SimplexCutKind::empty);
        assert_near(outside_moments.volume, 0.0);
        assert_near(outside_moments.barycentric_moments[0], 0.0);
        assert_moment_sum(outside_moments);
    }

    {
        const std::vector<double> level_values{-1.0, 1.0};
        const auto moments = cut::simplex_moments(1.0, level_values);
        assert(moments.kind == cut::SimplexCutKind::partial);
        assert_near(moments.volume, 0.5);
        assert_near(moments.barycentric_moments[0], 3.0 / 8.0);
        assert_near(moments.barycentric_moments[1], 1.0 / 8.0);
        assert_moment_sum(moments);
    }

    {
        const std::vector<double> level_values{0.0, 0.0, 0.0};
        const auto moments =
            cut::simplex_moments(0.5, level_values, cut::LevelOptions{.level = 0.0});
        assert(moments.kind == cut::SimplexCutKind::on_level);
        assert_near(moments.volume, 0.0);
        for (const double moment : moments.barycentric_moments) {
            assert_near(moment, 0.0);
        }
        assert_moment_sum(moments);
    }

    {
        const std::vector<double> level_values{1.0 + 1e-4, 1.0 - 1e-4, 1.0};
        const auto moments = cut::simplex_moments(
            0.5,
            level_values,
            cut::LevelOptions{.level = 1.0, .level_tolerance = 1e-3}
        );
        assert(moments.kind == cut::SimplexCutKind::on_level);
        assert_near(moments.volume, 0.0);
        for (const double moment : moments.barycentric_moments) {
            assert_near(moment, 0.0);
        }
        assert_moment_sum(moments);
    }

    {
        const std::vector<double> level_values{0.0, 1.0};
        const auto moments =
            cut::simplex_moments(1.0, level_values, cut::LevelOptions{.level = 0.0});
        assert(moments.kind == cut::SimplexCutKind::empty);
        assert_near(moments.volume, 0.0);
        assert_moment_sum(moments);
    }

    {
        const std::vector<double> level_values{-1.0, 0.0};
        const auto moments =
            cut::simplex_moments(1.0, level_values, cut::LevelOptions{.level = 0.0});
        assert(moments.kind == cut::SimplexCutKind::full);
        assert_near(moments.volume, 1.0);
        assert_near(moments.barycentric_moments[0], 0.5);
        assert_near(moments.barycentric_moments[1], 0.5);
        assert_moment_sum(moments);
    }

    {
        const std::vector<double> level_values{0.0, 2.0};
        const auto moments =
            cut::simplex_moments(1.0, level_values, cut::LevelOptions{.level = 1.0});
        assert(moments.kind == cut::SimplexCutKind::partial);
        assert_near(moments.volume, 0.5);
        assert_near(moments.barycentric_moments[0], 3.0 / 8.0);
        assert_near(moments.barycentric_moments[1], 1.0 / 8.0);
        assert_moment_sum(moments);
    }

    {
        const std::vector<double> level_values{-1.0, 1.0, 1.0};
        const auto moments = cut::simplex_moments(0.5, level_values);
        assert(moments.kind == cut::SimplexCutKind::partial);
        assert_near(moments.volume, 1.0 / 8.0);
        assert_near(moments.barycentric_moments[0], 1.0 / 12.0);
        assert_near(moments.barycentric_moments[1], 1.0 / 48.0);
        assert_near(moments.barycentric_moments[2], 1.0 / 48.0);
        assert_moment_sum(moments);
    }

    {
        const std::vector<double> level_values{-1.0, 0.0, 1.0};
        const auto moments =
            cut::simplex_moments(0.5, level_values, cut::LevelOptions{.level = 0.0});
        assert(std::isfinite(moments.volume));
        assert(moments.volume > 0.0);
        assert(moments.volume < 0.5);
        for (const double moment : moments.barycentric_moments) {
            assert(std::isfinite(moment));
        }
        assert_moment_sum(moments);
    }

    {
        const std::vector<double> level_values{-1.0, -1.0, 1.0};
        const auto moments = cut::simplex_moments(0.5, level_values);
        assert(moments.kind == cut::SimplexCutKind::partial);
        assert_near(moments.volume, 3.0 / 8.0);
        assert_near(moments.barycentric_moments[0], 7.0 / 48.0);
        assert_near(moments.barycentric_moments[1], 7.0 / 48.0);
        assert_near(moments.barycentric_moments[2], 1.0 / 12.0);
        assert_moment_sum(moments);
    }

    {
        const std::vector<double> level_values{-1.0, 1.0, 1.0, 1.0};
        const auto moments = cut::simplex_moments(1.0 / 6.0, level_values);
        assert(moments.kind == cut::SimplexCutKind::partial);
        assert_near(moments.volume, 1.0 / 48.0);
        assert_near(moments.barycentric_moments[0], 5.0 / 384.0);
        assert_near(moments.barycentric_moments[1], 1.0 / 384.0);
        assert_near(moments.barycentric_moments[2], 1.0 / 384.0);
        assert_near(moments.barycentric_moments[3], 1.0 / 384.0);
        assert_moment_sum(moments);
    }

    {
        auto geometry = core::root_geometry(1, 0);
        auto cache = core::VertexCache<SpectralLike>{};
        const auto simplex_id = geometry.simplices().active_simplices()[0];
        const auto& simplex = geometry.simplices().simplex(simplex_id);

        cache.insert(simplex.vertex_ids[0], SpectralLike{{-1.0}, 2.0});
        cache.insert(simplex.vertex_ids[1], SpectralLike{{1.0}, 6.0});

        const auto moments = cut::simplex_moments(
            geometry,
            simplex_id,
            [&](core::VertexId vertex_id) {
                return cache.get(vertex_id).eigenvalues[0];
            }
        );
        assert_near(moments.volume, 0.5);

        const double integral = cut::integrate_simplex_linear(
            geometry,
            simplex_id,
            moments,
            [&](core::VertexId vertex_id) {
                return cache.get(vertex_id).weight;
            }
        );
        assert_near(integral, 1.5);
    }

    return 0;
}
