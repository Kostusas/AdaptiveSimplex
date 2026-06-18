#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex/adaptive/dense_value.h"
#include "adaptivesimplex/adaptive/simplex_integrand.h"
#include "adaptivesimplex/core/root_mesh.h"
#include "adaptivesimplex/core/vertex_cache.h"

#include <iostream>
#include <span>
#include <vector>

namespace adaptive = adaptivesimplex::adaptive;
namespace core = adaptivesimplex::core;

struct VectorSignedCorrectionError {
    template <class IntegralValue> using state_type = IntegralValue;

    template <class IntegralValue> IntegralValue zero() const {
        return {};
    }

    template <class IntegralValue>
    IntegralValue contribution(const adaptive::SimplexEstimate<IntegralValue>& estimate) const {
        return estimate.correction;
    }

    template <class IntegralValue>
    void add(IntegralValue& state, const IntegralValue& contribution) const {
        state += contribution;
    }

    template <class IntegralValue>
    void remove(IntegralValue& state, const IntegralValue& contribution) const {
        state -= contribution;
    }

    template <class IntegralValue> double error(const IntegralValue& state) const {
        return state.max_abs();
    }
};

int main() {
    using VectorValue = adaptive::DenseValue<double>;

    // Start with a coarse 1D mesh over [0, 1].
    auto geometry = core::root_geometry(1, 2);
    auto cache = core::VertexCache<VectorValue>{};

    const auto vector_score = [](const auto& local) {
        return local.correction.max_abs();
    };

    auto integrand = adaptive::simplex_integrand(
        cache,
        [](std::span<const double> point) {
            const double x = point[0];
            return VectorValue(std::vector<double>{x, x * x});
        },
        [](const core::Geometry& geometry, core::SimplexId simplex_id,
           const core::VertexCache<VectorValue>& vertex_cache) {
            const auto& simplex = geometry.simplices().simplex(simplex_id);
            auto value = VectorValue{};
            for (const auto vertex_id : simplex.vertex_ids) {
                value += vertex_cache.get(vertex_id);
            }
            const double scale = simplex.volume / static_cast<double>(simplex.vertex_ids.size());
            for (auto index = size_t{0}; index < value.size(); ++index) {
                value[index] *= scale;
            }
            return value;
        },
        adaptive::estimation_policies{
            .stopping_global_error = VectorSignedCorrectionError{},
            .refinement_score = vector_score,
        }
    );

    const auto result = adaptive::run(geometry, integrand, adaptive::Options{
        .target_error = 1e-4,
        .max_refinements = 128,
        .preview_depth = 1,
    });

    std::cout << "integral[0] ~= " << result.integral[0] << "\n";
    std::cout << "integral[1] ~= " << result.integral[1] << "\n";
    std::cout << "estimated error = " << result.stopping_error << "\n";
    return result.converged ? 0 : 1;
}
