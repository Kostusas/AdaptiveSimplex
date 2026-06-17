#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex_examples/level_set_function.h"

#include <cassert>
#include <cmath>

int main() {
    namespace adaptive = adaptivesimplex::adaptive;
    namespace core = adaptivesimplex::core;
    namespace examples = adaptivesimplex::examples;

    auto function = examples::LevelSetIndicator2D{};
    const double exact = function.exact_integral();
    const double expected = std::acos(-1.0) * function.semi_axis_a() * function.semi_axis_b();
    assert(std::isfinite(exact));
    assert(std::abs(exact - expected) < 1e-15);

    auto geometry = examples::level_set_geometry();
    auto cache = core::VertexCache<examples::LevelSetVertexValue>{};
    auto integrand = examples::LevelSetIntegrand{cache, function};

    size_t observed_steps = 0;
    const auto observer = [&](const adaptive::StepEvent<examples::LevelSetEstimateValue>& event) {
        assert(std::isfinite(event.value.integral));
        assert(std::isfinite(event.correction.integral));
        assert(std::isfinite(event.correction.interface_error));
        assert(std::isfinite(event.error_scalar));
        ++observed_steps;
    };

    const auto result = adaptive::run(geometry, integrand, examples::level_set_options(), observer);
    assert(result.converged);
    assert(observed_steps > 0);
    assert(result.work > 0);
    assert(cache.size() == static_cast<size_t>(result.work));
    assert(std::isfinite(std::abs(result.value.integral - exact)));
    assert(geometry.simplices().n_active() > 0);

    return 0;
}
