#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex_examples/two_peak_function.h"

#include <cassert>
#include <cmath>

int main() {
    namespace adaptive = adaptivesimplex::adaptive;
    namespace core = adaptivesimplex::core;
    namespace examples = adaptivesimplex::examples;

    auto function = examples::TwoPeakFunction2D{};
    const double exact = function.exact_integral();
    assert(std::isfinite(exact));
    assert(exact > 0.0);

    auto geometry = examples::two_peak_geometry();
    auto cache = core::VertexCache<double>{};
    auto integrand = examples::TwoPeakIntegrand{cache, function};

    size_t observed_steps = 0;
    const auto observer = [&](const adaptive::StepEvent<double>& event) {
        assert(std::isfinite(event.value));
        assert(std::isfinite(event.correction));
        assert(std::isfinite(event.error_scalar));
        ++observed_steps;
    };

    const auto result = adaptive::run(geometry, integrand, examples::two_peak_options(), observer);
    assert(result.converged);
    assert(observed_steps > 1);
    assert(result.error_scalar <= examples::two_peak_options().target_error);
    assert(std::abs(result.value - exact) < 5e-3);
    assert(cache.size() == static_cast<size_t>(result.work));
    assert(geometry.simplices().n_active() > 0);

    return 0;
}
