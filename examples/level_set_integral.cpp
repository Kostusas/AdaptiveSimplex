#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex_examples/level_set_function.h"

#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
    namespace adaptive = adaptivesimplex::adaptive;
    namespace core = adaptivesimplex::core;
    namespace examples = adaptivesimplex::examples;

    // This example integrates the occupied part of a rotated ellipse:
    //     level_value(x, y) <= 1
    // The integrand uses cut-simplex moments, so each simplex contributes the
    // clipped area implied by linearly interpolated vertex level values.
    auto function = examples::LevelSetIndicator2D{};

    // Geometry owns the adaptive simplex mesh over [0, 1]^2.
    auto geometry = examples::level_set_geometry();

    // VertexCache stores only newly evaluated vertices. Reused vertices are not
    // counted again as function work.
    auto cache = core::VertexCache<examples::LevelSetVertexValue>{};

    // The integrand connects the function, cache, and simplex contribution rule
    // to the generic adaptive loop.
    auto integrand = examples::LevelSetIntegrand{cache, function};

    // adaptive::run evaluates missing vertices, estimates active simplices, and
    // refines the simplices with the largest local indicators.
    const auto result = adaptive::run(geometry, integrand, examples::level_set_options());
    const double exact = function.exact_integral();

    std::cout << std::setprecision(17);
    std::cout << "integral ~= " << result.value.integral << "\n";
    std::cout << "exact = " << exact << "\n";
    std::cout << "absolute error = " << std::abs(result.value.integral - exact) << "\n";
    std::cout << "estimated error = " << result.error_scalar << "\n";
    std::cout << "work = " << result.work << "\n";
    std::cout << "refinements = " << result.refinements << "\n";
    std::cout << "active simplices = " << geometry.simplices().n_active() << "\n";
    std::cout << "cached vertices = " << cache.size() << "\n";

    return result.converged ? 0 : 1;
}
