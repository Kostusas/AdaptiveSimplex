#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex_examples/level_set_function.h"

#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
    namespace adaptive = adaptivesimplex::adaptive;
    namespace core = adaptivesimplex::core;
    namespace examples = adaptivesimplex::examples;

    auto function = examples::LevelSetIndicator2D{};
    auto geometry = examples::level_set_geometry();
    auto cache = core::VertexCache<examples::LevelSetVertexValue>{};
    auto integrand = examples::LevelSetIntegrand{cache, function};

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
