#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex_examples/two_peak_function.h"

#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
    namespace adaptive = adaptivesimplex::adaptive;
    namespace core = adaptivesimplex::core;
    namespace examples = adaptivesimplex::examples;

    // This smooth two-peak function is useful as a counterexample: adaptive
    // refinement is not automatically better than tensor grids for smooth
    // low-dimensional integrals.
    auto function = examples::TwoPeakFunction2D{};

    // Geometry starts from a coarse simplex mesh over [0, 1]^2.
    auto geometry = examples::two_peak_geometry();

    // The cache stores f(x, y) values at mesh vertices so refinement can reuse
    // existing function evaluations.
    auto cache = core::VertexCache<double>{};

    // The integrand supplies vertex evaluation, simplex quadrature, and the
    // local refinement score required by adaptive::run.
    auto integrand = examples::make_two_peak_integrand(cache, function);

    // The adaptive loop refines until the estimated correction is below the
    // requested target or the refinement limit is reached.
    const auto result = adaptive::run(geometry, integrand, examples::two_peak_options());
    const double exact = function.exact_integral();

    std::cout << std::setprecision(17);
    std::cout << "integral ~= " << result.integral << "\n";
    std::cout << "exact = " << exact << "\n";
    std::cout << "absolute error = " << std::abs(result.integral - exact) << "\n";
    std::cout << "estimated error = " << result.stopping_error << "\n";
    std::cout << "evaluations = " << result.evaluations << "\n";
    std::cout << "refinements = " << result.refinements << "\n";
    std::cout << "active simplices = " << geometry.simplices().n_active() << "\n";
    std::cout << "cached vertices = " << cache.size() << "\n";

    return result.converged ? 0 : 1;
}
