#include "tight_binding/adaptive_simplex.h"

#include "core/root_mesh.h"

#include <utility>

namespace adaptivesimplex::tight_binding {

TightBindingAdaptiveSimplex::TightBindingAdaptiveSimplex(
    Provider provider,
    std::uint32_t root_level,
    double tol
)
    : geometry_(core::root_geometry(provider.ndim(), root_level)),
      ndof_(provider.ndof()),
      spectral_bound_(provider.spectral_bound()),
      cache_(std::move(provider)),
      evaluator_(geometry_, cache_, ndof_, spectral_bound_, tol) {}

ChargeResult TightBindingAdaptiveSimplex::solve_charge(
    double filling,
    const ChargeOptions &options
) {
    ChargeIntegrator<Evaluator> charge(geometry_, evaluator_);
    return charge.solve(filling, options);
}

DensityResult TightBindingAdaptiveSimplex::integrate_density(
    double mu,
    const DensityComponents &components,
    const DensityOptions &options
) {
    DensityIntegrator<Evaluator> density(geometry_, evaluator_);
    return density.integrate(mu, components, options);
}

}  // namespace adaptivesimplex::tight_binding
