#include "core/geometry.h"
#include "core/root_mesh.h"
#include "tight_binding/adaptive_simplex.h"
#include "tight_binding/density_components.h"
#include "tight_binding/provider.h"
#include "tight_binding/types.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <complex>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace core = ::adaptivesimplex::core;
namespace tb = ::adaptivesimplex::tight_binding;

namespace adaptivesimplex::bindings_python {

using Float2D = nb::ndarray<nb::numpy, const double, nb::ndim<2>, nb::c_contig>;
using Int1D = nb::ndarray<nb::numpy, const std::int64_t, nb::ndim<1>, nb::c_contig>;
using Int2D = nb::ndarray<nb::numpy, const std::int64_t, nb::ndim<2>, nb::c_contig>;
using Complex3D =
    nb::ndarray<nb::numpy, const std::complex<double>, nb::ndim<3>, nb::c_contig>;

std::uint32_t root_level_from_python(std::int64_t root_level) {
    if (root_level < 0 || root_level >= 31) {
        throw std::runtime_error("root_level must be in [0, 31)");
    }
    return static_cast<std::uint32_t>(root_level);
}

std::uint32_t refinement_depth_from_python(std::int64_t depth) {
    if (depth < 0 || depth > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("refinement depth must be non-negative and in uint32 range");
    }
    return static_cast<std::uint32_t>(depth);
}

core::SimplexId simplex_id_from_python(std::int64_t simplex_id) {
    if (simplex_id < 0) {
        throw std::runtime_error("simplex_id must be non-negative");
    }
    const auto value = static_cast<std::uint64_t>(simplex_id);
    if (value > static_cast<std::uint64_t>(std::numeric_limits<core::SimplexId>::max())) {
        throw std::runtime_error("simplex_id out of range");
    }
    return static_cast<core::SimplexId>(value);
}

std::vector<core::SimplexId> simplex_ids_from_python(Int1D simplex_ids) {
    std::vector<core::SimplexId> selected;
    selected.reserve(simplex_ids.shape(0));
    for (size_t index = 0; index < simplex_ids.shape(0); ++index) {
        selected.push_back(simplex_id_from_python(simplex_ids.data()[index]));
    }
    return selected;
}

template <typename T>
nb::ndarray<nb::numpy, T> make_array(
    std::vector<T> &&data,
    std::initializer_list<size_t> shape
) {
    T *raw = new T[data.size()];
    std::move(data.begin(), data.end(), raw);
    nb::capsule owner(raw, [](void *p) noexcept { delete[] static_cast<T *>(p); });
    return nb::ndarray<nb::numpy, T>(raw, shape, owner);
}

tb::TightBindingProvider provider_from_arrays(Int2D keys, Complex3D matrices) {
    const size_t nterms = keys.shape(0);
    const size_t ndim = keys.shape(1);
    if (matrices.shape(0) != nterms) {
        throw std::runtime_error("tb::TightBindingProvider: term axis mismatch");
    }
    if (matrices.shape(1) != matrices.shape(2)) {
        throw std::runtime_error("tb::TightBindingProvider: matrices must be square");
    }
    std::vector<std::int64_t> key_data(keys.data(), keys.data() + nterms * ndim);
    const size_t ndof = matrices.shape(1);
    std::vector<std::complex<double>> matrix_data(
        matrices.data(),
        matrices.data() + nterms * ndof * ndof
    );
    return tb::TightBindingProvider(ndim, ndof, std::move(key_data), std::move(matrix_data));
}

tb::DensityComponents density_components_from_arrays(
    size_t ndof,
    Float2D keys,
    Int1D rows,
    Int1D cols,
    Int1D key_indices
) {
    const size_t key_count = keys.shape(0);
    const size_t ndim = keys.shape(1);
    std::vector<double> key_data(keys.data(), keys.data() + key_count * ndim);
    std::vector<std::int64_t> row_data(rows.data(), rows.data() + rows.shape(0));
    std::vector<std::int64_t> col_data(cols.data(), cols.data() + cols.shape(0));
    std::vector<std::int64_t> key_index_data(
        key_indices.data(),
        key_indices.data() + key_indices.shape(0)
    );
    return tb::DensityComponents(
        ndim,
        ndof,
        std::move(key_data),
        key_count,
        std::move(row_data),
        std::move(col_data),
        std::move(key_index_data)
    );
}

NB_MODULE(_native, m) {
    m.doc() = "AdaptiveSimplex native core";

    nb::class_<tb::ChargeOptions>(m, "ChargeOptions")
        .def(nb::init<>())
        .def_rw("mu_guess", &tb::ChargeOptions::mu_guess)
        .def_rw("charge_tol", &tb::ChargeOptions::charge_tol)
        .def_rw("filling_tol", &tb::ChargeOptions::filling_tol)
        .def_rw("mu_xtol", &tb::ChargeOptions::mu_xtol)
        .def_rw("max_mu_iterations", &tb::ChargeOptions::max_mu_iterations)
        .def_rw("max_refinements", &tb::ChargeOptions::max_refinements)
        .def_rw("preview_depth", &tb::ChargeOptions::preview_depth);

    nb::class_<tb::DensityOptions>(m, "DensityOptions")
        .def(nb::init<>())
        .def_rw("density_atol", &tb::DensityOptions::density_atol)
        .def_rw("max_refinements", &tb::DensityOptions::max_refinements)
        .def_rw("preview_depth", &tb::DensityOptions::preview_depth);

    nb::class_<tb::ChargeResult>(m, "ChargeResult")
        .def_prop_ro("mu", [](const tb::ChargeResult &self) { return self.mu; })
        .def_prop_ro("charge", [](const tb::ChargeResult &self) { return self.charge; })
        .def_prop_ro("charge_error", [](const tb::ChargeResult &self) { return self.charge_error; })
        .def_prop_ro("dcharge_dmu", [](const tb::ChargeResult &self) { return self.dcharge_dmu; })
        .def_prop_ro("root_iterations", [](const tb::ChargeResult &self) { return self.root_iterations; })
        .def_prop_ro(
            "charge_integration_calls",
            [](const tb::ChargeResult &self) { return self.charge_integration_calls; }
        )
        .def_prop_ro("evaluator_evals", [](const tb::ChargeResult &self) { return self.evaluator_evals; })
        .def_prop_ro("refinements", [](const tb::ChargeResult &self) { return self.refinements; })
        .def_prop_ro("n_active_simplices", [](const tb::ChargeResult &self) { return self.n_active_simplices; })
        .def_prop_ro(
            "n_active_vertices",
            [](const tb::ChargeResult &self) { return self.n_active_vertices; }
        )
        .def_prop_ro("converged", [](const tb::ChargeResult &self) { return self.converged; });

    nb::class_<tb::DensityResult>(m, "DensityResult")
        .def(
            "estimate_array",
            [](const tb::DensityResult &self) {
                return make_array(
                    std::vector<std::complex<double>>(self.estimate),
                    {self.estimate.size()}
                );
            }
        )
        .def(
            "error_vector_array",
            [](const tb::DensityResult &self) {
                return make_array(std::vector<double>(self.error_vector), {self.error_vector.size()});
            }
        )
        .def_prop_ro("error_scalar", [](const tb::DensityResult &self) { return self.error_scalar; })
        .def_prop_ro("evaluator_evals", [](const tb::DensityResult &self) { return self.evaluator_evals; })
        .def_prop_ro("refinements", [](const tb::DensityResult &self) { return self.refinements; })
        .def_prop_ro("n_active_simplices", [](const tb::DensityResult &self) { return self.n_active_simplices; })
        .def_prop_ro(
            "n_active_vertices",
            [](const tb::DensityResult &self) { return self.n_active_vertices; }
        )
        .def_prop_ro("converged", [](const tb::DensityResult &self) { return self.converged; });

    nb::class_<core::Geometry>(m, "Geometry")
        .def(
            "__init__",
            [](core::Geometry *self, size_t ndim, std::int64_t root_level) {
                new (self) core::Geometry(core::root_geometry(ndim, root_level_from_python(root_level)));
            },
            "ndim"_a,
            "root_level"_a = 1
        )
        .def_prop_ro("ndim", &core::Geometry::ndim)
        .def_prop_ro("n_vertices", [](const core::Geometry &self) { return self.vertices().size(); })
        .def_prop_ro("n_simplices", [](const core::Geometry &self) { return self.simplices().size(); })
        .def_prop_ro("n_active", [](const core::Geometry &self) { return self.simplices().n_active(); })
        .def_prop_ro("n_active_vertices", &core::Geometry::n_active_vertices)
        .def(
            "active_simplices",
            [](const core::Geometry &self) {
                const auto ids = self.simplices().active_simplices();
                return make_array(
                    std::vector<std::int64_t>(ids.begin(), ids.end()),
                    {ids.size()}
                );
            }
        )
        .def(
            "simplex_vertex_ids",
            [](const core::Geometry &self, std::int64_t simplex_id) {
                const auto &ids = self.simplices().simplex(simplex_id_from_python(simplex_id)).vertex_ids;
                return make_array(
                    std::vector<std::int64_t>(ids.begin(), ids.end()),
                    {ids.size()}
                );
            },
            "simplex_id"_a
        )
        .def(
            "simplex_points",
            [](const core::Geometry &self, std::int64_t simplex_id) {
                const auto &vertex_ids = self.simplices().simplex(simplex_id_from_python(simplex_id)).vertex_ids;
                std::vector<double> points(vertex_ids.size() * self.ndim());
                for (auto vertex = size_t{0}; vertex < vertex_ids.size(); ++vertex) {
                    const auto point = self.vertices().dyadic_vertex(vertex_ids[vertex]).to_point();
                    std::copy(point.begin(), point.end(), points.begin() + vertex * self.ndim());
                }
                return make_array(std::move(points), {self.ndim() + 1, self.ndim()});
            },
            "simplex_id"_a
        )
        .def(
            "simplex_volume",
            [](core::Geometry &self, std::int64_t simplex_id) {
                return self.simplices().simplex(simplex_id_from_python(simplex_id)).volume;
            },
            "simplex_id"_a
        )
        .def(
            "refine",
            [](core::Geometry &self, Int1D simplex_ids, std::int64_t depth) {
                const auto selected = simplex_ids_from_python(simplex_ids);
                const auto replacement_simplices =
                    self.refine_active(selected, refinement_depth_from_python(depth));
                return nb::make_tuple(
                    selected.size(),
                    make_array(
                        std::vector<std::int64_t>(
                            replacement_simplices.begin(),
                            replacement_simplices.end()
                        ),
                        {replacement_simplices.size()}
                    )
                );
            },
            "simplex_ids"_a,
            "depth"_a = 1
        );

    nb::class_<tb::TightBindingProvider>(m, "TightBindingProvider")
        .def(
            "__init__",
            [](tb::TightBindingProvider *self, Int2D keys, Complex3D matrices) {
                new (self) tb::TightBindingProvider(provider_from_arrays(keys, matrices));
            },
            "keys"_a,
            "matrices"_a
        )
        .def_prop_ro("ndim", &tb::TightBindingProvider::ndim)
        .def_prop_ro("ndof", &tb::TightBindingProvider::ndof)
        .def_prop_ro("nterms", &tb::TightBindingProvider::nterms)
        .def("spectral_bound", &tb::TightBindingProvider::spectral_bound);

    nb::class_<tb::DensityComponents>(m, "DensityComponents")
        .def(
            "__init__",
            [](tb::DensityComponents *self, size_t ndof, Float2D keys, Int1D rows, Int1D cols, Int1D key_indices) {
                new (self) tb::DensityComponents(
                    density_components_from_arrays(ndof, keys, rows, cols, key_indices)
                );
            },
            "ndof"_a,
            "keys"_a,
            "rows"_a,
            "cols"_a,
            "key_indices"_a
        )
        .def_prop_ro("ndim", &tb::DensityComponents::ndim)
        .def_prop_ro("ndof", &tb::DensityComponents::ndof)
        .def_prop_ro("key_count", &tb::DensityComponents::key_count)
        .def_prop_ro("component_count", &tb::DensityComponents::component_count)
        .def_prop_ro("pair_count", &tb::DensityComponents::pair_count);

    nb::class_<tb::TightBindingAdaptiveSimplex>(m, "TightBindingAdaptiveSimplex")
        .def(
            "__init__",
            [](tb::TightBindingAdaptiveSimplex *self, Int2D keys, Complex3D matrices, std::int64_t root_level, double tol) {
                new (self) tb::TightBindingAdaptiveSimplex(
                    provider_from_arrays(keys, matrices),
                    root_level_from_python(root_level),
                    tol
                );
            },
            "keys"_a,
            "matrices"_a,
            "root_level"_a = 1,
            "tol"_a = 1e-14
        )
        .def_prop_ro("n_active_simplices", &tb::TightBindingAdaptiveSimplex::n_active_simplices)
        .def_prop_ro("n_active_vertices", &tb::TightBindingAdaptiveSimplex::n_active_vertices)
        .def_prop_ro("cache_size", &tb::TightBindingAdaptiveSimplex::cache_size)
        .def("solve_charge", &tb::TightBindingAdaptiveSimplex::solve_charge, "filling"_a, "options"_a)
        .def(
            "integrate_density",
            &tb::TightBindingAdaptiveSimplex::integrate_density,
            "mu"_a,
            "components"_a,
            "options"_a
        );
}

}  // namespace adaptivesimplex::bindings_python
