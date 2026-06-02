# AdaptiveSimplex

AdaptiveSimplex is a small C++20 backend for adaptive simplex refinement.  The
core code owns only mesh geometry, simplex rules, and vertex-data caching.  A
separate tight-binding specialization provides cached eigensystems, charge
integration, and selected density-component integration.

## Shape

- `cpp/core`: generic C++ core in `adaptivesimplex::core`, including
  `Geometry`, `VertexCache<Provider>`, refinement queues, and simplex rules,
- `cpp/tight_binding`: LAPACK-backed tight-binding/density specialization in
  `adaptivesimplex::tight_binding`, including `TightBindingProvider`,
  `DensityComponents`, and `TightBindingAdaptiveSimplex`,
- `cpp/bindings`: minimal nanobind adapter for Python smoke tests and
  interactive use.

Python callers pass normalized arrays directly:

- tight-binding keys: `int64[n_terms, ndim]`,
- tight-binding matrices: `complex128[n_terms, ndof, ndof]`,
- density keys: `float64[n_density_keys, ndim]`,
- density component rows, columns, and key indices: `int64[n_components]`.

## Local Development

```bash
pixi install
pixi run test-all
```

Pixi installs the Python build/test dependencies (`nanobind`,
`scikit-build-core`, `numpy`, and `pytest`) and runs the editable extension build,
Python binding tests, core C++ smoke test, and tight-binding C++ smoke test.
The native code still requires a C++20 compiler and a LAPACK/BLAS installation
discoverable by CMake.
