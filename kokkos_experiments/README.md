# Kokkos Hermitian Eigensolver Experiment

This directory is intentionally separate from the current AdaptiveSimplex C++
backend. Use it to prototype one thing: batched Hermitian eigendecomposition.

The desired standalone contract is:

```cpp
// Input:
//   matrices[batch, row, col], complex128, Hermitian
//
// Output:
//   eigenvalues[batch, band], float64, ascending
//   eigenvectors[batch, row, band], complex128
```

The generator creates deterministic test batches:

```bash
python3 kokkos_experiments/make_hermitian_eigensolver_fixtures.py \
  --output-dir /private/tmp/adaptivesimplex-kokkos-eigh-fixtures \
  --num-batches 3 \
  --batch-size 64 \
  --matrix-size 8
```

If the system Python does not have NumPy, use the Codex bundled Python:

```bash
/Users/kostas/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
  kokkos_experiments/make_hermitian_eigensolver_fixtures.py \
  --output-dir /private/tmp/adaptivesimplex-kokkos-eigh-fixtures
```

Fixture files are raw row-major arrays plus a `manifest.json`:

- `batch_XXX_matrices_c128.bin`: shape `(batch_size, matrix_size, matrix_size)`
- `batch_XXX_eigenvalues_f64.bin`: shape `(batch_size, matrix_size)`
- `batch_XXX_eigenvectors_c128.bin`: shape `(batch_size, matrix_size, matrix_size)`

Complex values are NumPy `complex128`, stored as interleaved float64 real/imag.
Eigenvector column `j` corresponds to eigenvalue `j`.

Validation should not rely only on direct eigenvector equality. Different
correct eigensolvers may choose different complex phases, and degenerate
eigenspaces may have different bases. Prefer these checks:

- eigenvalues match within tolerance
- `H * v_j ~= lambda_j * v_j`
- `V^H * V ~= I`
- for degenerate or clustered cases, compare projectors instead of individual
  eigenvectors

