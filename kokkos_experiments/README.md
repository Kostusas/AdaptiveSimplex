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

## cuSolver benchmark

Build the CUDA/cuSolver benchmark from the repository root:

```bash
cmake -S kokkos_experiments/cuda -B build/cusolver \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89

cmake --build build/cusolver
```

Run a benchmark case:

```bash
./build/cusolver/cusolver_eigh_benchmark 1000 10 1
```

For a GPU-only run that skips LAPACK/Eigen CPU validation:

```bash
./build/cusolver/cusolver_eigh_benchmark 1000 10 1 --gpu-only
```

If CMake has trouble with the CUDA host compiler, use GCC 15 explicitly:

```bash
cmake -S kokkos_experiments/cuda -B build/cusolver \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-15
```
