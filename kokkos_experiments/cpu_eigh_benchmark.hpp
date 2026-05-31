#pragma once

#include <complex>
#include <vector>

struct CpuEighBenchmark {
    double lapack_ms_per_matrix = 0.0;
    double eigen_ms_per_matrix = 0.0;
    double max_eigenvalue_error = 0.0;
};

CpuEighBenchmark benchmark_cpu_eigh_batch(
    const std::vector<std::complex<double>> &matrices_col_major,
    int batch_size,
    int N
);

