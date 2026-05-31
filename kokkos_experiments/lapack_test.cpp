#include "cpu_eigh_benchmark.hpp"
#include "hermitian_matrix.hpp"

#include <iostream>

int main() {
    constexpr int N = 2;
    constexpr int B = 3;
    auto matrices = random_hermitian_batch(B, N, 1234);

    auto timing = benchmark_cpu_eigh_batch(matrices, B, N);

    std::cout << "LAPACK ms per matrix: " << timing.lapack_ms_per_matrix << "\n";
    std::cout << "Eigen ms per matrix: " << timing.eigen_ms_per_matrix << "\n";
    std::cout << "max LAPACK/Eigen eigenvalue error: "
              << timing.max_eigenvalue_error << "\n";
}
