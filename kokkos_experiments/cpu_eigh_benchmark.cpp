#include "cpu_eigh_benchmark.hpp"

#include "lapack_eigh.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <stdexcept>

CpuEighBenchmark benchmark_cpu_eigh_batch(
    const std::vector<std::complex<double>> &matrices_col_major,
    int batch_size,
    int N
) {
    if (static_cast<int>(matrices_col_major.size()) != batch_size * N * N) {
        throw std::runtime_error("benchmark_cpu_eigh_batch: matrix batch has wrong size");
    }

    CpuEighBenchmark result;
    std::vector<std::complex<double>> matrix(N * N);

    auto lapack_t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<double>> lapack_eigenvalues(batch_size);
    for (int b = 0; b < batch_size; ++b) {
        std::copy_n(matrices_col_major.data() + b * N * N, N * N, matrix.data());
        lapack_eigenvalues[b] = lapack_eigh_one(matrix, N).eigenvalues;
    }
    auto lapack_t1 = std::chrono::steady_clock::now();

    auto eigen_t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < batch_size; ++b) {
        Eigen::MatrixXcd eigen_matrix(N, N);
        const auto *base = matrices_col_major.data() + b * N * N;
        for (int col = 0; col < N; ++col) {
            for (int row = 0; row < N; ++row) {
                eigen_matrix(row, col) = base[col * N + row];
            }
        }

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> solver(eigen_matrix);
        if (solver.info() != Eigen::Success) {
            throw std::runtime_error("Eigen SelfAdjointEigenSolver failed");
        }

        for (int i = 0; i < N; ++i) {
            result.max_eigenvalue_error = std::max(
                result.max_eigenvalue_error,
                std::abs(lapack_eigenvalues[b][i] - solver.eigenvalues()[i])
            );
        }
    }
    auto eigen_t1 = std::chrono::steady_clock::now();

    const double lapack_ms =
        std::chrono::duration<double, std::milli>(lapack_t1 - lapack_t0).count();
    const double eigen_ms =
        std::chrono::duration<double, std::milli>(eigen_t1 - eigen_t0).count();

    result.lapack_ms_per_matrix = lapack_ms / batch_size;
    result.eigen_ms_per_matrix = eigen_ms / batch_size;
    return result;
}

