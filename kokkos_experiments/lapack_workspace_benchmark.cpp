#include "hermitian_matrix.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <complex>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

extern "C" void zheevd_(
    const char *jobz,
    const char *uplo,
    const int *n,
    std::complex<double> *a,
    const int *lda,
    double *w,
    std::complex<double> *work,
    const int *lwork,
    double *rwork,
    const int *lrwork,
    int *iwork,
    const int *liwork,
    int *info
);

struct LapackWorkspace {
    int N;
    int lwork;
    int lrwork;
    int liwork;
    std::vector<std::complex<double>> matrix;
    std::vector<std::complex<double>> work;
    std::vector<double> rwork;
    std::vector<int> iwork;
    std::vector<double> eigenvalues;

    explicit LapackWorkspace(int matrix_size)
        : N(matrix_size), lwork(-1), lrwork(-1), liwork(-1),
          matrix(N * N), eigenvalues(N) {
        char jobz = 'V';
        char uplo = 'U';
        int lda = N;
        int info = 0;
        std::complex<double> work_query;
        double rwork_query = 0.0;
        int iwork_query = 0;

        zheevd_(
            &jobz,
            &uplo,
            &N,
            matrix.data(),
            &lda,
            eigenvalues.data(),
            &work_query,
            &lwork,
            &rwork_query,
            &lrwork,
            &iwork_query,
            &liwork,
            &info
        );
        if (info != 0) {
            throw std::runtime_error("zheevd workspace query failed");
        }

        lwork = std::max(1, static_cast<int>(work_query.real()));
        lrwork = std::max(1, static_cast<int>(rwork_query));
        liwork = std::max(1, iwork_query);
        work.resize(lwork);
        rwork.resize(lrwork);
        iwork.resize(liwork);
    }

    const std::vector<double> &solve(const std::complex<double> *input_col_major) {
        std::copy_n(input_col_major, N * N, matrix.data());

        char jobz = 'V';
        char uplo = 'U';
        int lda = N;
        int info = 0;

        zheevd_(
            &jobz,
            &uplo,
            &N,
            matrix.data(),
            &lda,
            eigenvalues.data(),
            work.data(),
            &lwork,
            rwork.data(),
            &lrwork,
            iwork.data(),
            &liwork,
            &info
        );
        if (info != 0) {
            throw std::runtime_error("zheevd failed");
        }
        return eigenvalues;
    }
};

int main(int argc, char **argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 8;
    const int B = argc > 2 ? std::atoi(argv[2]) : 1000;
    const unsigned seed = argc > 3 ? static_cast<unsigned>(std::atoi(argv[3])) : 1234;

    auto matrices = random_hermitian_batch(B, N, seed);

    LapackWorkspace lapack(N);
    std::vector<std::vector<double>> lapack_evals(B);

    auto lapack_t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < B; ++b) {
        const auto &evals = lapack.solve(matrices.data() + b * N * N);
        lapack_evals[b] = evals;
    }
    auto lapack_t1 = std::chrono::steady_clock::now();

    double max_error = 0.0;
    auto eigen_t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < B; ++b) {
        using Matrix = Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
        Eigen::Map<const Matrix> matrix(matrices.data() + b * N * N, N, N);
        Eigen::SelfAdjointEigenSolver<Matrix> solver(matrix);
        if (solver.info() != Eigen::Success) {
            throw std::runtime_error("Eigen SelfAdjointEigenSolver failed");
        }
        for (int i = 0; i < N; ++i) {
            max_error = std::max(max_error, std::abs(lapack_evals[b][i] - solver.eigenvalues()[i]));
        }
    }
    auto eigen_t1 = std::chrono::steady_clock::now();

    const double lapack_ms =
        std::chrono::duration<double, std::milli>(lapack_t1 - lapack_t0).count();
    const double eigen_ms =
        std::chrono::duration<double, std::milli>(eigen_t1 - eigen_t0).count();

    std::cout << "N: " << N << "\n";
    std::cout << "batch_size: " << B << "\n";
    std::cout << "LAPACK reused-workspace ms per matrix: " << lapack_ms / B << "\n";
    std::cout << "Eigen ms per matrix: " << eigen_ms / B << "\n";
    std::cout << "max LAPACK/Eigen eigenvalue error: " << max_error << "\n";
}

