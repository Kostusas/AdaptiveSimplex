#include "lapack_eigh.hpp"

#include <algorithm>
#include <stdexcept>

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

LapackEighResult lapack_eigh_one(
    const std::vector<std::complex<double>> &matrix_col_major,
    int N
) {
    if (static_cast<int>(matrix_col_major.size()) != N * N) {
        throw std::runtime_error("lapack_eigh_one: matrix has wrong size");
    }

    LapackEighResult result;
    result.eigenvalues.resize(N);
    result.eigenvectors_col_major = matrix_col_major;

    char jobz = 'V';
    char uplo = 'U';
    int lda = N;
    int info = 0;

    int lwork = -1;
    int lrwork = -1;
    int liwork = -1;
    std::complex<double> work_query;
    double rwork_query;
    int iwork_query;

    zheevd_(
        &jobz,
        &uplo,
        &N,
        result.eigenvectors_col_major.data(),
        &lda,
        result.eigenvalues.data(),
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

    std::vector<std::complex<double>> work(lwork);
    std::vector<double> rwork(lrwork);
    std::vector<int> iwork(liwork);

    zheevd_(
        &jobz,
        &uplo,
        &N,
        result.eigenvectors_col_major.data(),
        &lda,
        result.eigenvalues.data(),
        work.data(),
        &lwork,
        rwork.data(),
        &lrwork,
        iwork.data(),
        &liwork,
        &info
    );
    if (info != 0) {
        throw std::runtime_error("zheevd failed with info=" + std::to_string(info));
    }

    return result;
}
