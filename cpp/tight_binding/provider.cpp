#include "tight_binding/provider.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#ifndef ADAPTIVESIMPLEX_LAPACK_ZHEEVD
#define ADAPTIVESIMPLEX_LAPACK_ZHEEVD zheevd_
#endif

extern "C" {
void ADAPTIVESIMPLEX_LAPACK_ZHEEVD(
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
}

namespace adaptivesimplex::tight_binding {

namespace {

double wrap_reduced_coordinate(double value) {
    double wrapped = std::fmod(value, 1.0);
    if (wrapped < 0.0) {
        wrapped += 1.0;
    }
    return wrapped;
}

void diagonalize_hermitian_in_place(
    std::vector<std::complex<double>> &matrix,
    std::vector<double> &eigenvalues,
    size_t ndof
) {
    if (ndof > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("TightBindingProvider: LAPACK matrix dimension exceeds LP64 range");
    }

    const char jobz = 'V';
    const char uplo = 'L';
    const int n = static_cast<int>(ndof);
    const int lda = std::max(1, n);
    int info = 0;
    eigenvalues.resize(ndof);

    if (n == 0) {
        return;
    }

    int lwork = -1;
    int lrwork = -1;
    int liwork = -1;
    std::complex<double> work_query = 0.0;
    double rwork_query = 0.0;
    int iwork_query = 0;
    ADAPTIVESIMPLEX_LAPACK_ZHEEVD(
        &jobz,
        &uplo,
        &n,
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
        throw std::runtime_error(
            "TightBindingProvider: zheevd workspace query failed with info=" +
            std::to_string(info)
        );
    }

    lwork = std::max(1, static_cast<int>(std::real(work_query)));
    lrwork = std::max(1, static_cast<int>(rwork_query));
    liwork = std::max(1, iwork_query);
    std::vector<std::complex<double>> work(static_cast<size_t>(lwork));
    std::vector<double> rwork(static_cast<size_t>(lrwork));
    std::vector<int> iwork(static_cast<size_t>(liwork));
    ADAPTIVESIMPLEX_LAPACK_ZHEEVD(
        &jobz,
        &uplo,
        &n,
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
        throw std::runtime_error("TightBindingProvider: zheevd failed with info=" + std::to_string(info));
    }
}

}  // namespace

TightBindingProvider::TightBindingProvider(
    size_t ndim,
    size_t ndof,
    std::vector<std::int64_t> keys,
    std::vector<std::complex<double>> matrices
)
    : ndim_(ndim), ndof_(ndof), keys_(std::move(keys)) {
    if (ndof_ == 0) {
        throw std::runtime_error("TightBindingProvider: ndof must be positive");
    }
    if (ndim_ == 0) {
        throw std::runtime_error("TightBindingProvider: ndim must be positive");
    }
    if (keys_.empty() || keys_.size() % ndim_ != 0) {
        throw std::runtime_error("TightBindingProvider: key array shape is invalid");
    }
    nterms_ = keys_.size() / ndim_;
    if (matrices.size() != nterms_ * ndof_ * ndof_) {
        throw std::runtime_error("TightBindingProvider: matrix array shape is invalid");
    }

    matrices_.resize(matrices.size());
    for (size_t term = 0; term < nterms_; ++term) {
        for (size_t row = 0; row < ndof_; ++row) {
            for (size_t col = 0; col < ndof_; ++col) {
                matrices_[(term * ndof_ + col) * ndof_ + row] =
                    matrices[(term * ndof_ + row) * ndof_ + col];
            }
        }
    }
}

std::vector<double> TightBindingProvider::wrapped_k_point(
    std::span<const double> reduced_point
) const {
    if (reduced_point.size() != ndim_) {
        throw std::runtime_error("TightBindingProvider: point dimension mismatch");
    }
    std::vector<double> k_point(ndim_);
    for (size_t axis = 0; axis < ndim_; ++axis) {
        const double wrapped = wrap_reduced_coordinate(reduced_point[axis]);
        k_point[axis] = 2.0 * core::kPi * wrapped - core::kPi;
    }
    return k_point;
}

Eigensystem TightBindingProvider::evaluate(std::span<const double> reduced_point) const {
    auto h = evaluate_k_point(wrapped_k_point(reduced_point));
    Eigensystem entry;
    diagonalize_hermitian_in_place(h, entry.eigenvalues, ndof_);
    entry.eigenvectors = std::move(h);
    return entry;
}

std::vector<std::complex<double>> TightBindingProvider::evaluate_k_point(
    std::span<const double> k_point
) const {
    if (k_point.size() != ndim_) {
        throw std::runtime_error("TightBindingProvider: point dimension mismatch");
    }
    std::vector<std::complex<double>> h(ndof_ * ndof_, std::complex<double>(0.0, 0.0));
    for (size_t term = 0; term < nterms_; ++term) {
        double phase_arg = 0.0;
        for (size_t axis = 0; axis < ndim_; ++axis) {
            phase_arg += k_point[axis] * static_cast<double>(keys_[term * ndim_ + axis]);
        }
        const std::complex<double> phase = std::exp(std::complex<double>(0.0, -phase_arg));
        for (size_t row = 0; row < ndof_; ++row) {
            for (size_t col = 0; col < ndof_; ++col) {
                h[col * ndof_ + row] += phase * matrices_[(term * ndof_ + col) * ndof_ + row];
            }
        }
    }
    return h;
}

double TightBindingProvider::spectral_bound() const {
    double bound = 0.0;
    for (size_t term = 0; term < nterms_; ++term) {
        double squared_norm = 0.0;
        const size_t term_offset = term * ndof_ * ndof_;
        for (size_t index = 0; index < ndof_ * ndof_; ++index) {
            squared_norm += std::norm(matrices_[term_offset + index]);
        }
        bound += std::sqrt(squared_norm);
    }
    return bound;
}

}  // namespace adaptivesimplex::tight_binding
