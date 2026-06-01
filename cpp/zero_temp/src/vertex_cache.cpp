#include "vertex_cache.h"

#include "geometry.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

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

namespace meanfi::zero_temp {

namespace {

double wrap_reduced_coordinate(double value, double tol) {
    double wrapped = std::fmod(value, 1.0);
    if (wrapped < 0.0) {
        wrapped += 1.0;
    }
    if (std::abs(wrapped) <= tol || std::abs(wrapped - 1.0) <= tol) {
        return 0.0;
    }
    return wrapped;
}

std::string point_key_from_wrapped_reduced_point(const double *point, size_t ndim) {
    std::vector<double> wrapped(ndim);
    for (size_t axis = 0; axis < ndim; ++axis) {
        wrapped[axis] = point[axis];
    }
    return std::string(
        reinterpret_cast<const char *>(wrapped.data()),
        wrapped.size() * sizeof(double)
    );
}

void diagonalize_hermitian_in_place(
    std::vector<std::complex<double>> &matrix,
    std::vector<double> &eigenvalues,
    size_t ndof
) {
    if (ndof > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("VertexCache: LAPACK matrix dimension exceeds LP64 range");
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
            "VertexCache: zheevd workspace query failed with info=" + std::to_string(info)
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
        throw std::runtime_error("VertexCache: zheevd failed with info=" + std::to_string(info));
    }
}

}  // namespace

VertexCache::VertexCache(std::shared_ptr<TightBindingModel> model, double tol)
    : model_(std::move(model)), tol_(tol) {
    if (!model_) {
        throw std::runtime_error("VertexCache: model must not be null");
    }
}

void VertexCache::clear() {
    cache_.clear();
    geometry_vertex_entries_.clear();
    geometry_vertex_ready_.clear();
}

void VertexCache::invalidate() {
    ++generation_;
    clear();
}

void VertexCache::ensure_vertex_capacity(std::int64_t vertex_id) {
    const size_t needed = static_cast<size_t>(vertex_id) + 1;
    if (geometry_vertex_entries_.size() >= needed) {
        return;
    }
    geometry_vertex_entries_.resize(needed, nullptr);
    geometry_vertex_ready_.resize(needed, 0);
}

VertexCache::Entry VertexCache::diagonalize_wrapped_reduced_point(const double *reduced_point) {
    std::vector<double> k_point(model_->ndim());
    for (size_t axis = 0; axis < model_->ndim(); ++axis) {
        const double wrapped = wrap_reduced_coordinate(reduced_point[axis], tol_);
        k_point[axis] = 2.0 * kPi * wrapped - kPi;
    }

    const size_t ndof = model_->ndof();
    auto h = model_->evaluate_point_raw(k_point.data());
    Entry entry;
    diagonalize_hermitian_in_place(h, entry.eigenvalues, ndof);

    ++n_kernel_evals_;
    entry.eigenvectors = std::move(h);
    return entry;
}

const VertexCache::Entry &VertexCache::entry_for_vertex(const Geometry &geometry, std::int64_t vertex_id) {
    ensure_vertex_capacity(vertex_id);
    if (geometry_vertex_ready_[static_cast<size_t>(vertex_id)]) {
        return *geometry_vertex_entries_[static_cast<size_t>(vertex_id)];
    }

    const double *reduced_point =
        geometry.vertices_.data() + static_cast<size_t>(vertex_id) * geometry.ndim_;
    std::vector<double> wrapped(geometry.ndim_);
    for (size_t axis = 0; axis < geometry.ndim_; ++axis) {
        wrapped[axis] = wrap_reduced_coordinate(reduced_point[axis], tol_);
    }
    const std::string key = point_key_from_wrapped_reduced_point(wrapped.data(), geometry.ndim_);
    auto it = cache_.find(key);
    if (it == cache_.end()) {
        auto [inserted, _ok] = cache_.emplace(key, diagonalize_wrapped_reduced_point(wrapped.data()));
        it = inserted;
    }

    geometry_vertex_entries_[static_cast<size_t>(vertex_id)] = &it->second;
    geometry_vertex_ready_[static_cast<size_t>(vertex_id)] = 1;
    return it->second;
}

}  // namespace meanfi::zero_temp
