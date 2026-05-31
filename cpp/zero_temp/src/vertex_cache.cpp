#include "vertex_cache.h"

#include "geometry.h"

#include <cmath>
#include <stdexcept>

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

    const Eigen::MatrixXcd h = model_->evaluate_point_raw(k_point.data());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> solver(h);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("VertexCache: eigensolve failed");
    }

    ++n_kernel_evals_;
    const size_t ndof = model_->ndof();
    Entry entry;
    entry.eigenvalues.resize(ndof);
    entry.eigenvectors.resize(ndof * ndof);

    const auto evals = solver.eigenvalues();
    const auto evecs = solver.eigenvectors();
    for (size_t i = 0; i < ndof; ++i) {
        entry.eigenvalues[i] = evals(static_cast<Eigen::Index>(i));
    }
    for (size_t row = 0; row < ndof; ++row) {
        for (size_t col = 0; col < ndof; ++col) {
            entry.eigenvectors[row * ndof + col] = evecs(row, col);
        }
    }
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
