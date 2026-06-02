#pragma once

#include "core/types.h"
#include "tight_binding/types.h"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace adaptivesimplex::tight_binding {

class TightBindingProvider {
public:
    using value_type = Eigensystem;

    TightBindingProvider(
        size_t ndim,
        size_t ndof,
        std::vector<std::int64_t> keys,
        std::vector<std::complex<double>> matrices
    );

    size_t ndim() const noexcept { return ndim_; }
    size_t ndof() const noexcept { return ndof_; }
    size_t nterms() const noexcept { return nterms_; }

    std::span<const std::int64_t> keys() const noexcept { return keys_; }
    std::span<const std::complex<double>> matrices() const noexcept { return matrices_; }

    Eigensystem evaluate(std::span<const double> reduced_point) const;
    std::vector<std::complex<double>> evaluate_k_point(std::span<const double> k_point) const;
    double spectral_bound() const;

private:
    std::vector<double> wrapped_k_point(std::span<const double> reduced_point) const;

    size_t ndim_ = 0;
    size_t ndof_ = 0;
    size_t nterms_ = 0;
    std::vector<std::int64_t> keys_;
    std::vector<std::complex<double>> matrices_;
};

}  // namespace adaptivesimplex::tight_binding
