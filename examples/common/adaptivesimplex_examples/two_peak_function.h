#pragma once

#include "adaptivesimplex/adaptive/types.h"
#include "adaptivesimplex/core/geometry.h"
#include "adaptivesimplex/core/root_mesh.h"
#include "adaptivesimplex/core/vertex_cache.h"

#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace adaptivesimplex::examples {

struct GaussianPeak2D {
    double amplitude = 1.0;
    double sharpness = 1.0;
    double center_x = 0.5;
    double center_y = 0.5;
};

class TwoPeakFunction2D {
  public:
    double operator()(double x, double y) const {
        return baseline_ + gaussian(peaks_[0], x, y) + gaussian(peaks_[1], x, y) +
               oscillation_amplitude_ * std::sin(oscillation_kx_ * x + oscillation_phase_x_) *
                   std::cos(oscillation_ky_ * y + oscillation_phase_y_);
    }

    double exact_integral() const {
        auto integral = baseline_;
        for (const auto& peak : peaks_) {
            integral += peak.amplitude * gaussian_integral_1d(peak.sharpness, peak.center_x) *
                        gaussian_integral_1d(peak.sharpness, peak.center_y);
        }
        integral += oscillation_amplitude_ *
                    sine_integral_1d(oscillation_kx_, oscillation_phase_x_) *
                    cosine_integral_1d(oscillation_ky_, oscillation_phase_y_);
        return integral;
    }

  private:
    static double gaussian(const GaussianPeak2D& peak, double x, double y) {
        const double dx = x - peak.center_x;
        const double dy = y - peak.center_y;
        return peak.amplitude * std::exp(-peak.sharpness * (dx * dx + dy * dy));
    }

    static double gaussian_integral_1d(double sharpness, double center) {
        const double root = std::sqrt(sharpness);
        const double scale = std::sqrt(std::acos(-1.0)) / (2.0 * root);
        return scale * (std::erf(root * (1.0 - center)) - std::erf(root * (0.0 - center)));
    }

    static double sine_integral_1d(double wave_number, double phase) {
        return (std::cos(phase) - std::cos(wave_number + phase)) / wave_number;
    }

    static double cosine_integral_1d(double wave_number, double phase) {
        return (std::sin(wave_number + phase) - std::sin(phase)) / wave_number;
    }

    static constexpr double baseline_ = 0.08;
    static constexpr double oscillation_amplitude_ = 0.04;
    static constexpr double oscillation_kx_ = 14.0;
    static constexpr double oscillation_ky_ = 11.0;
    static constexpr double oscillation_phase_x_ = 0.3;
    static constexpr double oscillation_phase_y_ = -0.4;
    inline static constexpr GaussianPeak2D peaks_[2] = {
        GaussianPeak2D{
            .amplitude = 2.6,
            .sharpness = 90.0,
            .center_x = 0.28,
            .center_y = 0.72,
        },
        GaussianPeak2D{
            .amplitude = 1.9,
            .sharpness = 160.0,
            .center_x = 0.76,
            .center_y = 0.34,
        },
    };
};

struct TwoPeakIntegrand {
    using vertex_value_type = double;
    using value_type = double;

    core::VertexCache<double>& vertex_cache;
    TwoPeakFunction2D function;

    core::VertexCache<double>& cache() {
        return vertex_cache;
    }
    double zero_value() const {
        return 0.0;
    }
    double error_norm(double correction) const {
        return std::abs(correction);
    }

    double evaluate_vertex(core::Geometry& geometry, core::VertexId vertex_id) const {
        const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
        return function(point[0], point[1]);
    }

    double simplex_value(const core::Geometry& geometry, core::SimplexId simplex_id) const {
        const auto& simplex = geometry.simplices().simplex(simplex_id);
        double sum = 0.0;
        for (const auto vertex_id : simplex.vertex_ids) {
            sum += vertex_cache.get(vertex_id);
        }
        return simplex.volume * sum / static_cast<double>(simplex.vertex_ids.size());
    }

    std::vector<adaptive::Estimate<double>>
    estimate_simplices(core::Geometry& geometry, std::span<const core::SimplexId> simplex_ids,
                       std::uint32_t preview_depth) const {
        std::vector<adaptive::Estimate<double>> estimates;
        estimates.reserve(simplex_ids.size());
        for (const auto simplex_id : simplex_ids) {
            const double coarse = simplex_value(geometry, simplex_id);
            double preview = 0.0;
            for (const auto preview_id : geometry.preview_active(simplex_id, preview_depth)) {
                preview += simplex_value(geometry, preview_id);
            }
            const double correction = preview - coarse;
            estimates.push_back(adaptive::Estimate<double>{
                .value = preview,
                .correction = correction,
                .indicator = std::abs(correction),
            });
        }
        return estimates;
    }
};

inline core::Geometry two_peak_geometry() {
    return core::root_geometry(2, 2);
}

inline adaptive::Options two_peak_options() {
    return adaptive::Options{
        .target_error = 1e-3,
        .max_refinements = 4096,
        .preview_depth = 2,
        .min_refinement_batch_size = 1,
        .max_refinement_batch_size = 8,
    };
}

} // namespace adaptivesimplex::examples
