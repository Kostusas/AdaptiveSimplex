#include "cpp/core/vertex_cache.h"
#include "cpp/core/geometry.h"

#include <span>
#include <iostream>
#include <memory>

int main () {
    struct ToyProvider {
    using value_type = double;

    double evaluate(std::span<const double> point) {
        double result = 0.0;

        for (double x : point) {
            result += x * x;
            }

        return result;
        }

    double spectral_bound() const {
        return 100.0;
        }
    };
    ToyProvider provider;

    using Geometry = adaptivesimplex::core::Geometry;
    using VertexCache = adaptivesimplex::core::VertexCache<ToyProvider>;

    VertexCache cache(provider);
    const int ndim = 2;
    const int root_subcell = 2;
    Geometry geometry(ndim, root_subcell, 1e-14);

    const double &value0 = cache.entry_for_vertex(geometry, 0);
    const double &value0_again = cache.entry_for_vertex(geometry, 0);
    const double &value1 = cache.entry_for_vertex(geometry, 1);
    std::cout << "value0 = " << value0 << "\n";
    std::cout << "value1 = " << value1 << "\n";
    std::cout << "value0_again = " << value0_again << "\n";
    std::cout << "cache size = " << cache.size() << "\n";
    std::cout << "Optional double "<< sizeof(std::optional<double>) << "\n";
    std::cout << "Unique_ptr double "<< sizeof(std::unique_ptr<double>) << "\n";

    return 0;
};
