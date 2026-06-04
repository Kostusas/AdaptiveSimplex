#include "cpp/core/vertex_cache.h"
#include "cpp/core/geometry.h"
#include "cpp/core/root_mesh.h"

#include <iostream>
#include <memory>
#include <optional>
#include <vector>

int main () {
    struct ToyProvider {
    double evaluate(const std::vector<double> &point) {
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
    using VertexCache = adaptivesimplex::core::VertexCache<double>;

    VertexCache cache;
    const int ndim = 2;
    const std::uint32_t root_level = 1;
    Geometry geometry = adaptivesimplex::core::root_geometry(ndim, root_level);

    auto evaluate_vertex = [&](adaptivesimplex::core::VertexId vertex_id) {
        const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
        cache.insert(vertex_id, provider.evaluate(point));
        return cache.get(vertex_id);
    };

    const double &value0 = evaluate_vertex(0);
    const double &value0_again = cache.get(0);
    const double &value1 = evaluate_vertex(1);
    std::cout << "value0 = " << value0 << "\n";
    std::cout << "value1 = " << value1 << "\n";
    std::cout << "value0_again = " << value0_again << "\n";
    std::cout << "cache size = " << cache.size() << "\n";
    std::cout << "Optional double "<< sizeof(std::optional<double>) << "\n";
    std::cout << "Unique_ptr double "<< sizeof(std::unique_ptr<double>) << "\n";
    std::cout << "Optional size uint " << sizeof(std::optional<std::uint64_t>) << "\n";
    std::cout << "size uint " << sizeof(std::uint64_t) << "\n";
    std::cout << "size int " << sizeof(std::int64_t) << "\n";
    std::cout << "size size_t " << sizeof(size_t) << "\n";

    return 0;
};
