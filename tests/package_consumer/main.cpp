#include <adaptivesimplex/adaptivesimplex.h>

#include <cassert>

int main() {
    namespace core = adaptivesimplex::core;

    auto geometry = core::root_geometry(2, 0);
    assert(geometry.ndim() == 2);
    assert(geometry.simplices().n_active() == 2);
    return 0;
}
