# Contributing

AdaptiveSimplex is a header-only C++20 CMake project.

## Local Checks

```bash
cmake -S . -B build/local \
  -DADAPTIVESIMPLEX_BUILD_TESTING=ON \
  -DADAPTIVESIMPLEX_BUILD_EXAMPLES=ON \
  -DADAPTIVESIMPLEX_BUILD_BENCHMARKS=ON
cmake --build build/local
ctest --test-dir build/local --output-on-failure
```

The package-consumer check used by CI is:

```bash
bash ci/run-cmake-package-check.sh
```

Pixi users can run:

```bash
pixi install
pixi run test
```

## Style

Code is formatted with the repository `.clang-format`. Keep public headers
small, dependency-light, and compatible with C++20. New features should include
focused smoke coverage and, when they affect packaging, an installed-consumer
check.
