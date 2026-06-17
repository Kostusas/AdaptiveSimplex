#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${ADAPTIVESIMPLEX_BUILD_DIR:-"${root_dir}/build/ci"}"
install_dir="${ADAPTIVESIMPLEX_INSTALL_DIR:-"${root_dir}/build/ci-install"}"
consumer_build_dir="${ADAPTIVESIMPLEX_CONSUMER_BUILD_DIR:-"${root_dir}/build/ci-consumer"}"

cmake -S "${root_dir}" -B "${build_dir}" \
  -DADAPTIVESIMPLEX_BUILD_TESTING=ON \
  -DADAPTIVESIMPLEX_BUILD_EXAMPLES=ON \
  -DADAPTIVESIMPLEX_BUILD_BENCHMARKS=ON

cmake --build "${build_dir}" --parallel
ctest --test-dir "${build_dir}" --output-on-failure

"${build_dir}/adaptivesimplex_level_set_scaling_benchmark" --repetitions 1 --dimension 2
"${build_dir}/adaptivesimplex_level_set_overhead_benchmark" --repetitions 1 --dimension 2
"${build_dir}/adaptivesimplex_two_peak_benchmark" --repetitions 1
"${build_dir}/adaptivesimplex_grid_overhead_benchmark" --repetitions 1 --rounds 4

cmake --install "${build_dir}" --prefix "${install_dir}"

cmake -S "${root_dir}/tests/package_consumer" -B "${consumer_build_dir}" \
  -DCMAKE_PREFIX_PATH="${install_dir}"
cmake --build "${consumer_build_dir}" --parallel
"${consumer_build_dir}/adaptivesimplex_package_consumer"
