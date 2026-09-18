cmake_minimum_required(VERSION 3.18...3.30)

project(
  adaptivesimplex
  VERSION 0.1.0
  LANGUAGES CXX
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(ADAPTIVESIMPLEX_TOP_LEVEL_DEFAULT ON)
else()
  set(ADAPTIVESIMPLEX_TOP_LEVEL_DEFAULT OFF)
endif()

if(DEFINED BUILD_TESTING)
  set(ADAPTIVESIMPLEX_BUILD_TESTING_DEFAULT "${BUILD_TESTING}")
else()
  set(ADAPTIVESIMPLEX_BUILD_TESTING_DEFAULT "${ADAPTIVESIMPLEX_TOP_LEVEL_DEFAULT}")
endif()

option(
  ADAPTIVESIMPLEX_BUILD_TESTING
  "Build AdaptiveSimplex tests"
  "${ADAPTIVESIMPLEX_BUILD_TESTING_DEFAULT}"
)
option(
  ADAPTIVESIMPLEX_BUILD_EXAMPLES
  "Build AdaptiveSimplex examples"
  "${ADAPTIVESIMPLEX_TOP_LEVEL_DEFAULT}"
)
option(ADAPTIVESIMPLEX_BUILD_BENCHMARKS "Build AdaptiveSimplex benchmarks" OFF)
option(ADAPTIVESIMPLEX_BUILD_DOC_TOOLS "Build AdaptiveSimplex documentation generation tools" OFF)
option(ADAPTIVESIMPLEX_ENABLE_OPENMP "Enable OpenMP if available" ON)

if(ADAPTIVESIMPLEX_ENABLE_OPENMP)
  find_package(OpenMP QUIET COMPONENTS CXX)
endif()
set(ADAPTIVESIMPLEX_OPENMP_DEPENDENCY "")
if(OpenMP_CXX_FOUND)
  set(ADAPTIVESIMPLEX_OPENMP_DEPENDENCY "find_dependency(OpenMP COMPONENTS CXX)")
endif()

add_library(adaptivesimplex_core INTERFACE)
add_library(adaptivesimplex::core ALIAS adaptivesimplex_core)
target_compile_features(adaptivesimplex_core INTERFACE cxx_std_20)
target_include_directories(
  adaptivesimplex_core INTERFACE
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
set_target_properties(
  adaptivesimplex_core PROPERTIES
  EXPORT_NAME core
)

add_library(adaptivesimplex_cut INTERFACE)
add_library(adaptivesimplex::cut ALIAS adaptivesimplex_cut)
target_compile_features(adaptivesimplex_cut INTERFACE cxx_std_20)
target_include_directories(
  adaptivesimplex_cut INTERFACE
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(adaptivesimplex_cut INTERFACE adaptivesimplex::core)
set_target_properties(
  adaptivesimplex_cut PROPERTIES
  EXPORT_NAME cut
)

add_library(adaptivesimplex_adaptive INTERFACE)
add_library(adaptivesimplex::adaptive ALIAS adaptivesimplex_adaptive)
target_compile_features(adaptivesimplex_adaptive INTERFACE cxx_std_20)
target_include_directories(
  adaptivesimplex_adaptive INTERFACE
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_link_libraries(adaptivesimplex_adaptive INTERFACE adaptivesimplex::core)
if(OpenMP_CXX_FOUND)
  target_link_libraries(adaptivesimplex_adaptive INTERFACE OpenMP::OpenMP_CXX)
endif()
set_target_properties(
  adaptivesimplex_adaptive PROPERTIES
  EXPORT_NAME adaptive
)

add_library(adaptivesimplex_examples_common INTERFACE)
target_include_directories(
  adaptivesimplex_examples_common INTERFACE
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/examples/common>"
)
target_link_libraries(
  adaptivesimplex_examples_common INTERFACE
  adaptivesimplex::adaptive
  adaptivesimplex::cut
)

if(ADAPTIVESIMPLEX_BUILD_TESTING)
  enable_testing()

  add_executable(adaptivesimplex_evaluated_partition_smoke tests/evaluated_partition_smoke.cpp)
  target_link_libraries(adaptivesimplex_evaluated_partition_smoke PRIVATE adaptivesimplex::core)
  add_test(NAME adaptivesimplex_evaluated_partition_smoke COMMAND adaptivesimplex_evaluated_partition_smoke)

  add_executable(adaptivesimplex_core_smoke tests/core_smoke.cpp)
  target_compile_features(adaptivesimplex_core_smoke PRIVATE cxx_std_20)
  target_link_libraries(adaptivesimplex_core_smoke PRIVATE adaptivesimplex::core)
  add_test(NAME adaptivesimplex_core_smoke COMMAND adaptivesimplex_core_smoke)

  add_executable(adaptivesimplex_adaptive_smoke tests/adaptive_smoke.cpp)
  target_compile_features(adaptivesimplex_adaptive_smoke PRIVATE cxx_std_20)
  target_link_libraries(adaptivesimplex_adaptive_smoke PRIVATE adaptivesimplex::adaptive)
  add_test(NAME adaptivesimplex_adaptive_smoke COMMAND adaptivesimplex_adaptive_smoke)

  add_executable(
    adaptivesimplex_cut_simplex_moments_smoke
    tests/cut_simplex_moments_smoke.cpp
  )
  target_compile_features(adaptivesimplex_cut_simplex_moments_smoke PRIVATE cxx_std_20)
  target_link_libraries(
    adaptivesimplex_cut_simplex_moments_smoke PRIVATE
    adaptivesimplex::cut
  )
  add_test(
    NAME adaptivesimplex_cut_simplex_moments_smoke
    COMMAND adaptivesimplex_cut_simplex_moments_smoke
  )

  add_executable(adaptivesimplex_two_peak_smoke tests/two_peak_smoke.cpp)
  target_compile_features(adaptivesimplex_two_peak_smoke PRIVATE cxx_std_20)
  target_link_libraries(
    adaptivesimplex_two_peak_smoke PRIVATE
    adaptivesimplex_examples_common
  )
  add_test(NAME adaptivesimplex_two_peak_smoke COMMAND adaptivesimplex_two_peak_smoke)

  add_executable(adaptivesimplex_level_set_smoke tests/level_set_smoke.cpp)
  target_compile_features(adaptivesimplex_level_set_smoke PRIVATE cxx_std_20)
  target_link_libraries(
    adaptivesimplex_level_set_smoke PRIVATE
    adaptivesimplex_examples_common
  )
  add_test(NAME adaptivesimplex_level_set_smoke COMMAND adaptivesimplex_level_set_smoke)
endif()

if(ADAPTIVESIMPLEX_BUILD_EXAMPLES)
  add_executable(adaptivesimplex_scalar_integral examples/scalar_integral.cpp)
  target_compile_features(adaptivesimplex_scalar_integral PRIVATE cxx_std_20)
  target_link_libraries(adaptivesimplex_scalar_integral PRIVATE adaptivesimplex::adaptive)

  add_executable(adaptivesimplex_vector_integral examples/vector_integral.cpp)
  target_compile_features(adaptivesimplex_vector_integral PRIVATE cxx_std_20)
  target_link_libraries(adaptivesimplex_vector_integral PRIVATE adaptivesimplex::adaptive)

  add_executable(adaptivesimplex_two_peak_integral examples/two_peak_integral.cpp)
  target_compile_features(adaptivesimplex_two_peak_integral PRIVATE cxx_std_20)
  target_link_libraries(adaptivesimplex_two_peak_integral PRIVATE adaptivesimplex_examples_common)

  add_executable(adaptivesimplex_level_set_integral examples/level_set_integral.cpp)
  target_compile_features(adaptivesimplex_level_set_integral PRIVATE cxx_std_20)
  target_link_libraries(adaptivesimplex_level_set_integral PRIVATE adaptivesimplex_examples_common)
endif()

if(ADAPTIVESIMPLEX_BUILD_DOC_TOOLS)
  add_executable(
    adaptivesimplex_readme_comparison_frames
    docs/tools/readme_comparison_frames.cpp
  )
  target_compile_features(adaptivesimplex_readme_comparison_frames PRIVATE cxx_std_20)
  target_include_directories(
    adaptivesimplex_readme_comparison_frames PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/docs/tools"
  )
  target_link_libraries(
    adaptivesimplex_readme_comparison_frames PRIVATE
    adaptivesimplex_examples_common
  )
endif()

if(ADAPTIVESIMPLEX_BUILD_BENCHMARKS)
  add_executable(
    adaptivesimplex_level_set_scaling_benchmark
    benchmarks/level_set_scaling_benchmark.cpp
  )
  target_compile_features(adaptivesimplex_level_set_scaling_benchmark PRIVATE cxx_std_20)
  target_link_libraries(
    adaptivesimplex_level_set_scaling_benchmark PRIVATE
    adaptivesimplex::adaptive
    adaptivesimplex::cut
  )

  add_executable(
    adaptivesimplex_level_set_overhead_benchmark
    benchmarks/level_set_overhead_benchmark.cpp
  )
  target_compile_features(adaptivesimplex_level_set_overhead_benchmark PRIVATE cxx_std_20)
  target_link_libraries(
    adaptivesimplex_level_set_overhead_benchmark PRIVATE
    adaptivesimplex::core
    adaptivesimplex::cut
  )

  add_executable(adaptivesimplex_two_peak_benchmark benchmarks/two_peak_benchmark.cpp)
  target_compile_features(adaptivesimplex_two_peak_benchmark PRIVATE cxx_std_20)
  target_link_libraries(adaptivesimplex_two_peak_benchmark PRIVATE adaptivesimplex_examples_common)

  add_executable(adaptivesimplex_grid_overhead_benchmark benchmarks/grid_overhead_benchmark.cpp)
  target_compile_features(adaptivesimplex_grid_overhead_benchmark PRIVATE cxx_std_20)
  target_link_libraries(adaptivesimplex_grid_overhead_benchmark PRIVATE adaptivesimplex::core)
endif()

install(
  TARGETS adaptivesimplex_core adaptivesimplex_cut adaptivesimplex_adaptive
  EXPORT adaptivesimplex-targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)
install(
  DIRECTORY include/
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(
  EXPORT adaptivesimplex-targets
  NAMESPACE adaptivesimplex::
  FILE adaptivesimplex-targets.cmake
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/adaptivesimplex"
)

configure_package_config_file(
  cmake/adaptivesimplex-config.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/adaptivesimplex-config.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/adaptivesimplex"
)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/adaptivesimplex-config-version.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY SameMajorVersion
)
install(
  FILES
  "${CMAKE_CURRENT_BINARY_DIR}/adaptivesimplex-config.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/adaptivesimplex-config-version.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/adaptivesimplex"
)
