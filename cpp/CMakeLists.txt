find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED NO_MODULE)
if(Eigen3_VERSION VERSION_LESS 3.4)
  message(FATAL_ERROR "Eigen3 >= 3.4 is required")
endif()

set(
  _adaptivesimplex_sources
  zero_temp/src/types.cpp
  zero_temp/src/tight_binding.cpp
  zero_temp/src/vertex_cache.cpp
  zero_temp/src/geometry.cpp
  zero_temp/src/simplex_rules.cpp
  zero_temp/src/adaptive_integrator.cpp
  zero_temp/src/bindings.cpp
)

nanobind_add_module(
  _native
  ${_adaptivesimplex_sources}
)

target_compile_features(_native PRIVATE cxx_std_17)
target_include_directories(
  _native PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/zero_temp/include
)
target_link_libraries(_native PRIVATE Eigen3::Eigen)

install(TARGETS _native LIBRARY DESTINATION adaptivesimplex)
