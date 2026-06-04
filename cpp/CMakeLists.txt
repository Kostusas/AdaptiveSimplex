if(SKBUILD)
  set(_adaptivesimplex_build_python_default ON)
else()
  set(_adaptivesimplex_build_python_default OFF)
endif()
option(
  ADAPTIVESIMPLEX_BUILD_PYTHON
  "Build the nanobind Python extension"
  ${_adaptivesimplex_build_python_default}
)
option(ADAPTIVESIMPLEX_BUILD_TIGHT_BINDING "Build the tight-binding specialization" ON)

set(_adaptivesimplex_cpp_dir "${CMAKE_CURRENT_SOURCE_DIR}")

add_library(
  adaptivesimplex_core STATIC
  core/geometry.cpp
)
target_compile_features(adaptivesimplex_core PUBLIC cxx_std_20)
target_include_directories(
  adaptivesimplex_core PUBLIC
  ${_adaptivesimplex_cpp_dir}
)
set_target_properties(adaptivesimplex_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(adaptivesimplex_adaptive INTERFACE)
target_compile_features(adaptivesimplex_adaptive INTERFACE cxx_std_20)
target_include_directories(
  adaptivesimplex_adaptive INTERFACE
  ${_adaptivesimplex_cpp_dir}
)
find_package(OpenMP QUIET COMPONENTS CXX)
target_link_libraries(adaptivesimplex_adaptive INTERFACE adaptivesimplex_core)
if(OpenMP_CXX_FOUND)
  target_link_libraries(adaptivesimplex_adaptive INTERFACE OpenMP::OpenMP_CXX)
endif()

if(ADAPTIVESIMPLEX_BUILD_TIGHT_BINDING)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.22 AND NOT DEFINED BLA_SIZEOF_INTEGER)
    set(BLA_SIZEOF_INTEGER 4)
  endif()
  find_package(LAPACK REQUIRED)
  include(CheckCXXSourceCompiles)

  set(_adaptivesimplex_check_required_libraries "${CMAKE_REQUIRED_LIBRARIES}")
  set(_adaptivesimplex_check_required_link_options "${CMAKE_REQUIRED_LINK_OPTIONS}")
  set(CMAKE_REQUIRED_LIBRARIES LAPACK::LAPACK)
  set(CMAKE_REQUIRED_LINK_OPTIONS ${LAPACK_LINKER_FLAGS})
  foreach(_adaptivesimplex_lapack_symbol IN ITEMS zheevd_ zheevd ZHEEVD)
    string(MAKE_C_IDENTIFIER "${_adaptivesimplex_lapack_symbol}" _adaptivesimplex_lapack_symbol_id)
    check_cxx_source_compiles(
      "extern \"C\" void ${_adaptivesimplex_lapack_symbol}(); int main() { auto fn = &${_adaptivesimplex_lapack_symbol}; return fn == nullptr; }"
      "ADAPTIVESIMPLEX_HAS_LAPACK_${_adaptivesimplex_lapack_symbol_id}"
    )
    if(ADAPTIVESIMPLEX_HAS_LAPACK_${_adaptivesimplex_lapack_symbol_id})
      set(ADAPTIVESIMPLEX_LAPACK_ZHEEVD_SYMBOL "${_adaptivesimplex_lapack_symbol}")
      break()
    endif()
  endforeach()
  set(CMAKE_REQUIRED_LIBRARIES "${_adaptivesimplex_check_required_libraries}")
  set(CMAKE_REQUIRED_LINK_OPTIONS "${_adaptivesimplex_check_required_link_options}")
  if(NOT ADAPTIVESIMPLEX_LAPACK_ZHEEVD_SYMBOL)
    message(FATAL_ERROR "Could not find a callable LAPACK zheevd symbol")
  endif()

  add_library(
    adaptivesimplex_tight_binding STATIC
    tight_binding/adaptive_simplex.cpp
    tight_binding/density_components.cpp
    tight_binding/integrals/linear_simplex_integral.cpp
    tight_binding/provider.cpp
  )
  target_compile_features(adaptivesimplex_tight_binding PUBLIC cxx_std_20)
  target_include_directories(
    adaptivesimplex_tight_binding PUBLIC
    ${_adaptivesimplex_cpp_dir}
  )
  target_compile_definitions(
    adaptivesimplex_tight_binding PRIVATE
    ADAPTIVESIMPLEX_LAPACK_ZHEEVD=${ADAPTIVESIMPLEX_LAPACK_ZHEEVD_SYMBOL}
  )
  target_link_libraries(adaptivesimplex_tight_binding PUBLIC adaptivesimplex_adaptive LAPACK::LAPACK)
  set_target_properties(adaptivesimplex_tight_binding PROPERTIES POSITION_INDEPENDENT_CODE ON)

  add_executable(
    adaptivesimplex_tight_binding_smoke
    tight_binding/tests/tight_binding_smoke.cpp
  )
  target_compile_features(adaptivesimplex_tight_binding_smoke PRIVATE cxx_std_20)
  target_link_libraries(
    adaptivesimplex_tight_binding_smoke PRIVATE
    adaptivesimplex_tight_binding
  )
  add_test(NAME adaptivesimplex_tight_binding_smoke COMMAND adaptivesimplex_tight_binding_smoke)
endif()

if(ADAPTIVESIMPLEX_BUILD_PYTHON)
  if(NOT ADAPTIVESIMPLEX_BUILD_TIGHT_BINDING)
    message(FATAL_ERROR "Python bindings require ADAPTIVESIMPLEX_BUILD_TIGHT_BINDING=ON")
  endif()
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(
    _native
    bindings/python.cpp
  )
  target_compile_features(_native PRIVATE cxx_std_20)
  target_include_directories(
    _native PRIVATE
    ${_adaptivesimplex_cpp_dir}
  )
  target_link_libraries(_native PRIVATE adaptivesimplex_tight_binding)
  install(TARGETS _native LIBRARY DESTINATION adaptivesimplex)
endif()

add_executable(
  adaptivesimplex_core_smoke
  core/tests/core_smoke.cpp
)
target_compile_features(adaptivesimplex_core_smoke PRIVATE cxx_std_20)
target_link_libraries(adaptivesimplex_core_smoke PRIVATE adaptivesimplex_core)
add_test(NAME adaptivesimplex_core_smoke COMMAND adaptivesimplex_core_smoke)

add_executable(
  adaptivesimplex_adaptive_smoke
  adaptive/tests/adaptive_smoke.cpp
)
target_compile_features(adaptivesimplex_adaptive_smoke PRIVATE cxx_std_20)
target_link_libraries(adaptivesimplex_adaptive_smoke PRIVATE adaptivesimplex_adaptive)
add_test(NAME adaptivesimplex_adaptive_smoke COMMAND adaptivesimplex_adaptive_smoke)
