find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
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
target_compile_definitions(
  _native PRIVATE
  ADAPTIVESIMPLEX_LAPACK_ZHEEVD=${ADAPTIVESIMPLEX_LAPACK_ZHEEVD_SYMBOL}
)
target_link_libraries(_native PRIVATE LAPACK::LAPACK)

install(TARGETS _native LIBRARY DESTINATION adaptivesimplex)
