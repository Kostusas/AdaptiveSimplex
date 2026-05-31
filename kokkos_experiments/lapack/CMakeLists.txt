cmake_minimum_required(VERSION 3.20)
project(lapack_eigh_test LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)

add_executable(
  lapack_test
  ../lapack_test.cpp
  ../cpu_eigh_benchmark.cpp
  ../lapack_eigh.cpp
  ../hermitian_matrix.cpp
)
target_include_directories(lapack_test PRIVATE ..)
target_link_libraries(lapack_test PRIVATE LAPACK::LAPACK BLAS::BLAS Eigen3::Eigen)

add_executable(
  lapack_workspace_benchmark
  ../lapack_workspace_benchmark.cpp
  ../hermitian_matrix.cpp
)
target_include_directories(lapack_workspace_benchmark PRIVATE ..)
target_link_libraries(
  lapack_workspace_benchmark
  PRIVATE
    LAPACK::LAPACK
    BLAS::BLAS
    Eigen3::Eigen
)
