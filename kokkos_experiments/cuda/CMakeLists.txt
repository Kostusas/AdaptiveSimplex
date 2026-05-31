cmake_minimum_required(VERSION 3.24)
project(cusolver_eigh_benchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)

add_executable(
  cusolver_eigh_benchmark
  cusolver_eigh_benchmark.cu
  ../cpu_eigh_benchmark.cpp
  ../hermitian_matrix.cpp
  ../lapack_eigh.cpp
)
target_include_directories(cusolver_eigh_benchmark PRIVATE ..)
target_link_libraries(
  cusolver_eigh_benchmark
  PRIVATE
    CUDA::cudart
    CUDA::cusolver
    LAPACK::LAPACK
    BLAS::BLAS
    Eigen3::Eigen
)
