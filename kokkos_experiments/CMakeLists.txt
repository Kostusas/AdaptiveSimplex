cmake_minimum_required(VERSION 3.20)
project(kokkos_test LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Kokkos REQUIRED)

add_executable(kokkos_test kokkos_test.cpp)
target_link_libraries(kokkos_test Kokkos::kokkos)