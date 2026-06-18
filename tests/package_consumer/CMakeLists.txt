cmake_minimum_required(VERSION 3.18)

project(adaptivesimplex_package_consumer LANGUAGES CXX)

find_package(adaptivesimplex CONFIG REQUIRED)

add_executable(adaptivesimplex_package_consumer main.cpp)
target_compile_features(adaptivesimplex_package_consumer PRIVATE cxx_std_20)
target_link_libraries(
  adaptivesimplex_package_consumer PRIVATE
  adaptivesimplex::adaptive
  adaptivesimplex::cut
)
