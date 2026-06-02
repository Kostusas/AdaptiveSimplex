cmake_minimum_required(VERSION 3.18...3.30)
project(adaptivesimplex LANGUAGES CXX)
include(CTest)

if(NOT SKBUILD)
  message(
    WARNING
      "This CMake file is intended to be driven by scikit-build-core. "
      "Use 'pip install -e .' to build the extension."
  )
endif()

add_subdirectory(cpp)
