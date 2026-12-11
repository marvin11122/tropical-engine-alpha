cmake_minimum_required(VERSION 3.18)
project(tropical_engine_alpha LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_executable(tropical_cpu src/cpu_bench.cpp src/hugepages.cpp)
target_include_directories(tropical_cpu PRIVATE include)
target_compile_options(tropical_cpu PRIVATE -O3 -march=westmere -mpopcnt)

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  add_executable(tropical_cuda cuda/tropical_cuda.cu)
  target_include_directories(tropical_cuda PRIVATE include)
  set_target_properties(tropical_cuda PROPERTIES
    CUDA_ARCHITECTURES 61
    CUDA_STANDARD 14
    CUDA_STANDARD_REQUIRED ON)

  add_executable(tropical_batch cuda/tropical_batch.cu)
  target_include_directories(tropical_batch PRIVATE include)
  set_target_properties(tropical_batch PROPERTIES
    CUDA_ARCHITECTURES 61
    CUDA_STANDARD 14
    CUDA_STANDARD_REQUIRED ON)
endif()
