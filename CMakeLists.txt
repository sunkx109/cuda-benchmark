cmake_minimum_required(VERSION 3.24)
project(cuda_benchmark LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# scripts/build.sh 会按检测到的 compute capability 传入具体值； 无 GPU 环境用
# all-major（编译慢一些但产物可在任何 sm_75+ 卡上跑）。
if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

# -lineinfo：让 SASS 能对照回源码行号，dump_sass.sh 归档时用
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3>)
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

# 公共 harness：header-only
add_library(harness INTERFACE)
target_include_directories(harness INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/common)

add_subdirectory(memory)
# 后续主题有实验后再开启： add_subdirectory(sm) add_subdirectory(smem)
# add_subdirectory(tensor_core) add_subdirectory(scheduling)
