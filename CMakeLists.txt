cmake_minimum_required(VERSION 3.20)
project(NeRStudio LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89)

find_package(CUDA REQUIRED)
find_package(Python3 3.9 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 QUIET)

if(NOT pybind11_FOUND)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    find_package(pybind11 REQUIRED)
endif()

include_directories(${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
include_directories(${PROJECT_SOURCE_DIR}/src/cpp/include)

set(CUDA_SOURCES
    src/cpp/cuda/hash_grid.cu
    src/cpp/cuda/mlp.cu
    src/cpp/cuda/volume_render.cu
    src/cpp/cuda/trainer.cu
    src/cpp/cuda/shadow_mapper.cu
    src/cpp/cuda/global_illumination.cu
    src/cpp/cuda/object_manipulator.cu
    src/cpp/cuda/conditional_nerf.cu
    src/cpp/cuda/weather_renderer.cu
)

set(CPP_SOURCES
    src/cpp/core/nerf_renderer.cpp
    src/cpp/core/nerf_network.cpp
    src/cpp/core/camera.cpp
    src/cpp/bindings/pybind_module.cpp
)

add_library(nerstudio_core STATIC
    ${CUDA_SOURCES}
    ${CPP_SOURCES}
)

set_target_properties(nerstudio_core PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

target_compile_options(nerstudio_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

pybind11_add_module(nerstudio_cuda src/cpp/bindings/pybind_module.cpp)
target_link_libraries(nerstudio_cuda PRIVATE nerstudio_core)

enable_testing()
