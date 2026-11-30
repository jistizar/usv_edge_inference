cmake_minimum_required(VERSION 3.10)
project(USVEdgeInference LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 14)

# Encontrar dependencias
find_package(OpenCV REQUIRED)
find_package(depthai CONFIG REQUIRED) # Añadido para la OAK-1

include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(/usr/local/cuda/include)
link_directories(/usr/local/cuda/lib64)
include_directories(/usr/include/aarch64-linux-gnu)
link_directories(/usr/lib/aarch64-linux-gnu)

add_executable(live_profiler_oak1 src/live_profiler_oak1.cu)

# Enlazar TensorRT, CUDA, OpenCV y DepthAI (OAK-1)
target_link_libraries(live_profiler_oak1 
    ${OpenCV_LIBS} 
    nvinfer 
    cudart 
    depthai::core
)
