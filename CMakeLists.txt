cmake_minimum_required(VERSION 3.18)
project(YOLO_Jetson LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(OpenCV REQUIRED)

add_executable(yolo_in_c main.cpp)

target_include_directories(yolo_in_c PRIVATE
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(yolo_in_c PRIVATE
    ${OpenCV_LIBS}
    CUDA::cudart
    nvinfer
)
