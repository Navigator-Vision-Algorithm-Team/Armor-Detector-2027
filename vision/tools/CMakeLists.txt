cmake_minimum_required(VERSION 3.16)

add_library(tools OBJECT
    exiter.cpp
    ransac_sine_fitter.cpp
    img_tools.cpp
    plotter.cpp
    trajectory.cpp
    recorder.cpp
    pid.cpp
    crc.cpp
)

target_link_libraries(tools PUBLIC rmu_perception)
