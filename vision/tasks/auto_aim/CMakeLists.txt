add_library(auto_aim OBJECT
    aimer.cpp
    voter.cpp
    shooter.cpp
    debug_stream.cpp
    multithread/commandgener.cpp
    multithread/yolo_pipeline.cpp)
target_link_libraries(auto_aim PUBLIC io rmu_perception)
