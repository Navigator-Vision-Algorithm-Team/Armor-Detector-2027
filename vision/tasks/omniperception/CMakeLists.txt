add_library(omniperception OBJECT decider.cpp omni_jobs.cpp omni_pnp.cpp)
target_link_libraries(omniperception PUBLIC io rmu_perception)
