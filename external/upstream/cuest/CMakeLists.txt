if(ENABLE_cuEST)
    find_package(cuEST 0.3 MODULE REQUIRED)
    add_library(cuest_external INTERFACE)  # dummy
else()
    message(STATUS "Optional addon ${Blue}unsought: cuEST${ColourReset}")
    add_library(cuest_external INTERFACE)  # dummy
endif()
