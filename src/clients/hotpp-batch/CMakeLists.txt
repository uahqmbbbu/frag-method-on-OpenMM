SET(client_target client-hotpp-batch)

find_package(CUDAToolkit REQUIRED)
find_package(Torch REQUIRED)
if(Torch_FOUND)
    message(STATUS "Torch found at: ${Torch_DIR}")
endif()

set(hotpp_dir ${CMAKE_CURRENT_SOURCE_DIR})
file(GLOB src_files ${hotpp_dir}/*.cpp)
file(GLOB incl_files ${hotpp_dir}/*.h ${hotpp_dir}/*.hpp)
set(hotpp_include_file ${incl_files})
set(hotpp_source_files ${src_files})

add_executable(${client_target}
    ${hotpp_source_files}
    ${hotpp_include_files})

target_include_directories(${client_target} PUBLIC
    ${hotpp_dir})

target_link_libraries(${client_target} PUBLIC
    tooluds
    torch
    torch_cuda
    c10
    c10_cuda
    CUDA::cudart)

set_target_properties(${client_target} PROPERTIES 
    INSTALL_RPATH "$ORIGIN"
    DISABLE_PRECOMPILE_HEADERS ON)

target_compile_options(${client_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

target_link_options(${client_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

install(TARGETS ${client_target} DESTINATION release)
