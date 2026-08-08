SET(client_target client-mace-tcp)

find_package(CUDAToolkit REQUIRED)
find_package(Torch REQUIRED)
if(Torch_FOUND)
    message(STATUS "Torch found at: ${Torch_DIR}")
endif()

set(mace_dir ${CMAKE_CURRENT_SOURCE_DIR})
file(GLOB src_files ${mace_dir}/*.cpp)
file(GLOB incl_files ${mace_dir}/*.h ${mace_dir}/*.hpp)
set(mace_include_file ${incl_files})
set(mace_source_files ${src_files})

add_executable(${client_target}
    ${mace_source_files}
    ${mace_include_files})

target_include_directories(${client_target} PUBLIC
    ${mace_dir})

target_link_libraries(${client_target} PUBLIC
    toolipc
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
