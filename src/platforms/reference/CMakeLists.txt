#---------------------------------------------------
# OpenMM FragMLP Plugin Reference Platform
#----------------------------------------------------
set(fragmlp_kernel_target OpenMMFragMLPReferenceKernel)

set(kernel_include_dir ${CMAKE_CURRENT_SOURCE_DIR}/include)
file(GLOB fullpaths ${kernel_include_dir}/*.h)
set(kernel_include_files ${fullpaths})

set(kernel_source_dir ${CMAKE_CURRENT_SOURCE_DIR}/src)
SET(kernel_source_files)
SET(kernel_source_include_files)
FILE(GLOB src_files ${kernel_source_dir}/*.cpp)
FILE(GLOB include_files ${kernel_source_dir}/*.h)
SET(kernel_source_files         ${kernel_source_files}         ${src_files})
SET(kernel_source_include_files ${kernel_source_include_files} ${include_files})

add_library(${fragmlp_kernel_target} STATIC
    ${kernel_source_files}
    ${kernel_source_include_files}
    ${kernel_include_files})

target_include_directories(${fragmlp_kernel_target} PUBLIC
    ${kernel_source_dir}
    ${kernel_include_dir})

target_link_libraries(${fragmlp_kernel_target} PUBLIC
    OpenMMFragMLP)

set_target_properties(${fragmlp_kernel_target} PROPERTIES 
    POSITION_INDEPENDENT_CODE ON
    INSTALL_RPATH "$ORIGIN"
    DISABLE_PRECOMPILE_HEADERS ON)

target_compile_definitions(${fragmlp_kernel_target} PRIVATE 
    FragMLP_BUILDING_SHARED_LIBRARY
)

target_compile_options(${fragmlp_kernel_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

target_link_options(${fragmlp_kernel_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

#install(TARGETS ${fragmlp_kernel_target} DESTINATION release)
