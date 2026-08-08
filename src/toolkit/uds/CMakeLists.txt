set(uds_target tooluds)

set(uds_dir ${CMAKE_CURRENT_SOURCE_DIR})
file(GLOB src_files ${uds_dir}/*.cpp)
file(GLOB incl_files ${uds_dir}/*.h)
set(uds_include_file ${incl_files})
set(uds_source_files ${src_files})

# add_library(${uds_target} SHARED
#     ${uds_source_files}
#     ${uds_include_files})

add_library(${uds_target} INTERFACE)

target_include_directories(${uds_target} INTERFACE
    ${uds_dir})

target_link_libraries(${uds_target} INTERFACE
    toolbasis)

set_target_properties(${uds_target} PROPERTIES 
    INSTALL_RPATH "$ORIGIN"
    DISABLE_PRECOMPILE_HEADERS ON)

target_compile_options(${uds_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

target_link_options(${uds_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)
