SET(client_target client_deepmd)

# 如果 DeePMD 有自己的 Config.cmake 文件，可以使用 find_package(DeePMD REQUIRED)
find_package(DeePMD REQUIRED)

# 否则，需要手动指定路径：
# find_library(DEEPMD_LIBRARY deepmd PATHS ENV CONDA_PREFIX/lib)
# find_path(DeePMD_INCLUDE_DIR deepmd/DeepPot.h PATHS ENV CONDA_PREFIX/include)
# if(NOT DeePMD_LIBRARY OR NOT DeePMD_INCLUDE_DIR)
#     message(FATAL_ERROR "Could not find DeePMD library or include files.")
# endif()

set(deepmd_dir ${CMAKE_CURRENT_SOURCE_DIR})
file(GLOB src_files ${deepmd_dir}/*.cpp)
file(GLOB incl_files ${deepmd_dir}/*.h)
set(deepmd_include_file ${incl_files})
set(deepmd_source_files ${src_files})

add_executable(${client_target}
    ${deepmd_source_files}
    ${deepmd_include_files})

target_include_directories(${client_target} PUBLIC
    ${DeePMD_INCLUDE_DIR}
    ${deepmd_dir})

target_link_libraries(${client_target} PUBLIC
    DeePMD::deepmd_cc
    toolipc)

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
