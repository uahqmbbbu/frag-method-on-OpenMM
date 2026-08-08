# ----------------------------------------------------------------------------
# CMake版本和项目定义
# ----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.12)
project(OpenMMFragMLP LANGUAGES CXX CUDA)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(APPLE)
    set (CMAKE_INSTALL_NAME_DIR "@rpath")
    set (EXTRA_COMPILE_FLAGS "-msse2 -stdlib=libc++")
endif(APPLE)

# ----------------------------------------------------------------------------
# 找库
# ----------------------------------------------------------------------------
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
find_package(OpenMM REQUIRED)

# ----------------------------------------------------------------------------
# 定义库
# ----------------------------------------------------------------------------

# toolkit库
# ----------------------------------------------------------------------------
set(toolbasis_target toolbasis)
set(toolbasis_dir src/toolkit/basis)
set(toolbasis_source_dir ${toolbasis_dir}/src)
set(toolbasis_include_dir ${toolbasis_dir}/include)

file(GLOB hpaths ${toolbasis_include_dir}/*.h)
file(GLOB hpppaths ${toolbasis_include_dir}/*.hpp)
set(toolbasis_include_files ${hpaths} ${hpppaths})

file(GLOB cpppaths ${toolbasis_source_dir}/*.cpp)
set(toolbasis_source_files ${cpppaths})

add_library(${toolbasis_target} STATIC
    ${toolbasis_source_files}
    ${toolbasis_include_files})

target_include_directories(${toolbasis_target} PUBLIC
    ${toolbasis_include_dir})

set_target_properties(${toolbasis_target} PROPERTIES 
    POSITION_INDEPENDENT_CODE ON
    INSTALL_RPATH "$ORIGIN"
    DISABLE_PRECOMPILE_HEADERS ON)

target_compile_options(${toolbasis_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

target_link_options(${toolbasis_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

#install(TARGETS ${toolbasis_target} DESTINATION release)


# openmmapi force
# ----------------------------------------------------------------------------
set(fragmlp_interface_target OpenMMFragMLP)

set(fragmlp_plugin_dirs src/openmmapi)

set(openmmapi_include_dirs)
foreach(subdir ${fragmlp_plugin_dirs})
    set(openmmapi_include_dirs ${openmmapi_include_dirs} ${CMAKE_CURRENT_SOURCE_DIR}/${subdir}/include)
    set(openmmapi_include_dirs ${openmmapi_include_dirs} ${CMAKE_CURRENT_SOURCE_DIR}/${subdir}/include/internal)
endforeach(subdir)

set(openmmapi_include_files)
foreach(dir ${openmmapi_include_dirs})
    file(GLOB hpaths ${dir}/*.h)
    file(GLOB hpppaths ${dir}/*.hpp)
    set(openmmapi_include_files ${openmmapi_include_files} ${hpaths})
    set(openmmapi_include_files ${openmmapi_include_files} ${hpppaths})
endforeach(dir)

set(openmmapi_source_dirs)
set(openmmapi_source_include_files)
set(openmmapi_source_files)
foreach(subdir ${fragmlp_plugin_dirs})
    set(current_dir ${CMAKE_CURRENT_SOURCE_DIR}/${subdir})
    file(GLOB include_files ${current_dir}/src/*.h)
    file(GLOB src_files ${current_dir}/src/*.cpp)
    set(openmmapi_source_dirs ${openmmapi_source_dirs} ${current_dir})
    set(openmmapi_source_include_files ${openmmapi_source_include_files} ${include_files})
    set(openmmapi_source_files ${openmmapi_source_files} ${src_files})
endforeach(subdir)

add_library(${fragmlp_interface_target} STATIC
    ${openmmapi_source_files}
    ${openmmapi_source_include_files}
    ${openmmapi_include_files})
    
target_include_directories(${fragmlp_interface_target} PUBLIC
    ${openmmapi_include_dirs}
    ${openmmapi_source_include_dirs})

target_link_libraries(${fragmlp_interface_target} PUBLIC
    OpenMM::OpenMM
    toolbasis)

set_target_properties(${toolbasis_target} PROPERTIES 
    POSITION_INDEPENDENT_CODE ON
    INSTALL_RPATH "$ORIGIN"
    DISABLE_PRECOMPILE_HEADERS ON)

target_compile_definitions(${toolbasis_target} PRIVATE 
    FragMLP_BUILDING_SHARED_LIBRARY
)

target_compile_options(${toolbasis_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

target_link_options(${toolbasis_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

#install(TARGETS ${fragmlp_interface_target} DESTINATION release)


# ----------------------------------------------------------------------------
# 4. 各平台实现与测试
# ----------------------------------------------------------------------------
add_subdirectory(src/platforms/reference)

add_subdirectory(src/toolkit/uds)
add_subdirectory(src/toolkit/md)

add_subdirectory(src/calculators/eegmfcc)
add_subdirectory(src/calculators/protein)

add_subdirectory(src/clients/mace)
add_subdirectory(src/clients/hotpp)
add_subdirectory(src/clients/hotpp-batch)
add_subdirectory(src/clients/hotpp-hp)

add_subdirectory(tests)
