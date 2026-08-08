set(ipc_target toolipc)

set(ipc_dir ${CMAKE_CURRENT_SOURCE_DIR})
file(GLOB src_files ${ipc_dir}/*.cpp)
file(GLOB incl_files ${ipc_dir}/*.h)
set(ipc_include_file ${incl_files})
set(ipc_source_files ${src_files})

# add_library(${ipc_target} SHARED
#     ${ipc_source_files}
#     ${ipc_include_files})

add_library(${ipc_target} INTERFACE)

target_include_directories(${ipc_target} INTERFACE
    ${ipc_dir})

target_link_libraries(${ipc_target} INTERFACE
    toolbasis)

set_target_properties(${ipc_target} PROPERTIES 
    INSTALL_RPATH "$ORIGIN"
    DISABLE_PRECOMPILE_HEADERS ON)

target_compile_options(${ipc_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

target_link_options(${ipc_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)


# ----------------------------------------------------------------------------
#set(PYBIND11_FINDPYTHON ON)
#find_package(pybind11 REQUIRED)
#
#pybind11_add_module(ipc-python ipc-py-wrapper.cpp)
#
#target_compile_definitions(ipc_python PRIVATE 
#    SERVER_CLIENT_CXX_IMPLEMENT=1
#    SERVER_CLIENT_PYTHON_BINDING=1
#)
#
#target_compile_features(ipc_python PRIVATE
#	cxx_std_14)
#
#set_target_properties(ipc_python PROPERTIES 
#	LIBRARY_OUTPUT_DIRECTORY "${CMAKE_INSTALL_PREFIX}/release/lib"
#)
