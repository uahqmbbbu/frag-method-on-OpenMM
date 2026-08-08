set(toolmd_target toolmd)

set(toolmd_dir ${CMAKE_CURRENT_SOURCE_DIR})
set(toolmd_source_dir ${toolmd_dir}/src)
set(toolmd_include_dir ${toolmd_dir}/include)

file(GLOB hpaths ${toolmd_include_dir}/*.h)
file(GLOB hpppaths ${toolmd_include_dir}/*.hpp)
set(toolmd_include_files ${hpaths} ${hpppaths})

file(GLOB cpppaths ${toolmd_source_dir}/*.cpp)
set(toolmd_source_files ${cpppaths})

add_library(${toolmd_target} STATIC
    ${toolmd_source_files}
    ${toolmd_include_files})

target_include_directories(${toolmd_target} PUBLIC
    ${toolmd_include_dir})

target_link_libraries(${toolmd_target} PUBLIC
    OpenMMFragMLPReferenceKernel)

set_target_properties(${toolmd_target} PROPERTIES 
    POSITION_INDEPENDENT_CODE ON
    INSTALL_RPATH "$ORIGIN"
    DISABLE_PRECOMPILE_HEADERS ON)

target_compile_options(${toolmd_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

target_link_options(${toolmd_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

# binary program
add_executable(main-eegmfcc main-eegmfcc.cpp)
target_link_libraries(main-eegmfcc PRIVATE
    toolmd
    EEGMFCCCalculator)

add_executable(main-protein main-protein.cpp)
target_link_libraries(main-protein PRIVATE
    toolmd
    ProteinCalculator)
 
add_executable(main-mm main-mm.cpp)
target_link_libraries(main-mm PRIVATE
    toolmd)

set_target_properties(main-eegmfcc main-protein main-mm PROPERTIES 
    INSTALL_RPATH "$ORIGIN"
    DISABLE_PRECOMPILE_HEADERS ON)

target_compile_options(main-eegmfcc PRIVATE ${EXTRA_COMPILE_FLAGS})
target_compile_options(main-protein PRIVATE ${EXTRA_COMPILE_FLAGS})
target_compile_options(main-mm PRIVATE ${EXTRA_COMPILE_FLAGS})

target_link_options(main-eegmfcc PRIVATE ${EXTRA_COMPILE_FLAGS})
target_link_options(main-protein PRIVATE ${EXTRA_COMPILE_FLAGS})
target_link_options(main-mm PRIVATE ${EXTRA_COMPILE_FLAGS})

install(TARGETS main-eegmfcc main-protein main-mm DESTINATION release)
