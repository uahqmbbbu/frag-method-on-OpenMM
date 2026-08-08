#-- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -
#EEGMFCC Calculator
#-- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- --
set(eegmfcc_target EEGMFCCCalculatorNEO)

set(eegmfcc_dir ${CMAKE_CURRENT_SOURCE_DIR})
file(GLOB src_files ${eegmfcc_dir}/*.cpp)
file(GLOB incl_files ${eegmfcc_dir}/*.h)
set(eegmfcc_include_file ${incl_files})
set(eegmfcc_source_files ${src_files})

add_library(${eegmfcc_target} STATIC
    ${eegmfcc_source_files}
    ${eegmfcc_include_files})

target_include_directories(${eegmfcc_target} PUBLIC
    ${eegmfcc_dir})

target_link_libraries(${eegmfcc_target} PUBLIC
    tooluds)

set_target_properties(${eegmfcc_target} PROPERTIES 
    POSITION_INDEPENDENT_CODE ON
    INSTALL_RPATH "$ORIGIN"
    DISABLE_PRECOMPILE_HEADERS ON)

target_compile_options(${eegmfcc_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

target_link_options(${eegmfcc_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

#install(TARGETS ${eegmfcc_target} DESTINATION release)
