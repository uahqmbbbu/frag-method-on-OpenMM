#-- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -
#Protein Calculator
#-- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- --
set(protein_target ProteinCalculator)

set(protein_dir ${CMAKE_CURRENT_SOURCE_DIR})
file(GLOB src_files ${protein_dir}/*.cpp)
file(GLOB incl_files ${protein_dir}/*.h)
set(protein_include_file ${incl_files})
set(protein_source_files ${src_files})

add_library(${protein_target} STATIC
    ${protein_source_files}
    ${protein_include_files})

target_include_directories(${protein_target} PUBLIC
    ${protein_dir})

target_link_libraries(${protein_target} PUBLIC
    tooluds)

set_target_properties(${protein_target} PROPERTIES 
    POSITION_INDEPENDENT_CODE ON
    INSTALL_RPATH "$ORIGIN"
    DISABLE_PRECOMPILE_HEADERS ON)

target_compile_options(${protein_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

target_link_options(${protein_target} PRIVATE 
    ${EXTRA_COMPILE_FLAGS}
)

#install(TARGETS ${protein_target} DESTINATION release)

