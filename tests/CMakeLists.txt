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
