add_executable(test_lame   test_lame.cpp)
add_executable(test_cpml   test_cpml.cpp)
add_executable(test_filter test_filter.cpp)

foreach(tgt test_lame test_cpml test_filter)
    target_link_libraries(${tgt} PRIVATE fwi2d_core GTest::GTest GTest::Main)
    target_include_directories(${tgt} PRIVATE ${CMAKE_SOURCE_DIR}/include)
    add_test(NAME ${tgt} COMMAND ${tgt})
endforeach()
