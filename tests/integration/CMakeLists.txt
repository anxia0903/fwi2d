add_executable(test_forward_homogeneous test_forward_homogeneous.cu)
add_executable(test_adjoint_reciprocity test_adjoint_reciprocity.cu)

foreach(tgt test_forward_homogeneous test_adjoint_reciprocity)
    target_link_libraries(${tgt} PRIVATE fwi2d_core GTest::GTest GTest::Main)
    target_include_directories(${tgt} PRIVATE ${CMAKE_SOURCE_DIR}/include)
    set_target_properties(${tgt} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    add_test(NAME ${tgt} COMMAND ${tgt})
endforeach()
