add_executable(softmax1 softmax1.cu)
target_link_libraries(softmax1 PRIVATE ${CUDA_LIBRARIES})

add_executable(softmax2 softmax2.cu)
target_link_libraries(softmax2 PRIVATE ${CUDA_LIBRARIES})

add_executable(softmax3 softmax3.cu)
target_link_libraries(softmax3 PRIVATE ${CUDA_LIBRARIES})

add_executable(softmax4 softmax4.cu)
target_link_libraries(softmax4 PRIVATE ${CUDA_LIBRARIES})