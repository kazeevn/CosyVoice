cmake_minimum_required(VERSION 3.31)
project(cosyvoice CXX C ASM)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(THIRD_PARTY ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party)
option(CV_TOOLS "Build the adb test tools" OFF)

add_library(litert SHARED IMPORTED)
set_target_properties(litert PROPERTIES
  IMPORTED_LOCATION ${THIRD_PARTY}/litert/lib/libLiteRt.so
  INTERFACE_INCLUDE_DIRECTORIES ${THIRD_PARTY}/litert/include)

add_library(engine INTERFACE)
target_compile_options(engine INTERFACE -march=armv9-a+i8mm+dotprod+fp16+bf16 -O3 -ffast-math -fno-finite-math-only)
target_link_libraries(engine INTERFACE litert log android)

if(CV_TOOLS)
  add_executable(cv_cli cli.cpp)
  target_link_libraries(cv_cli engine)
  add_executable(graph_bench graph_bench.cpp)
  target_link_libraries(graph_bench engine)
else()
  add_library(cosyvoice SHARED jni.cpp)
  target_link_libraries(cosyvoice engine)
endif()
