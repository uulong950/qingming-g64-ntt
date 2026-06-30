cmake_minimum_required(VERSION 3.24)

project(qingming_g64_ntt LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_HIP_ARCHITECTURES gfx1100 CACHE STRING "AMD GPU architecture")

add_library(qingming_g64_ntt src/qingming_g64_ntt.hip)
target_include_directories(qingming_g64_ntt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(qingming_g64_ntt PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

add_executable(test_ntt test/test_ntt.cpp)
target_link_libraries(test_ntt PRIVATE qingming_g64_ntt)

set_source_files_properties(bench/bench_ntt.cpp PROPERTIES LANGUAGE HIP)
add_executable(bench_ntt bench/bench_ntt.cpp)
target_link_libraries(bench_ntt PRIVATE qingming_g64_ntt)

add_executable(simple_ntt examples/simple_ntt.cpp)
target_link_libraries(simple_ntt PRIVATE qingming_g64_ntt)
