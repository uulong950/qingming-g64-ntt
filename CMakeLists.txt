cmake_minimum_required(VERSION 3.21)

project(qingming_g64_ntt LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)

function(add_qingming_executable target_name log_n exclude_from_all)
  if(${exclude_from_all})
    add_executable(${target_name} EXCLUDE_FROM_ALL
      src/main.hip
    )
  else()
    add_executable(${target_name}
      src/main.hip
    )
  endif()

  target_include_directories(${target_name} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  )

  target_compile_options(${target_name} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:HIP>:-O3>
  )

  target_compile_definitions(${target_name} PRIVATE
    __STDC_FORMAT_MACROS
    QINGMING_LOG_N=${log_n}
  )

  target_link_libraries(${target_name} PRIVATE Threads::Threads)
endfunction()

add_qingming_executable(qingming 27 FALSE)

foreach(log_n RANGE 20 27)
  add_qingming_executable(qingming_p${log_n} ${log_n} TRUE)
endforeach()

install(TARGETS qingming RUNTIME DESTINATION bin)

enable_testing()

add_test(
  NAME qingming_self_test
  COMMAND qingming --self-test
)

add_test(
  NAME qingming_fast_delta_sampled
  COMMAND qingming --interface fast --delta --sampled --sample-coeffs 4096
)

add_test(
  NAME qingming_standard_tiled_delta_sampled
  COMMAND qingming --interface standard --prelayout tiled --prelayout-check --delta --sampled --sample-coeffs 4096
)

add_custom_target(run_self_test
  COMMAND $<TARGET_FILE:qingming> --self-test
  DEPENDS qingming
  USES_TERMINAL
)

add_custom_target(run_fast_effect_test
  COMMAND $<TARGET_FILE:qingming> --interface fast --delta --sampled --sample-coeffs 4096
  DEPENDS qingming
  USES_TERMINAL
)

add_custom_target(run_standard_effect_test
  COMMAND $<TARGET_FILE:qingming> --interface standard --prelayout tiled --prelayout-check --delta --sampled --sample-coeffs 4096
  DEPENDS qingming
  USES_TERMINAL
)

add_custom_target(run_cpu_reference
  COMMAND $<TARGET_FILE:qingming> --interface fast --cpu-reference --threads 32 --cpu-logical 16777216
  DEPENDS qingming
  USES_TERMINAL
)

add_custom_target(bench_fast
  COMMAND $<TARGET_FILE:qingming> --interface fast --bench --runs 50 --warmup 1
  DEPENDS qingming
  USES_TERMINAL
)

add_custom_target(bench_standard
  COMMAND $<TARGET_FILE:qingming> --interface standard --prelayout tiled --bench --runs 50 --warmup 1
  DEPENDS qingming
  USES_TERMINAL
)

add_custom_target(bench_prelayout_tiled
  COMMAND $<TARGET_FILE:qingming> --prelayout tiled --prelayout-only --runs 50 --warmup 1
  DEPENDS qingming
  USES_TERMINAL
)

add_custom_target(bench_scaling_fast
  COMMAND ${CMAKE_COMMAND} -E echo "CSV schema: CSV,log_n,N,logical_size,interface,prelayout,runs,warmup,min_ms,median_ms,p95_ms,effective_logical_gb_s"
  COMMAND $<TARGET_FILE:qingming_p20> --interface fast --bench --runs 50 --warmup 1 --csv
  COMMAND $<TARGET_FILE:qingming_p21> --interface fast --bench --runs 50 --warmup 1 --csv
  COMMAND $<TARGET_FILE:qingming_p22> --interface fast --bench --runs 50 --warmup 1 --csv
  COMMAND $<TARGET_FILE:qingming_p23> --interface fast --bench --runs 50 --warmup 1 --csv
  COMMAND $<TARGET_FILE:qingming_p24> --interface fast --bench --runs 50 --warmup 1 --csv
  COMMAND $<TARGET_FILE:qingming_p25> --interface fast --bench --runs 50 --warmup 1 --csv
  COMMAND $<TARGET_FILE:qingming_p26> --interface fast --bench --runs 50 --warmup 1 --csv
  COMMAND $<TARGET_FILE:qingming_p27> --interface fast --bench --runs 50 --warmup 1 --csv
  DEPENDS
    qingming_p20
    qingming_p21
    qingming_p22
    qingming_p23
    qingming_p24
    qingming_p25
    qingming_p26
    qingming_p27
  USES_TERMINAL
)

add_custom_target(bench_scaling_standard
  COMMAND ${CMAKE_COMMAND} -E echo "CSV schema: CSV,log_n,N,logical_size,interface,prelayout,runs,warmup,min_ms,median_ms,p95_ms,effective_logical_gb_s"
  COMMAND $<TARGET_FILE:qingming_p20> --interface standard --prelayout tiled --bench --runs 50 --warmup 1 --csv
  COMMAND $<TARGET_FILE:qingming_p21> --interface standard --prelayout tiled --bench --runs 50 --warmup 1 --csv
  COMMAND $<TARGET_FILE:qingming_p22> --interface standard --prelayout tiled --bench --runs 50 --warmup 1 --csv
  COMMAND $<TARGET_FILE:qingming_p23> --interface standard --prelayout tiled --bench --runs 50 --warmup 1 --csv
  COMMAND $<TARGET_FILE:qingming_p24> --interface standard --prelayout tiled --bench --runs 50 --warmup 1 --csv
  COMMAND $<TARGET_FILE:qingming_p25> --interface standard --prelayout tiled --bench --runs 50 --warmup 1 --csv
  COMMAND $<TARGET_FILE:qingming_p26> --interface standard --prelayout tiled --bench --runs 50 --warmup 1 --csv
  COMMAND $<TARGET_FILE:qingming_p27> --interface standard --prelayout tiled --bench --runs 50 --warmup 1 --csv
  DEPENDS
    qingming_p20
    qingming_p21
    qingming_p22
    qingming_p23
    qingming_p24
    qingming_p25
    qingming_p26
    qingming_p27
  USES_TERMINAL
)
