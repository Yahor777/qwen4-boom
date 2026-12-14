cmake_minimum_required(VERSION 3.20)
project(qwen4boom_phase8_microbenchmarks CXX)

find_package(Vulkan REQUIRED)
find_program(GLSLANG_VALIDATOR glslangValidator REQUIRED)

foreach(shader int4_routed_matvec qsa_f16_indexer)
  set(SPV ${CMAKE_CURRENT_BINARY_DIR}/${shader}.spv)
  add_custom_command(
    OUTPUT ${SPV}
    COMMAND ${GLSLANG_VALIDATOR} -V ${CMAKE_CURRENT_SOURCE_DIR}/vulkan/${shader}.comp -o ${SPV}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/vulkan/${shader}.comp
    VERBATIM)
  add_custom_target(${shader}_spv ALL DEPENDS ${SPV})
endforeach()

add_executable(int4_cpu_benchmark int4_cpu_benchmark.cpp)
target_compile_features(int4_cpu_benchmark PRIVATE cxx_std_17)
if (MSVC)
  target_compile_options(int4_cpu_benchmark PRIVATE /arch:AVX2 /O2 /openmp)
else()
  target_compile_options(int4_cpu_benchmark PRIVATE -O3 -mavx2 -mfma -fopenmp)
  target_link_options(int4_cpu_benchmark PRIVATE -fopenmp)
endif()

# The Vulkan compute runner is target-hardware-only. It is intentionally not
# cross-platform benchmark evidence until executed on RX570/gfx803.
add_executable(vulkan_phase8_bench vulkan_phase8_bench.cpp)
target_link_libraries(vulkan_phase8_bench PRIVATE Vulkan::Vulkan)
target_compile_features(vulkan_phase8_bench PRIVATE cxx_std_17)
add_dependencies(vulkan_phase8_bench int4_routed_matvec_spv qsa_f16_indexer_spv)
