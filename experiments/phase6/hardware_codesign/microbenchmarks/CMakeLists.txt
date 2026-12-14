cmake_minimum_required(VERSION 3.20)
project(qwen4boom_phase6_microbenchmarks CXX)

find_package(Vulkan REQUIRED)
find_program(GLSLANG_VALIDATOR glslangValidator REQUIRED)

set(SPV ${CMAKE_CURRENT_BINARY_DIR}/stream_read.spv)
add_custom_command(
  OUTPUT ${SPV}
  COMMAND ${GLSLANG_VALIDATOR} -V ${CMAKE_CURRENT_SOURCE_DIR}/stream_read.comp -o ${SPV}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/stream_read.comp
  VERBATIM)
add_custom_target(stream_shader ALL DEPENDS ${SPV})

add_executable(vulkan_stream vulkan_stream.cpp)
target_link_libraries(vulkan_stream PRIVATE Vulkan::Vulkan)
target_compile_features(vulkan_stream PRIVATE cxx_std_17)
add_dependencies(vulkan_stream stream_shader)

add_executable(cpu_memory_avx2 cpu_memory_avx2.cpp)
target_compile_features(cpu_memory_avx2 PRIVATE cxx_std_17)
if (MSVC)
  target_compile_options(cpu_memory_avx2 PRIVATE /arch:AVX2 /O2)
else()
  target_compile_options(cpu_memory_avx2 PRIVATE -O3 -mavx2 -mfma)
endif()

add_executable(qmoe_packet_cpu qmoe_packet_cpu.cpp)
target_compile_features(qmoe_packet_cpu PRIVATE cxx_std_17)
if (MSVC)
  target_compile_options(qmoe_packet_cpu PRIVATE /arch:AVX2 /O2)
else()
  target_compile_options(qmoe_packet_cpu PRIVATE -O3 -mavx2 -mfma)
endif()
