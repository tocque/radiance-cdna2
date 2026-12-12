# AMD CDNA2 Wave64 kernels for the Instinct MI200 family.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libcdna2 LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_plugin_gpu_targets(CDNA2_GPU_TARGETS "^gfx90a(:|$)")
if(NOT CDNA2_GPU_TARGETS)
  message(STATUS "libcdna2: requires gfx90a, and this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

include(../libcdna/cdna_sources.cmake)
rad_add_plugin(libcdna2 kernels
  SOURCES     ${CDNA_SHARED_DECLARATION}
  HIP_SOURCES ${CDNA_SHARED_HIP} cdna2_collectives.hip cdna2_packed_gemm.hip cdna2_qsa.hip
  GPU_TARGETS ${CDNA2_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR} ${CDNA_SHARED_DIR} ${CDNA_SHARED_DIR}/../kernelcommon)
string(REPLACE ";" " " CDNA2_BUILD_TARGET "${CDNA2_GPU_TARGETS}")
target_compile_definitions(libcdna2 PRIVATE RAD_CDNA2=1 CDNA_BUILD_TARGET="${CDNA2_BUILD_TARGET}")
set_target_properties(libcdna2 PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
rad_add_cdna_selftest()
