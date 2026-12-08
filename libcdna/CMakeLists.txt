# AMD CDNA1 Wave64 kernels for the Instinct MI100.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libcdna LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_plugin_gpu_targets(CDNA_GPU_TARGETS "^gfx908(:|$)")
if(NOT CDNA_GPU_TARGETS)
  message(STATUS "libcdna: requires gfx908, and this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

include(cdna_sources.cmake)
rad_add_plugin(libcdna kernels
  SOURCES     ${CDNA_SHARED_DECLARATION}
  HIP_SOURCES ${CDNA_SHARED_HIP}
  GPU_TARGETS ${CDNA_GPU_TARGETS}
  INCLUDES    ${CDNA_SHARED_DIR} ${CDNA_SHARED_DIR}/../kernelcommon)
string(REPLACE ";" " " CDNA_BUILD_TARGET "${CDNA_GPU_TARGETS}")
target_compile_definitions(libcdna PRIVATE CDNA_BUILD_TARGET="${CDNA_BUILD_TARGET}")
set_target_properties(libcdna PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
rad_add_cdna_selftest()
