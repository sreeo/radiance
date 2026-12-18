if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(lamq LANGUAGES CXX)
  find_package(radiance REQUIRED)
  if(RAD_HIP_FOUND)
    enable_language(HIP)
  endif()
  rad_plugin_defaults()
endif()

set(LAMQ_COMMON
    ${CMAKE_CURRENT_SOURCE_DIR}/lamq.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ref_lamq.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/exports.cpp)

if(RAD_HIP_FOUND)
  rad_plugin_gpu_targets(LAMQ_GPU_TARGETS "^gfx12")
endif()
if(NOT RAD_HIP_FOUND OR NOT LAMQ_GPU_TARGETS)
  message(STATUS "lamq: no device build for gfx12 here -- only the host reference is built")
  rad_add_plugin(lamq kernels SOURCES ${LAMQ_COMMON})
else()
  get_property(lamq_langs GLOBAL PROPERTY ENABLED_LANGUAGES)
  if(NOT "HIP" IN_LIST lamq_langs)
    message(FATAL_ERROR "lamq: HIP_SOURCES need enable_language(HIP)")
  endif()
  rad_add_plugin(lamq kernels SOURCES ${LAMQ_COMMON}
                 HIP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/lamq.hip
                 GPU_TARGETS ${LAMQ_GPU_TARGETS})
  target_compile_definitions(lamq PRIVATE RAD_LAMQ_WITH_DEVICE=1)
endif()

target_compile_options(lamq PRIVATE -ffp-contract=off)
