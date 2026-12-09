
cmake_minimum_required(VERSION 3.24)
project(LinAlg
  VERSION 0.0.1
  LANGUAGES CXX
)

################################################################################

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

################################################################################

option(LINALG_ENABLE_COVERAGE "Enable LLVM source-based coverage" Off)
option(LINALG_ENABLE_TESTS "Enable tests." Off)
option(LINALG_ENABLE_EXAMPLES "Build examples." Off)
#option(LINALG_ENABLE_BENCHMARKS "Enable benchmarks." Off)
#option(LINALG_ENABLE_COMP_BENCH "Enable compilation benchmarks." Off)

option(LINALG_USE_KOKKOS_MDSPAN
  "Use the Kokkos mdspan implementation even if the standard library provides std::mdspan." Off)
option(LINALG_ENABLE_ATOMIC_REF "Try to enable atomic_ref support" OFF)

################################################################################
# stdBLAS requires C++23 (multidimensional subscript A[i, j], concepts, and
# std::mdspan where the standard library has it). A higher standard may be
# requested with CMAKE_CXX_STANDARD.

if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 23)
elseif(CMAKE_CXX_STANDARD LESS 23)
  message(FATAL_ERROR "stdBLAS requires C++23 or later; CMAKE_CXX_STANDARD is ${CMAKE_CXX_STANDARD}")
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
message(STATUS "Using C++${CMAKE_CXX_STANDARD}")

if(LINALG_ENABLE_ATOMIC_REF)
  # check_linker_flag requires CMake 3.18.
  set(LINK_OPTIONS "${LINK_OPTIONS} -latomic")
endif()

################################################################################

# mdspan: the standard library's std::mdspan when it has one (decided again
# at compile time by the headers, see mdspan_backend.hpp), otherwise the Kokkos
# implementation, installed or fetched.
include(CheckCXXSourceCompiles)
check_cxx_source_compiles([[
#include <version>
#ifndef __cpp_lib_mdspan
#error no std::mdspan
#endif
#include <mdspan>
int main() { std::mdspan<int, std::dextents<int, 2>> m; return static_cast<int>(m.rank()) - 2; }
]] LINALG_HAVE_STD_MDSPAN)

set(LINALG_MDSPAN_TARGET "")
if(LINALG_HAVE_STD_MDSPAN AND NOT LINALG_USE_KOKKOS_MDSPAN)
  message(STATUS "mdspan: the standard library's std::mdspan")
else()
  find_package(mdspan QUIET)
  if(mdspan_FOUND)
    message(STATUS "mdspan: Kokkos mdspan, installed in ${mdspan_DIR}")
  else()
    message(STATUS "mdspan: Kokkos mdspan, fetched from GitHub")
    include(FetchContent)
    FetchContent_Declare(
      mdspan
      GIT_REPOSITORY https://github.com/kokkos/mdspan.git
      GIT_TAG        stable
      EXCLUDE_FROM_ALL
    )
    FetchContent_MakeAvailable(mdspan)
  endif()
  # An installed mdspan exports mdspan::mdspan; a fetched one defines mdspan.
  if(TARGET mdspan::mdspan)
    set(LINALG_MDSPAN_TARGET mdspan::mdspan)
  else()
    set(LINALG_MDSPAN_TARGET mdspan)
  endif()
endif()

find_package(BLAS)
option(LINALG_ENABLE_BLAS
  "Assume that we are linking with a BLAS library."
  ${BLAS_FOUND})

find_package(TBB)
option(LINALG_ENABLE_TBB
  "Enable TBB. Default: autodetect TBB installation."
  ${TBB_FOUND})
if(LINALG_ENABLE_TBB)
  find_package(TBB REQUIRED)
endif()

# The Kokkos Kernels backend (tpl-implementations/) has not been ported to
# C++23 and namespace stdblas yet: it still targets std::experimental::linalg
# and mdspan's removed compatibility macros, so it would not compile.
option(LINALG_ENABLE_KOKKOS
  "Enable the Kokkos Kernels backend (not yet ported to this C++23 version)." Off)
if(LINALG_ENABLE_KOKKOS)
  message(FATAL_ERROR
    "LINALG_ENABLE_KOKKOS: the Kokkos Kernels backend (tpl-implementations/) "
    "has not been ported to C++23 and namespace stdblas yet.")
endif()

################################################################################

CONFIGURE_FILE(include/experimental/__p1673_bits/linalg_config.h.in
  include/experimental/__p1673_bits/linalg_config.h)

################################################################################

add_library(linalg INTERFACE)
add_library(stdblas::linalg ALIAS linalg)

target_compile_features(linalg INTERFACE cxx_std_23)
if(LINALG_MDSPAN_TARGET)
  target_link_libraries(linalg INTERFACE ${LINALG_MDSPAN_TARGET})
endif()
if(LINALG_USE_KOKKOS_MDSPAN)
  target_compile_definitions(linalg INTERFACE LINALG_USE_KOKKOS_MDSPAN)
endif()

if(LINALG_ENABLE_TBB)
  target_link_libraries(linalg INTERFACE TBB::tbb)
endif()

if(LINALG_ENABLE_KOKKOS)
  target_link_libraries(linalg INTERFACE Kokkos::kokkos)
  target_link_libraries(linalg INTERFACE Kokkos::kokkoskernels)
  target_include_directories(linalg INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/tpl-implementations/include>
  )
endif()

target_include_directories(linalg INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include> # the generated linalg_config.h
  $<INSTALL_INTERFACE:include>
)

################################################################################

install(TARGETS linalg EXPORT linalgTargets
  INCLUDES DESTINATION include
)

install(EXPORT linalgTargets
    FILE linalgTargets.cmake
    NAMESPACE stdblas::
    DESTINATION cmake
)

export(TARGETS linalg
    NAMESPACE stdblas::
    FILE linalgTargets.cmake
)

install(DIRECTORY include/experimental DESTINATION include)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/include/experimental/__p1673_bits/linalg_config.h
    DESTINATION include/experimental/__p1673_bits
)

include(CMakePackageConfigHelpers)
configure_package_config_file(cmake/LinAlgConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/LinAlgConfig.cmake
  INSTALL_DESTINATION cmake
)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/LinAlgConfigVersion.cmake
  COMPATIBILITY SameMajorVersion
)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/LinAlgConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/LinAlgConfigVersion.cmake
    DESTINATION cmake
)

################################################################################

set(COVERAGE_BINARIES_FILE "${CMAKE_BINARY_DIR}/coverage_binaries.txt")

# Reset file at configure time
file(WRITE ${COVERAGE_BINARIES_FILE} "")

if(LINALG_ENABLE_COVERAGE)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(STATUS "Enabling Clang source-based coverage")
    set(COVERAGE_FLAGS "-O0 -g -fprofile-instr-generate -fcoverage-mapping")

    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${COVERAGE_FLAGS}")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${COVERAGE_FLAGS}")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fprofile-instr-generate")
  else()
    message(FATAL_ERROR "LINALG_ENABLE_COVERAGE requires Clang")
  endif()
endif()

function(register_gtest_coverage target)
  add_custom_command(TARGET ${target} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E echo "$<TARGET_FILE:${target}>" >> ${COVERAGE_BINARIES_FILE}
    COMMENT "Registering ${target} for coverage"
  )
endfunction()

################################################################################

if(LINALG_ENABLE_TESTS)
  enable_testing()
  add_subdirectory(tests)
  add_subdirectory(compilation_tests)
endif()

if(LINALG_ENABLE_EXAMPLES)
 add_subdirectory(examples)
endif()

#if(LINALG_ENABLE_BENCHMARKS)
# add_subdirectory(benchmarks)
#endif()
#
#if(LINALG_ENABLE_COMP_BENCH)
#  add_subdirectory(comp_bench)
#endif()
