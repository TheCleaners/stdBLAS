find_package(GTest)
if (NOT GTest_FOUND)
  message(STATUS "No installed GTest found, fetching from GitHub")
  include(FetchContent)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.17.0
    EXCLUDE_FROM_ALL
  )
  # need to set the variables in CACHE due to CMP0077
  set(gtest_disable_pthreads ON CACHE INTERNAL "")
  if(MSVC)
    set(gtest_force_shared_crt ON CACHE INTERNAL "")
  endif()
  FetchContent_MakeAvailable(googletest) # defines GTest::gtest, GTest::gtest_main
endif()

add_subdirectory(native)

if(LINALG_ENABLE_KOKKOS)
  add_subdirectory(kokkos-based)
endif()
