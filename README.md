# P1673 reference implementation

This is a reference implementation of P1673,
"A free function linear algebra interface based on the BLAS."
You can find the latest submitted revision of P1673
[at this URL](https://wg21.link/p1673).

## Requirements

  - CMake >= 3.24
  - A C++23 compiler and standard library
    (multidimensional subscript `A[i, j]`, concepts)
  - mdspan: the standard library's `std::mdspan` where it has one,
    otherwise the [Kokkos implementation](https://github.com/kokkos/mdspan)

## Using it

```c++
#include <experimental/linalg>

std::vector<double> storage(3 * 4);
stdblas::mdspan A(storage.data(), 3, 4);   // std::mdspan, when available
stdblas::linalg::scale(2.0, A);
A[1, 2] = 5.0;
```

The library lives in namespace `stdblas`, linalg in `stdblas::linalg`.
Which mdspan it uses is decided at compile time
(see `include/experimental/__p1673_bits/mdspan_backend.hpp`):

  - If the standard library defines `__cpp_lib_mdspan`, linalg works on
    `std::mdspan`, and `stdblas::mdspan`, `stdblas::extents`, the layouts
    and so on are the standard ones.
  - Otherwise, or if `LINALG_USE_KOKKOS_MDSPAN` is defined, it uses the Kokkos
    implementation, and `stdblas::mdspan` names that.

The C++26 additions to mdspan are used when present:
`submdspan` and the padded layouts (`layout_left_padded`, `layout_right_padded`).
The Kokkos implementation has both. The macros `LINALG_HAS_SUBMDSPAN` and
`LINALG_HAS_PADDED_LAYOUTS` tell whether they are available.

## Tested toolchains

  - GCC 16 with libstdc++, in C++23 and C++26 modes (`std::mdspan`;
    C++26 adds `submdspan` and the padded layouts)
  - Clang 23 with libc++, C++23 (`std::mdspan`)
  - GCC 16 and Clang 23 with the Kokkos mdspan implementation
    (`-DLINALG_USE_KOKKOS_MDSPAN=ON`)

Not yet ported: the Kokkos Kernels backend (`tpl-implementations/`,
`LINALG_ENABLE_KOKKOS`) still targets `std::experimental::linalg` and the
removed mdspan macros; CMake refuses to enable it until it is ported.

## Brief build instructions

1. GoogleTest (GTest), to build the tests: an installed one is used if CMake
   finds it, otherwise it is fetched from GitHub.
   With libc++, GTest must be built with libc++ too.
2. mdspan, only if the standard library has no `std::mdspan` or you want the
   Kokkos one: an installed one is used if CMake finds it
   (set `mdspan_DIR` or `CMAKE_PREFIX_PATH`), otherwise it is fetched from GitHub.
3. Run CMake:
   - If you want to build tests, set LINALG_ENABLE_TESTS=ON
   - If you want to build examples, set LINALG_ENABLE_EXAMPLES=ON
   - To use the Kokkos mdspan even where `std::mdspan` exists,
     set LINALG_USE_KOKKOS_MDSPAN=ON
   - C++23 is the default; set CMAKE_CXX_STANDARD=26 for C++26.
   - If you have a BLAS installation, set LINALG_ENABLE_BLAS=ON.
     BLAS support is currently experimental.
   - If you have a TBB (Threading Building Blocks) installation
     and want to use TBB, set LINALG_ENABLE_TBB=ON (and optionally
     set TBB_DIR to the lib/cmake/TBB subdirectory of your TBB installation,
     or wherever the TBBConfig.cmake file happens to live).
     TBB support is currently experimental.
4. Build and install as usual. Installed, the library is the CMake target
   `stdblas::linalg` (`find_package(LinAlg)`).
5. If you enabled tests, use "ctest" to run them

## More detailed MSVC build instructions

These predate the move to C++23 and have not been checked since.

Be sure to build mdspan and googletest in the Release configuration before installing.

The following CMake options are known to work:

- mdspan_DIR=${MDSPAN_INSTALL_DIR}\lib\cmake\mdspan
  (where MDSPAN_INSTALL_DIR is the path to your mdspan installation)
- GTEST_INCLUDE_DIR=${GTEST_INSTALL_DIR}\include
  (where GTEST_INSTALL_DIR is the path to your googletest installation)
- GTEST_LIBRARY=${GTEST_INSTALL_DIR}\lib\gtest.lib
- GTEST_MAIN_LIBRARY=${GTEST_INSTALL_DIR}\lib\gtest_main.lib

When building tests, for all CMAKE_CXX_FLAGS_* options,
you might need to change "/MD" to "/MT", depending on how googletest was built.
