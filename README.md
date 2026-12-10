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

The library is the C++26 `std::linalg` interface on its own: algorithms
called with an execution policy accept it, and run the same sequential code
(an implementation may parallelize them; this one does not).

## Conformance to C++26 [linalg]

The library follows [linalg] in the C++ working draft
([cplusplus/draft](https://github.com/cplusplus/draft) as of 2026-12-09,
which differs from N5050 only in `vector_idx_abs_max` returning `size_type`).

  - The public algorithm declarations, with their constraints and Mandates
    (as `static_assert`s), are generated from the draft's text:
    `python3 tools/generate_algorithms.py <draft>/source/numerics.tex >
    include/experimental/__p1673_bits/linalg_algorithms.hpp`.
    The generator stops on any clause it cannot translate.
  - `tests/native/cxx26_conformance.cpp` tests the interface and the
    semantics the standard specifies (generalized sums, precision of
    intermediate terms, proxy references, packed layouts, edge cases).
  - Two independent test suites were also run against it: the [linalg]
    tests of [libycxx](https://github.com/yrashk/libycxx) (all pass with
    GCC 16) and of [ccforge](https://github.com/kalcohol/ccforge). Of
    ccforge's tests, those that fail were each judged to expect something
    the standard doesn't require (saturating integer sums, `unsigned`
    norms, Mandates as constraints, counts of accessor copies, its own
    internal names).

There is no official conformance suite for [linalg]. These suites are
independent projects, the judgments above and the library's own tests
come from one reading of the draft, and so does every choice below; a
review by someone who knows [linalg] well is welcome.

Where the draft leaves a choice, or cannot be followed literally:

  - The overloads with a `BinaryDivideOp divide` also require that
    `BinaryDivideOp` is not an mdspan. Without that, the in-place solve
    `f(A, t, d, B, divide)` and the out-of-place `f(A, t, d, B, X)` are
    ambiguous when `X` is a writable mdspan.
  - `transposed` of a `layout_left_padded` or `layout_right_padded` mdspan
    with a static `padding_value`: the draft passes the padded stride as
    the padding argument, which the padded mapping's precondition forbids
    when they differ. The result has the same stride, built from the
    extents.
  - `setup_givens_rotation` for complex arguments returns `r` with the
    phase of `a` (as LAPACK's xLARTG does). The draft's prose calls `r`
    the Euclidean norm, which with a real `c` is only possible for a
    real `a`.
  - With an execution policy, an exception from element access calls
    `std::terminate`, as for the parallel algorithms
    ([algorithms.parallel.exceptions]). With libc++, the standard
    policies need `-fexperimental-library`; without it the overloads are
    not declared.
  - Quality of implementation: each output element is accessed once where
    the specification evaluates it once (`scale`, `matrix_product`), and
    the two and Frobenius norms sum the squares in a wider type when one
    holds them (`long double` on x86), else rescale as LAPACK's xLASSQ.

Removed, as not part of C++26: the Kokkos Kernels and BLAS backends and
their options, `left_side`/`right_side` and the `Side`-taking
`triangular_matrix_matrix_solve`, the symmetric and Hermitian rank-1
and rank-k updates without `alpha`, `conjugated_scalar` and
`scaled_scalar`, and the customization traits (now internal).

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
