//@HEADER
// ************************************************************************
//
//                        Kokkos v. 4.0
//       Copyright (2022) National Technology & Engineering
//               Solutions of Sandia, LLC (NTESS).
//
// Under the terms of Contract DE-NA0003525 with NTESS,
// the U.S. Government retains certain rights in this software.
//
// Part of Kokkos, under the Apache License v2.0 with LLVM Exceptions.
// See https://kokkos.org/LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// ************************************************************************
//@HEADER

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS1_MATRIX_FROB_NORM_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS1_MATRIX_FROB_NORM_HPP_

#include <cmath>
#include <cstdlib>
#include <type_traits>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {
namespace impl {


// begin anonymous namespace
namespace {

template <class Exec, class A_t, class Scalar>
struct is_custom_matrix_frob_norm_avail : std::false_type {};

template <class Exec, class A_t, class Scalar>
  requires (
    std::is_same_v<
      decltype(matrix_frob_norm
	       (std::declval<Exec>(),
		std::declval<A_t>(),
		std::declval<Scalar>()
		)
	       ),
      Scalar
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_matrix_frob_norm_avail<
  Exec, A_t, Scalar
>
  : std::true_type{};
} // end anonymous namespace

template<
    class ElementType,
    class IndexType,
    ::std::size_t numRows,
    ::std::size_t numCols,
    class Layout,
    class Accessor,
    class Scalar>
Scalar matrix_frob_norm(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType, extents<IndexType, numRows, numCols>, Layout, Accessor> A,
  Scalar init)
{
  // [linalg.algs.blas1.matfrobnorm]: the square root of the sum of the
  // square of init and the squares of the absolute values of the
  // elements of A.
  using M = decltype(A);
  return impl::square_sum_norm<Scalar, typename M::value_type, typename M::reference>(
    init, [&](auto&& f) {
      for (IndexType i = 0; i < A.extent(0); ++i) {
        for (IndexType j = 0; j < A.extent(1); ++j) {
          f(A[i,j]);
        }
      }
    });
}

template<class ExecutionPolicy,
  class ElementType,
  class IndexType,
  ::std::size_t numRows,
  ::std::size_t numCols,
  class Layout,
  class Accessor,
  class Scalar>
Scalar matrix_frob_norm(
  ExecutionPolicy&& exec,
  mdspan<ElementType, extents<IndexType, numRows, numCols>, Layout, Accessor> A,
  Scalar init)
{
  constexpr bool use_custom = is_custom_matrix_frob_norm_avail<
    decltype(impl::map_execpolicy_with_check(exec)), decltype(A), Scalar
    >::value;

  if constexpr (use_custom) {
    return matrix_frob_norm(impl::map_execpolicy_with_check(exec), A, init);
  }
  else {
    return matrix_frob_norm(impl::inline_exec_t(), A, init);
  }
}

template<
    class ElementType,
    class IndexType,
    ::std::size_t numRows,
    ::std::size_t numCols,
    class Layout,
    class Accessor,
    class Scalar>
Scalar matrix_frob_norm(
  mdspan<
    ElementType,
    extents<IndexType, numRows, numCols>,
    Layout,
    Accessor> A,
  Scalar init)
{
  return matrix_frob_norm(impl::default_exec_t{}, A, init);
}

namespace matrix_frob_norm_detail {
  // The point of this is to do correct ADL for abs,
  // without exposing "using std::abs" in the outer namespace.
  using std::abs;
  template<
    class ElementType,
    class IndexType, ::std::size_t numRows, ::std::size_t numCols,
    class Layout,
    class Accessor>
  auto matrix_frob_norm_return_type_deducer(
    mdspan<
      ElementType,
      extents<IndexType, numRows, numCols>,
      Layout,
      Accessor
    > A) -> decltype(std::declval<impl::abs_t<typename decltype(A)::value_type>>() *
                     std::declval<impl::abs_t<typename decltype(A)::value_type>>());

} // namespace matrix_frob_norm_detail

template<
  class ElementType,
  class IndexType,
  ::std::size_t numRows,
  ::std::size_t numCols,
  class Layout,
  class Accessor>
auto matrix_frob_norm(
  mdspan<
    ElementType, extents<IndexType, numRows, numCols>, Layout, Accessor
  > A)
  -> decltype(matrix_frob_norm_detail::matrix_frob_norm_return_type_deducer(A))
{
  using return_t = decltype(matrix_frob_norm_detail::matrix_frob_norm_return_type_deducer(A));
  return matrix_frob_norm(A, return_t{});
}

template<
  class ExecutionPolicy,
  class ElementType,
  class IndexType,
  ::std::size_t numRows,
  ::std::size_t numCols,
  class Layout,
  class Accessor>
auto matrix_frob_norm(
  ExecutionPolicy&& exec,
  mdspan<
    ElementType,
    extents<IndexType, numRows, numCols>,
    Layout,
    Accessor
  > A)
  -> decltype(matrix_frob_norm_detail::matrix_frob_norm_return_type_deducer(A))
{
  using return_t = decltype(matrix_frob_norm_detail::matrix_frob_norm_return_type_deducer(A));
  return matrix_frob_norm(exec, A, return_t{});
}

} // namespace impl

} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif //LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS1_MATRIX_FROB_NORM_HPP_
