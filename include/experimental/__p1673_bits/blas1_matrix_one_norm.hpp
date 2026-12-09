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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS1_MATRIX_ONE_NORM_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS1_MATRIX_ONE_NORM_HPP_

#include <cmath>
#include <cstdlib>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {
namespace impl {


// begin anonymous namespace
namespace {

template <class Exec, class A_t, class Scalar>
struct is_custom_matrix_one_norm_avail : std::false_type {};

template <class Exec, class A_t, class Scalar>
  requires (
    std::is_same_v<
      decltype(matrix_one_norm
	       (std::declval<Exec>(),
		std::declval<A_t>(),
		std::declval<Scalar>()
		)
	       ),
      Scalar
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_matrix_one_norm_avail<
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
Scalar matrix_one_norm(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType, extents<IndexType, numRows, numCols>, Layout, Accessor> A,
  Scalar init)
{
  // [linalg.algs.blas1.matonenorm]: init if there is no column, else the
  // sum of init and the one norm. The norm is formed in the type of
  // the magnitudes (Scalar may be complex); then init is added.
  using size_type = IndexType;
  using V = typename decltype(A)::value_type;
  if (A.extent(0) == 0 || A.extent(1) == 0) {
    return init;
  }
  auto magnitude = [&](size_type i, size_type j) {
    return impl::magnitude<Scalar, V>(A[i,j]);
  };
  auto column_sum = [&](size_type j) {
    auto sum = magnitude(0, j);
    for (size_type i = 1; i < A.extent(0); ++i) {
      sum += magnitude(i, j);
    }
    return sum;
  };
  auto norm = column_sum(0);
  for (size_type j = 1; j < A.extent(1); ++j) {
    auto sum = column_sum(j);
    if (norm < sum) {
      norm = std::move(sum);
    }
  }
  return static_cast<Scalar>(init + norm);
}

template<
  class ExecutionPolicy,
  class ElementType,
  class IndexType,
  ::std::size_t numRows,
  ::std::size_t numCols,
  class Layout,
  class Accessor,
  class Scalar>
Scalar matrix_one_norm(
  ExecutionPolicy&& exec,
  mdspan<ElementType, extents<IndexType, numRows, numCols>, Layout, Accessor> A,
  Scalar init)
{

  constexpr bool use_custom = is_custom_matrix_one_norm_avail<
    decltype(impl::map_execpolicy_with_check(exec)), decltype(A), Scalar
    >::value;

  if constexpr (use_custom) {
    return matrix_one_norm(impl::map_execpolicy_with_check(exec), A, init);
  }
  else {
    return matrix_one_norm(impl::inline_exec_t{}, A, init);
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
Scalar matrix_one_norm(
  mdspan<ElementType, extents<IndexType, numRows, numCols>, Layout, Accessor> A,
  Scalar init)
{
  return matrix_one_norm(impl::default_exec_t{}, A, init);
}


namespace matrix_one_norm_detail {

  // The point of this is to do correct ADL for abs,
  // without exposing "using std::abs" in the outer namespace.
  using std::abs;
  template<
    class ElementType,
    class IndexType, ::std::size_t numRows, ::std::size_t numCols,
    class Layout,
    class Accessor>
  auto matrix_one_norm_return_type_deducer(
    mdspan<ElementType, extents<IndexType, numRows, numCols>, Layout, Accessor> A) -> impl::abs_t<typename decltype(A)::value_type>;

} // namespace matrix_one_norm_detail

template<
  class ElementType,
  class IndexType,
  ::std::size_t numRows, ::std::size_t numCols,
  class Layout,
  class Accessor>
auto matrix_one_norm(
  mdspan<ElementType, extents<IndexType, numRows, numCols>, Layout, Accessor> A)
-> decltype(matrix_one_norm_detail::matrix_one_norm_return_type_deducer(A))
{
  using return_t = decltype(matrix_one_norm_detail::matrix_one_norm_return_type_deducer(A));
  return matrix_one_norm(A, return_t{});
}

template<class ExecutionPolicy,
         class ElementType,
	 class IndexType,
         ::std::size_t numRows,
         ::std::size_t numCols,
         class Layout,
         class Accessor>
auto matrix_one_norm(
  ExecutionPolicy&& exec,
  mdspan<ElementType, extents<IndexType, numRows, numCols>, Layout, Accessor> A)
-> decltype(matrix_one_norm_detail::matrix_one_norm_return_type_deducer(A))
{
  using return_t = decltype(matrix_one_norm_detail::matrix_one_norm_return_type_deducer(A));
  return matrix_one_norm(exec, A, return_t{});
}

} // namespace impl

} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif //LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS1_MATRIX_ONE_NORM_HPP_
