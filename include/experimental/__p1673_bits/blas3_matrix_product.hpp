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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS3_MATRIX_PRODUCT_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS3_MATRIX_PRODUCT_HPP_

#include <cassert>
#include <optional>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {
namespace impl {



// (was: namespace impl {)
template <class Exec, class A_t, class B_t, class C_t>
struct is_custom_matrix_product_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class B_t, class E_t, class C_t>
struct is_custom_matrix_product_with_update_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class B_t, class E_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
	       matrix_product
	       (std::declval<Exec>(),
		std::declval<A_t>(),
		std::declval<B_t>(),
		std::declval<E_t>(),
		std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_matrix_product_with_update_avail<
  Exec, A_t, B_t, E_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)


// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class DiagSt_t, class B_t, class C_t>
struct is_custom_triang_mat_left_product_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class DiagSt_t, class B_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
	       triangular_matrix_product
	       (std::declval<Exec>(),
		std::declval<A_t>(),
		std::declval<Tr_t>(),
		std::declval<DiagSt_t>(),
		std::declval<B_t>(),
		std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_triang_mat_left_product_avail<
  Exec, A_t, Tr_t, DiagSt_t, B_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class DiagSt_t, class B_t, class C_t>
struct is_custom_triang_mat_right_product_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class DiagSt_t, class B_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
	       triangular_matrix_product
	       (std::declval<Exec>(),
		std::declval<B_t>(),
    	std::declval<A_t>(),
		std::declval<Tr_t>(),
		std::declval<DiagSt_t>(),
		std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_triang_mat_right_product_avail<
  Exec, A_t, Tr_t, DiagSt_t, B_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class DiagSt_t, class B_t, class E_t, class C_t>
struct is_custom_triang_mat_left_product_with_update_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class DiagSt_t, class B_t, class E_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
	       triangular_matrix_product
	       (std::declval<Exec>(),
		std::declval<A_t>(),
		std::declval<Tr_t>(),
		std::declval<DiagSt_t>(),
		std::declval<B_t>(),
    	std::declval<E_t>(),
		std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_triang_mat_left_product_with_update_avail<
  Exec, A_t, Tr_t, DiagSt_t, B_t, E_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class DiagSt_t, class B_t, class E_t, class C_t>
struct is_custom_triang_mat_right_product_with_update_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class DiagSt_t, class B_t, class E_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
	       triangular_matrix_product
	       (std::declval<Exec>(),
		std::declval<B_t>(),
    	std::declval<A_t>(),
		std::declval<Tr_t>(),
		std::declval<DiagSt_t>(),
    	std::declval<E_t>(),
		std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_triang_mat_right_product_with_update_avail<
  Exec, A_t, Tr_t, DiagSt_t, B_t, E_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class DiagSt_t, class C_t>
struct is_custom_triang_mat_left_product_inplace_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class DiagSt_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
	       triangular_matrix_left_product
	       (std::declval<Exec>(),
		std::declval<A_t>(),
		std::declval<Tr_t>(),
		std::declval<DiagSt_t>(),
		std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_triang_mat_left_product_inplace_avail<
  Exec, A_t, Tr_t, DiagSt_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class DiagSt_t, class C_t>
struct is_custom_triang_mat_right_product_inplace_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class DiagSt_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
	       triangular_matrix_right_product
	       (std::declval<Exec>(),
		std::declval<A_t>(),
		std::declval<Tr_t>(),
		std::declval<DiagSt_t>(),
		std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_triang_mat_right_product_inplace_avail<
  Exec, A_t, Tr_t, DiagSt_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class C_t>
struct is_custom_sym_matrix_left_product_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
	       symmetric_matrix_product
	       (std::declval<Exec>(),
		std::declval<A_t>(),
		std::declval<Tr_t>(),
		std::declval<B_t>(),
		std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_sym_matrix_left_product_avail<
  Exec, A_t, Tr_t, B_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)


// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class C_t>
struct is_custom_sym_matrix_right_product_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
	       symmetric_matrix_product
	       (std::declval<Exec>(),
		std::declval<B_t>(),
    	std::declval<A_t>(),
		std::declval<Tr_t>(),
		std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_sym_matrix_right_product_avail<
  Exec, A_t, Tr_t, B_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class E_t, class C_t>
struct is_custom_sym_matrix_left_product_with_update_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class E_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
	       symmetric_matrix_product
	       (std::declval<Exec>(),
		std::declval<A_t>(),
		std::declval<Tr_t>(),
		std::declval<B_t>(),
		std::declval<E_t>(),
		std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_sym_matrix_left_product_with_update_avail<
  Exec, A_t, Tr_t, B_t, E_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class E_t, class C_t>
struct is_custom_sym_matrix_right_product_with_update_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class E_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
	       symmetric_matrix_product
	       (std::declval<Exec>(),
		std::declval<B_t>(),
    	std::declval<A_t>(),
		std::declval<Tr_t>(),
		std::declval<E_t>(),
		std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_sym_matrix_right_product_with_update_avail<
  Exec, A_t, Tr_t, B_t, E_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)


// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class C_t>
struct is_custom_herm_matrix_left_product_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
	       hermitian_matrix_product
	       (std::declval<Exec>(),
		std::declval<A_t>(),
		std::declval<Tr_t>(),
		std::declval<B_t>(),
		std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_herm_matrix_left_product_avail<
  Exec, A_t, Tr_t, B_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class C_t>
struct is_custom_herm_matrix_right_product_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
	       hermitian_matrix_product
	       (std::declval<Exec>(),
		std::declval<B_t>(),
    	std::declval<A_t>(),
		std::declval<Tr_t>(),
		std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_herm_matrix_right_product_avail<
  Exec, A_t, Tr_t, B_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)


// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class E_t, class C_t>
struct is_custom_herm_matrix_left_product_with_update_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class E_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
	       hermitian_matrix_product
	       (std::declval<Exec>(),
		std::declval<A_t>(),
		std::declval<Tr_t>(),
		std::declval<B_t>(),
		std::declval<E_t>(),
		std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_herm_matrix_left_product_with_update_avail<
  Exec, A_t, Tr_t, B_t, E_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class E_t, class C_t>
struct is_custom_herm_matrix_right_product_with_update_avail : std::false_type {};
// (was: end of namespace impl)

// (was: namespace impl {)
template <class Exec, class A_t, class Tr_t, class B_t, class E_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
	       hermitian_matrix_product
	       (std::declval<Exec>(),
		std::declval<B_t>(),
    	std::declval<A_t>(),
		std::declval<Tr_t>(),
		std::declval<E_t>(),
		std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_herm_matrix_right_product_with_update_avail<
  Exec, A_t, Tr_t, B_t, E_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)


// Overwriting general matrix-matrix product

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void matrix_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  {
    using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_C>;

    for (size_type i = 0; i < C.extent(0); ++i) {
      for (size_type j = 0; j < C.extent(1); ++j) {
        typename decltype(C)::value_type sum{};
        for (size_type k = 0; k < A.extent(1); ++k) {
          sum += A[i,k] * B[k,j];
        }
        C[i,j] = sum;
      }
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void matrix_product(
  ExecutionPolicy&& exec,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_matrix_product_avail<
    decltype(impl::map_execpolicy_with_check(exec)), decltype(A), decltype(B), decltype(C)>::value;

  if constexpr (use_custom) {
    matrix_product(impl::map_execpolicy_with_check(exec), A, B, C);
  } else {
    matrix_product(impl::inline_exec_t{}, A, B, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void matrix_product(
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  matrix_product(impl::default_exec_t{}, A, B, C);
}


// Updating general matrix-matrix product

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void matrix_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_E, IndexType_C>;

  // C = E + AB: E is read before C is written, so E may be C.
  for (size_type i = 0; i < C.extent(0); ++i) {
    for (size_type j = 0; j < C.extent(1); ++j) {
      typename decltype(C)::value_type sum{};
      for (size_type k = 0; k < A.extent(1); ++k) {
        sum += A[i,k] * B[k,j];
      }
      C[i,j] = E[i,j] + sum;
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void matrix_product(
  ExecutionPolicy&& exec,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_matrix_product_with_update_avail<
    decltype(impl::map_execpolicy_with_check(exec)),
    decltype(A), decltype(B), decltype(E), decltype(C)>::value;

  if constexpr (use_custom) {
    matrix_product(impl::map_execpolicy_with_check(exec), A, B, E, C);
  } else {
    matrix_product(impl::inline_exec_t{}, A, B, E, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void matrix_product(
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  matrix_product(impl::default_exec_t{}, A, B, E, C);
}


// Overwriting triangular matrix-matrix product

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle /* t */,
  DiagonalStorage /* d */,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_C>;
  constexpr bool explicitDiagonal =
    std::is_same_v<DiagonalStorage, explicit_diagonal_t>;

  if constexpr (std::is_same_v<Triangle, lower_triangle_t>) {
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = ElementType_C{};
        const ptrdiff_t k_upper = explicitDiagonal ? i : i - ptrdiff_t(1);
        for (ptrdiff_t k = 0; k <= k_upper; ++k) {
          C[i,j] += A[i,k] * B[k,j];
        }
        if constexpr (! explicitDiagonal) {
          C[i,j] += /* 1 times */ B[i,j];
        }
      }
    }
  }
  else { // upper_triangle_t
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = ElementType_C{};
        const size_type k_lower = explicitDiagonal ? i : i + 1;
        for (size_type k = k_lower; k < C.extent(0); ++k) {
          C[i,j] += A[i,k] * B[k,j];
        }
        if constexpr (! explicitDiagonal) {
          C[i,j] += /* 1 times */ B[i,j];
        }
      }
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_product(
  ExecutionPolicy&& exec,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_triang_mat_left_product_avail<
    decltype(impl::map_execpolicy_with_check(exec)), decltype(A), Triangle, DiagonalStorage, decltype(B), decltype(C)>::value;

  if constexpr (use_custom) {
    triangular_matrix_product(impl::map_execpolicy_with_check(exec), A, t, d, B, C);
  } else {
    triangular_matrix_product(impl::inline_exec_t{}, A, t, d, B, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_product(
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  triangular_matrix_product(impl::default_exec_t{}, A, t, d, B, C);
}


template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle /* t */,
  DiagonalStorage /* d */,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_C>;
  constexpr bool explicitDiagonal =
    std::is_same_v<DiagonalStorage, explicit_diagonal_t>;

  if constexpr (std::is_same_v<Triangle, lower_triangle_t>) {
    for (size_type j = 0; j < C.extent(1); ++j) {
      const size_type k_lower = explicitDiagonal ? j : j + 1;
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = ElementType_C{};
        for (size_type k = k_lower; k < C.extent(1); ++k) {
          C[i,j] += B[i,k] * A[k,j];
        }
        if constexpr (! explicitDiagonal) {
          C[i,j] += /* 1 times */ B[i,j];
        }
      }
    }
  }
  else { // upper_triangle_t
    for (size_type j = 0; j < C.extent(1); ++j) {
      const ptrdiff_t k_upper = explicitDiagonal ? j : j - ptrdiff_t(1);
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = ElementType_C{};
        for (ptrdiff_t k = 0; k <= k_upper; ++k) {
          C[i,j] += B[i,k] * A[k,j];
        }
        if constexpr (! explicitDiagonal) {
          C[i,j] += /* 1 times */ B[i,j];
        }
      }
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_product(
  ExecutionPolicy&& exec,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_triang_mat_right_product_avail<
    decltype(impl::map_execpolicy_with_check(exec)),
    decltype(A), Triangle, DiagonalStorage, decltype(B), decltype(C)>::value;

  if constexpr (use_custom) {
    triangular_matrix_product(impl::map_execpolicy_with_check(exec), B, A, t, d, C);
  } else {
    triangular_matrix_product(impl::inline_exec_t{}, B, A, t, d, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_product(
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d ,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  triangular_matrix_product(impl::default_exec_t{}, B, A, t, d, C);
}


// Updating triangular matrix-matrix product

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle /* t */,
  DiagonalStorage /* d */,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_E, IndexType_C>;
  constexpr bool explicitDiagonal =
    std::is_same_v<DiagonalStorage, explicit_diagonal_t>;

  if constexpr (std::is_same_v<Triangle, lower_triangle_t>) {
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = E[i,j];
        const ptrdiff_t k_upper = explicitDiagonal ? i : i - ptrdiff_t(1);
        for (ptrdiff_t k = 0; k <= k_upper; ++k) {
          C[i,j] += A[i,k] * B[k,j];
        }
        if constexpr (! explicitDiagonal) {
          C[i,j] += /* 1 times */ B[i,j];
        }
      }
    }
  }
  else { // upper_triangle_t
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = E[i,j];
        const size_type k_lower = explicitDiagonal ? i : i + 1;
        for (size_type k = k_lower; k < C.extent(0); ++k) {
          C[i,j] += A[i,k] * B[k,j];
        }
        if constexpr (! explicitDiagonal) {
          C[i,j] += /* 1 times */ B[i,j];
        }
      }
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_product(
  ExecutionPolicy&& exec,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_triang_mat_left_product_with_update_avail<
    decltype(impl::map_execpolicy_with_check(exec)), decltype(A), Triangle, DiagonalStorage, decltype(B), decltype(E), decltype(C)>::value;

  if constexpr (use_custom) {
    triangular_matrix_product(impl::map_execpolicy_with_check(exec), A, t, d, B, E, C);
  } else {
    triangular_matrix_product(impl::inline_exec_t{}, A, t, d, B, E, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_product(
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  triangular_matrix_product(impl::default_exec_t{}, A, t, d, B, E, C);
}


template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle /* t */,
  DiagonalStorage /* d */,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_E, IndexType_C>;
  constexpr bool explicitDiagonal =
    std::is_same_v<DiagonalStorage, explicit_diagonal_t>;

  if constexpr (std::is_same_v<Triangle, lower_triangle_t>) {
    for (size_type j = 0; j < C.extent(1); ++j) {
      const size_type k_lower = explicitDiagonal ? j : j + 1;
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = E[i,j];
        for (size_type k = k_lower; k < C.extent(1); ++k) {
          C[i,j] += B[i,k] * A[k,j];
        }
        if constexpr (! explicitDiagonal) {
          C[i,j] += /* 1 times */ B[i,j];
        }
      }
    }
  }
  else { // upper_triangle_t
    for (size_type j = 0; j < C.extent(1); ++j) {
      const ptrdiff_t k_upper = explicitDiagonal ? j : j - ptrdiff_t(1);
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = E[i,j];
        for (ptrdiff_t k = 0; k <= k_upper; ++k) {
          C[i,j] += B[i,k] * A[k,j];
        }
        if constexpr (! explicitDiagonal) {
          C[i,j] += /* 1 times */ B[i,j];
        }
      }
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_product(
  ExecutionPolicy&& exec,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_triang_mat_right_product_with_update_avail<
    decltype(impl::map_execpolicy_with_check(exec)),
    decltype(A), Triangle, DiagonalStorage, decltype(B), decltype(E), decltype(C)>::value;

  if constexpr (use_custom) {
    triangular_matrix_product(impl::map_execpolicy_with_check(exec), B, A, t, d, E, C);
  } else {
    triangular_matrix_product(impl::inline_exec_t{}, B, A, t, d, E, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_product(
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d ,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  triangular_matrix_product(impl::default_exec_t{}, B, A, t, d, E, C);
}


// In-place triangular matrix-matrix product

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_left_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle /* t */,
  DiagonalStorage /* d */,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  using size_type = ::std::common_type_t<IndexType_A, IndexType_C>;
  constexpr bool explicitDiagonal =
    std::is_same_v<DiagonalStorage, explicit_diagonal_t>;

  if constexpr (std::is_same_v<Triangle, upper_triangle_t>) {
    for (size_type j=0; j < C.extent(1); ++j) {
      for (size_type k=0; k < C.extent(0); ++k) {
        for (size_type i=0; i < k; ++i) {
          C[i,j] += A[i,k] * C[k,j];
        }
        if constexpr (explicitDiagonal) {
          C[k,j] = A[k,k] * C[k,j];
        }
      }
    }
  }
  else { // lower_triangle_t
    for (size_type j=0; j < C.extent(1); ++j) {
      for (size_type k=C.extent(0); k > 0; --k) {
        for (size_type i=k; i < C.extent(0); i++) {
          C[i,j] += A[i,k-1] * C[k-1,j];
        }
        if constexpr (explicitDiagonal) {
          C[k-1,j] = A[k-1,k-1] * C[k-1,j];
        }
      }
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_left_product(
  ExecutionPolicy&& exec ,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_triang_mat_left_product_inplace_avail<
    decltype(impl::map_execpolicy_with_check(exec)), decltype(A), Triangle, DiagonalStorage, decltype(C)>::value;

  if constexpr (use_custom) {
    triangular_matrix_left_product(impl::map_execpolicy_with_check(exec), A, t, d, C);
  } else {
    triangular_matrix_left_product(impl::inline_exec_t{}, A, t, d, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_left_product(
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  triangular_matrix_left_product(impl::default_exec_t{}, A, t, d, C);
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_right_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle /* t */,
  DiagonalStorage /* d */,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  using size_type = ::std::common_type_t<IndexType_A, IndexType_C>;
  constexpr bool explicitDiagonal =
    std::is_same_v<DiagonalStorage, explicit_diagonal_t>;

  if constexpr (std::is_same_v<Triangle, upper_triangle_t>) {
    for (size_type j=C.extent(1); j > 0; --j) {
      if constexpr (explicitDiagonal) {
        for(size_type i=0; i < C.extent(0); ++i) {
          C[i,j-1] = C[i,j-1] * A[j-1,j-1];
        }
      }
      for (size_type k=0; k < j-1; k++) {
        for(size_type i=0; i < C.extent(0); ++i) {
          C[i,j-1] += C[i,k] * A[k,j-1];
        }
      }
    }
  }
  else { // lower_triangle_t
    for (size_type j=0; j < C.extent(1); ++j) {
      if constexpr (explicitDiagonal) {
        for (size_type i=0; i < C.extent(0); ++i) {
          C[i,j] = C[i,j] * A[j,j];
        }
      }
      for (size_type k=j+1; k < C.extent(1); ++k) {
        for (size_type i=0; i < C.extent(0); i++) {
          C[i,j] += C[i,k] * A[k,j];
        }
      }
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_right_product(
  ExecutionPolicy&& exec ,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_triang_mat_right_product_inplace_avail<
    decltype(impl::map_execpolicy_with_check(exec)), decltype(A), Triangle, DiagonalStorage, decltype(C)>::value;

  if constexpr (use_custom) {
    triangular_matrix_right_product(impl::map_execpolicy_with_check(exec), A, t, d, C);
  } else {
    triangular_matrix_right_product(impl::inline_exec_t{}, A, t, d, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class DiagonalStorage,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void triangular_matrix_right_product(
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d ,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  triangular_matrix_right_product(impl::default_exec_t{}, A, t, d, C);
}


// Overwriting symmetric matrix-matrix left product

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void symmetric_matrix_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle /* t */,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_C>;

  if constexpr (std::is_same_v<Triangle, lower_triangle_t>) {
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = ElementType_C{};
        for (size_type k = 0; k < A.extent(1); ++k) {
          ElementType_A aik = i <= k ? A[k,i] : A[i,k];
          C[i,j] += aik * B[k,j];
        }
      }
    }
  }
  else { // upper_triangle_t
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = ElementType_C{};
        for (size_type k = 0; k < A.extent(1); ++k) {
          ElementType_A aik = i >= k ? A[k,i] : A[i,k];
          C[i,j] += aik * B[k,j];
        }
      }
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void symmetric_matrix_product(
  ExecutionPolicy&& exec,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_sym_matrix_left_product_avail<
    decltype(impl::map_execpolicy_with_check(exec)),
    decltype(A), Triangle, decltype(B), decltype(C)>::value;

  if constexpr (use_custom) {
    symmetric_matrix_left_product(impl::map_execpolicy_with_check(exec), A, t, B, C);
  } else {
    symmetric_matrix_product(impl::inline_exec_t{}, A, t, B, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void symmetric_matrix_product(
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  symmetric_matrix_product(impl::default_exec_t{}, A, t, B, C);
}


// Overwriting symmetric matrix-matrix right product

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void symmetric_matrix_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle /* t */,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_C>;

  if constexpr (std::is_same_v<Triangle, lower_triangle_t>) {
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = ElementType_C{};
        for (size_type k = 0; k < A.extent(1); ++k) {
          ElementType_A akj = j <= k ? A[k,j] : A[j,k];
          C[i,j] += B[i,k] * akj;
        }
      }
    }
  }
  else { // upper_triangle_t
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = ElementType_C{};
        for (size_type k = 0; k < A.extent(1); ++k) {
          ElementType_A akj = j >= k ? A[k,j] : A[j,k];
          C[i,j] += B[i,k] * akj;
        }
      }
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void symmetric_matrix_product(
  ExecutionPolicy&& exec ,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_sym_matrix_right_product_avail<
    decltype(impl::map_execpolicy_with_check(exec)),
    decltype(A), Triangle, decltype(B), decltype(C)>::value;

  if constexpr(use_custom) {
    symmetric_matrix_right_product(impl::map_execpolicy_with_check(exec), A, t, B, C);
  } else {
    symmetric_matrix_product(impl::inline_exec_t{}, B, A, t, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void symmetric_matrix_product(
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  symmetric_matrix_product(impl::default_exec_t{}, B, A, t, C);
}


// Updating symmetric matrix-matrix left product

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void symmetric_matrix_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle /* t */,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_C>;

  if constexpr (std::is_same_v<Triangle, lower_triangle_t>) {
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = E[i,j];
        for (size_type k = 0; k < A.extent(1); ++k) {
          ElementType_A aik = i <= k ? A[k,i] : A[i,k];
          C[i,j] += aik * B[k,j];
        }
      }
    }
  }
  else { // upper_triangle_t
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = E[i,j];
        for (size_type k = 0; k < A.extent(1); ++k) {
          ElementType_A aik = i >= k ? A[k,i] : A[i,k];
          C[i,j] += aik * B[k,j];
        }
      }
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void symmetric_matrix_product(
  ExecutionPolicy&& exec,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_sym_matrix_left_product_with_update_avail<
    decltype(impl::map_execpolicy_with_check(exec)), decltype(A), Triangle, decltype(B), decltype(E), decltype(C)>::value;

  if constexpr (use_custom) {
    symmetric_matrix_left_product(impl::map_execpolicy_with_check(exec), A, t, B, E, C);
  } else {
    symmetric_matrix_product(impl::inline_exec_t{}, A, t, B, E, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void symmetric_matrix_product(
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t ,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  symmetric_matrix_product(impl::default_exec_t{}, A, t, B, E, C);
}


// Updating symmetric matrix-matrix right product

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void symmetric_matrix_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle /* t */,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_C>;

  if constexpr (std::is_same_v<Triangle, lower_triangle_t>) {
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = E[i,j];
        for (size_type k = 0; k < A.extent(1); ++k) {
          ElementType_A akj = j <= k ? A[k,j] : A[j,k];
          C[i,j] += B[i,k] * akj;
        }
      }
    }
  }
  else { // upper_triangle_t
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = E[i,j];
        for (size_type k = 0; k < A.extent(1); ++k) {
          ElementType_A akj = j >= k ? A[k,j] : A[j,k];
          C[i,j] += B[i,k] * akj;
        }
      }
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void symmetric_matrix_product(
  ExecutionPolicy&& exec ,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_sym_matrix_right_product_with_update_avail<
    decltype(impl::map_execpolicy_with_check(exec)), decltype(A), Triangle, decltype(B), decltype(E), decltype(C)>::value;

  if constexpr (use_custom) {
    symmetric_matrix_right_product(impl::map_execpolicy_with_check(exec), A, t, B, E, C);
  } else {
    symmetric_matrix_product(impl::inline_exec_t{}, B, A, t, E, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void symmetric_matrix_product(
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  symmetric_matrix_product(impl::default_exec_t{}, B, A, t, E, C);
}


// Overwriting Hermitian matrix-matrix left product

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void hermitian_matrix_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle /* t */,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_C>;

  if constexpr (std::is_same_v<Triangle, lower_triangle_t>) {
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = ElementType_C{};
        for (size_type k = 0; k < i; ++k){
          C[i,j] += A[i,k] * B[k,j];
        }
        C[i,j] += impl::real_if_needed(A[i,i]) * B[i,j];
        for (size_type k = i+1; k < A.extent(0); ++k){
          C[i,j] += impl::conj_if_needed(A[k,i]) * B[k,j];
        }
      }
    }
  }
  else { // upper_triangle_t
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = ElementType_C{};
        for (size_type k = 0; k < i; ++k) {
          C[i,j] += impl::conj_if_needed(A[k,i]) * B[k,j];
        }
        C[i,j] += impl::real_if_needed(A[i,i]) * B[i,j];
        for (size_type k = i+1; k < A.extent(1); ++k) {
          C[i,j] += A[i,k] * B[k,j];
        }
      }
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void hermitian_matrix_product(
  ExecutionPolicy&& exec ,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_herm_matrix_left_product_avail<
    decltype(impl::map_execpolicy_with_check(exec)),
    decltype(A), Triangle, decltype(B), decltype(C)>::value;

  if constexpr (use_custom) {
    hermitian_matrix_left_product(impl::map_execpolicy_with_check(exec), A, t, B, C);
  } else {
    hermitian_matrix_product(impl::inline_exec_t{}, A, t, B, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void hermitian_matrix_product(
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t ,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  hermitian_matrix_product(impl::default_exec_t{}, A, t, B, C);
}

// Overwriting Hermitian matrix-matrix right product

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void hermitian_matrix_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle /* t */,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_C>;

  if constexpr (std::is_same_v<Triangle, lower_triangle_t>) {
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = ElementType_C{};
        for (size_type k = 0; k < j; ++k) {
          C[i,j] += B[i,k] * impl::conj_if_needed(A[j,k]);
        }
        C[i,j] += B[i,j] * impl::real_if_needed(A[j,j]);
        for (size_type k = j+1; k < A.extent(1); ++k) {
          C[i,j] += B[i,k] * A[k,j];
        }
      }
    }
  }
  else { // upper_triangle_t
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = ElementType_C{};
        for (size_type k = 0; k < j; ++k) {
          C[i,j] += B[i,k] * A[k,j];
        }
        C[i,j] += B[i,j] * impl::real_if_needed(A[j,j]);
        for (size_type k = j+1; k < A.extent(1); ++k) {
          C[i,j] += B[i,k] * impl::conj_if_needed(A[j,k]);
        }
      }
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void hermitian_matrix_product(
  ExecutionPolicy&& exec ,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_herm_matrix_right_product_avail<
    decltype(impl::map_execpolicy_with_check(exec)),
    decltype(A), Triangle, decltype(B), decltype(C)>::value;

  if constexpr (use_custom) {
    hermitian_matrix_right_product(impl::map_execpolicy_with_check(exec), A, t, B, C);
  } else {
    hermitian_matrix_product(impl::inline_exec_t{}, B, A, t, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void hermitian_matrix_product(
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t ,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  hermitian_matrix_product(impl::default_exec_t{}, B, A, t, C);
}


// Updating Hermitian matrix-matrix left product

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void hermitian_matrix_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle /* t */,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_C>;

  if constexpr (std::is_same_v<Triangle, lower_triangle_t>) {
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = E[i,j];
        for (size_type k = 0; k < i; ++k){
          C[i,j] += A[i,k] * B[k,j];
        }
        C[i,j] += impl::real_if_needed(A[i,i]) * B[i,j];
        for (size_type k = i+1; k < A.extent(0); ++k){
          C[i,j] += impl::conj_if_needed(A[k,i]) * B[k,j];
        }
      }
    }
  }
  else { // upper_triangle_t
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = E[i,j];
        for (size_type k = 0; k < i; ++k) {
          C[i,j] += impl::conj_if_needed(A[k,i]) * B[k,j];
        }
        C[i,j] += impl::real_if_needed(A[i,i]) * B[i,j];
        for (size_type k = i+1; k < A.extent(1); ++k) {
          C[i,j] += A[i,k] * B[k,j];
        }
      }
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void hermitian_matrix_product(
  ExecutionPolicy&& exec ,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_herm_matrix_left_product_with_update_avail<
    decltype(impl::map_execpolicy_with_check(exec)), decltype(A), Triangle, decltype(B), decltype(E), decltype(C)>::value;

  if constexpr (use_custom) {
    hermitian_matrix_left_product(impl::map_execpolicy_with_check(exec), A, t, B, E, C);
  } else {
    hermitian_matrix_product(impl::inline_exec_t{}, A, t, B, E, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void hermitian_matrix_product(
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t ,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  hermitian_matrix_product(impl::default_exec_t{}, A, t, B, E, C);
}


// Updating Hermitian matrix-matrix right product

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void hermitian_matrix_product(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle /* t */,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_C>;

  if constexpr (std::is_same_v<Triangle, lower_triangle_t>) {
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = E[i,j];
        for (size_type k = 0; k < j; ++k) {
          C[i,j] += B[i,k] * impl::conj_if_needed(A[j,k]);
        }
        C[i,j] += B[i,j] * impl::real_if_needed(A[j,j]);
        for (size_type k = j+1; k < A.extent(1); ++k) {
          C[i,j] += B[i,k] * A[k,j];
        }
      }
    }
  }
  else { // upper_triangle_t
    for (size_type j = 0; j < C.extent(1); ++j) {
      for (size_type i = 0; i < C.extent(0); ++i) {
        C[i,j] = E[i,j];
        for (size_type k = 0; k < j; ++k) {
          C[i,j] += B[i,k] * A[k,j];
        }
        C[i,j] += B[i,j] * impl::real_if_needed(A[j,j]);
        for (size_type k = j+1; k < A.extent(1); ++k) {
          C[i,j] += B[i,k] * impl::conj_if_needed(A[j,k]);
        }
      }
    }
  }
}

template<class ExecutionPolicy,
         class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void hermitian_matrix_product(
  ExecutionPolicy&& exec ,
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  constexpr bool use_custom = impl::is_custom_herm_matrix_right_product_with_update_avail<
    decltype(impl::map_execpolicy_with_check(exec)), decltype(A), Triangle, decltype(B), decltype(E), decltype(C)>::value;

  if constexpr (use_custom) {
    hermitian_matrix_right_product(impl::map_execpolicy_with_check(exec), A, t, B, E, C);
  } else {
    hermitian_matrix_product(impl::inline_exec_t{}, B, A, t, E, C);
  }
}

template<class ElementType_A,
         class IndexType_A, ::std::size_t numRows_A, ::std::size_t numCols_A,
         class Layout_A,
         class Accessor_A,
         class Triangle,
         class ElementType_B,
         class IndexType_B, ::std::size_t numRows_B, ::std::size_t numCols_B,
         class Layout_B,
         class Accessor_B,
         class ElementType_E,
         class IndexType_E, ::std::size_t numRows_E, ::std::size_t numCols_E,
         class Layout_E,
         class Accessor_E,
         class ElementType_C,
         class IndexType_C, ::std::size_t numRows_C, ::std::size_t numCols_C,
         class Layout_C,
         class Accessor_C>
void hermitian_matrix_product(
  mdspan<ElementType_B, extents<IndexType_B, numRows_B, numCols_B>, Layout_B, Accessor_B> B,
  mdspan<ElementType_A, extents<IndexType_A, numRows_A, numCols_A>, Layout_A, Accessor_A> A,
  Triangle t ,
  mdspan<ElementType_E, extents<IndexType_E, numRows_E, numCols_E>, Layout_E, Accessor_E> E,
  mdspan<ElementType_C, extents<IndexType_C, numRows_C, numCols_C>, Layout_C, Accessor_C> C)
{
  hermitian_matrix_product(impl::default_exec_t{}, B, A, t, E, C);
}

// (was: namespace impl {)
template <class Exec, class A_t, class B_t, class C_t>
  requires (
    std::is_void_v<
      decltype(
        matrix_product(
          std::declval<Exec>(),
          std::declval<A_t>(),
          std::declval<B_t>(),
          std::declval<C_t>()))
      >
    && ! std::is_same_v< // see #218
      decltype(
        ::stdblas::linalg::impl::matrix_product(
          std::declval<Exec>(),
          std::declval<A_t>(),
          std::declval<B_t>(),
          std::declval<C_t>())),
      decltype(
        matrix_product(
          std::declval<Exec>(),
          std::declval<A_t>(),
          std::declval<B_t>(),
          std::declval<C_t>()))
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_matrix_product_avail<
  Exec, A_t, B_t, C_t
>
  : std::true_type{};
// (was: end of namespace impl)

} // namespace impl

} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif //LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS3_MATRIX_PRODUCT_HPP_
