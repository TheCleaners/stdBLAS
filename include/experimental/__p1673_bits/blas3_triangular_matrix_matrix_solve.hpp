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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS3_TRIANGULAR_MATRIX_MATRIX_SOLVE_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS3_TRIANGULAR_MATRIX_MATRIX_SOLVE_HPP_

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {
namespace impl {


namespace {

template<
  P1673_MATRIX_TEMPLATE_PARAMETERS( A ),
  class DiagonalStorage,
  P1673_MATRIX_TEMPLATE_PARAMETERS( B ),
  P1673_MATRIX_TEMPLATE_PARAMETERS( X ),
  class BinaryDivideOp
>
void trsm_upper_triangular_left_side(
  P1673_MATRIX_PARAMETER( A ),
  DiagonalStorage /* d */,
  P1673_MATRIX_PARAMETER( B ),
  P1673_MATRIX_PARAMETER( X ),
  BinaryDivideOp divide)
{
  constexpr bool explicit_diagonal =
    std::is_same_v<DiagonalStorage, explicit_diagonal_t>;
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_X>;

  const size_type A_num_rows = A.extent(0);
  const size_type B_num_cols = B.extent(1);

  for (size_type k = 0; k < B_num_cols; ++k) {
    // One advantage of using signed index types is that you can write
    // descending loops with zero-based indices.
    // (AMK 6/8/21) i can't be a nonnegative type because the loop would be infinite
    for (ptrdiff_t i = A_num_rows - 1; i >= 0; --i) {
      // TODO this would be a great opportunity for an implementer to
      // add value, by accumulating in extended precision (or at least
      // in a type with the max precision of X and B).
      using sum_type = decltype (B[i,k] - A[0,0] * X[0,0]);
      //using sum_type = typename out_object_t::element_type;
      sum_type t (B[i,k]);
      for (size_type j = i + 1; j < A_num_rows; ++j) {
        t = t - A[i,j] * X[j,k];
      }
      if constexpr (explicit_diagonal) {
        X[i,k] = divide(t, A[i,i]);
      }
      else {
        X[i,k] = t;
      }
    }
  }
}

template<
  P1673_MATRIX_TEMPLATE_PARAMETERS( A ),
  class DiagonalStorage,
  P1673_MATRIX_TEMPLATE_PARAMETERS( B ),
  P1673_MATRIX_TEMPLATE_PARAMETERS( X ),
  class BinaryDivideOp
>
void trsm_lower_triangular_left_side(
  P1673_MATRIX_PARAMETER( A ),
  DiagonalStorage /* d */,
  P1673_MATRIX_PARAMETER( B ),
  P1673_MATRIX_PARAMETER( X ),
  BinaryDivideOp divide)
{
  constexpr bool explicit_diagonal =
    std::is_same_v<DiagonalStorage, explicit_diagonal_t>;
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_X>;

  const size_type A_num_rows = A.extent(0);
  const size_type B_num_cols = B.extent(1);

  for (size_type k = 0; k < B_num_cols; ++k) {
    for (size_type i = 0; i < A_num_rows; ++i) {
      // TODO this would be a great opportunity for an implementer to
      // add value, by accumulating in extended precision (or at least
      // in a type with the max precision of X and B).
      ElementType_X t (B[i,k]);
      for (size_type j = 0; j < i; ++j) {
        t = t - A[i,j] * X[j,k];
      }
      if constexpr (explicit_diagonal) {
        X[i,k] = divide(t, A[i,i]);
      }
      else {
        X[i,k] = t;
      }
    }
  }
}

template<
  P1673_MATRIX_TEMPLATE_PARAMETERS( A ),
  class DiagonalStorage,
  P1673_MATRIX_TEMPLATE_PARAMETERS( B ),
  P1673_MATRIX_TEMPLATE_PARAMETERS( X ),
  class BinaryDivideOp
>
void trsm_upper_triangular_right_side(
  P1673_MATRIX_PARAMETER( A ),
  DiagonalStorage /* d */,
  P1673_MATRIX_PARAMETER( B ),
  P1673_MATRIX_PARAMETER( X ),
  BinaryDivideOp divide)
{
  constexpr bool explicit_diagonal =
    std::is_same_v<DiagonalStorage, explicit_diagonal_t>;
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_X>;

  const size_type B_num_rows = B.extent(0);
  const size_type A_num_cols = A.extent(1);

  for (size_type i = 0; i < B_num_rows; ++i) {
    for (size_type j = 0; j < A_num_cols; ++j) {
      using sum_type = decltype (B[i,j] - A[0,0] * X[0,0]);
      sum_type t (B[i,j]);
      for (size_type k = 0; k < j; ++k) {
        t = t - X[i,k] * A[k,j];
      }
      if constexpr (explicit_diagonal) {
        X[i,j] = divide(t, A[j,j]);
      }
      else {
        X[i,j] = t;
      }
    }
  }
}

template<
  P1673_MATRIX_TEMPLATE_PARAMETERS( A ),
  class DiagonalStorage,
  P1673_MATRIX_TEMPLATE_PARAMETERS( B ),
  P1673_MATRIX_TEMPLATE_PARAMETERS( X ),
  class BinaryDivideOp
>
void trsm_lower_triangular_right_side(
  P1673_MATRIX_PARAMETER( A ),
  DiagonalStorage /* d */,
  P1673_MATRIX_PARAMETER( B ),
  P1673_MATRIX_PARAMETER( X ),
  BinaryDivideOp divide)
{
  constexpr bool explicit_diagonal =
    std::is_same_v<DiagonalStorage, explicit_diagonal_t>;
  using size_type = ::std::common_type_t<IndexType_A, IndexType_B, IndexType_X>;
  using signed_index_type = ::std::make_signed_t<size_type>;

  const size_type B_num_rows = B.extent(0);
  const size_type A_num_rows = A.extent(0);
  const signed_index_type A_num_cols = A.extent(1);

  for (size_type i = 0; i < B_num_rows; ++i) {
    for (signed_index_type j = A_num_cols - 1; j >= 0; --j) {
      using sum_type = decltype (B[i,j] - A[0,0] * X[0,0]);
      sum_type t (B[i,j]);
      for (size_type k = j + 1; k < A_num_rows; ++k) {
        t = t - X[i,k] * A[k,j];
      }
      if constexpr (explicit_diagonal) {
        X[i,j] = divide(t, A[j,j]);
      }
      else {
        X[i,j] = t;
      }
    }
  }
}

template <class Exec, class A_t, class Tri_t, class D_t, class B_t, class X_t>
struct is_custom_tri_matrix_matrix_left_solve_avail : std::false_type {};

template <class Exec, class A_t, class Tri_t, class D_t, class B_t, class X_t>
  requires (
    std::is_void_v<
      decltype(triangular_matrix_matrix_left_solve
	       (std::declval<Exec>(),
		std::declval<A_t>(),
		std::declval<Tri_t>(),
		std::declval<D_t>(),
		std::declval<B_t>(),
		std::declval<X_t>()
		)
	       )
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_tri_matrix_matrix_left_solve_avail<
  Exec, A_t, Tri_t, D_t, B_t, X_t
>
  : std::true_type{};

template <class Exec, class A_t, class Tri_t, class D_t, class B_t, class X_t>
struct is_custom_tri_matrix_matrix_right_solve_avail : std::false_type {};

template <class Exec, class A_t, class Tri_t, class D_t, class B_t, class X_t>
  requires (
    std::is_void_v<
      decltype(triangular_matrix_matrix_right_solve
	       (std::declval<Exec>(),
		std::declval<A_t>(),
		std::declval<Tri_t>(),
		std::declval<D_t>(),
		std::declval<B_t>(),
		std::declval<X_t>()
		)
	       )
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_tri_matrix_matrix_right_solve_avail<
  Exec, A_t, Tri_t, D_t, B_t, X_t
>
  : std::true_type{};


} // end anonymous namespace

// triangular_matrix_matrix_left_solve

template<
  P1673_MATRIX_TEMPLATE_PARAMETERS( A ),
  class Triangle,
  class DiagonalStorage,
  P1673_MATRIX_TEMPLATE_PARAMETERS( B ),
  P1673_MATRIX_TEMPLATE_PARAMETERS( X ),
  class BinaryDivideOp
>
void triangular_matrix_matrix_left_solve(
  impl::inline_exec_t&& /* exec */,
  P1673_MATRIX_PARAMETER( A ),
  Triangle /* t */,
  DiagonalStorage d,
  P1673_MATRIX_PARAMETER( B ),
  P1673_MATRIX_PARAMETER( X ),
  BinaryDivideOp divide)
{
  if constexpr (std::is_same_v<Triangle, lower_triangle_t>) {
    trsm_lower_triangular_left_side (A, d, B, X, divide);
  }
  else {
    trsm_upper_triangular_left_side (A, d, B, X, divide);
  }
}

template<
  P1673_MATRIX_TEMPLATE_PARAMETERS( A ),
  class Triangle,
  class DiagonalStorage,
  P1673_MATRIX_TEMPLATE_PARAMETERS( B ),
  P1673_MATRIX_TEMPLATE_PARAMETERS( X )
>
void triangular_matrix_matrix_left_solve(
  impl::inline_exec_t&& exec,
  P1673_MATRIX_PARAMETER( A ),
  Triangle t,
  DiagonalStorage d,
  P1673_MATRIX_PARAMETER( B ),
  P1673_MATRIX_PARAMETER( X ))
{
  triangular_matrix_matrix_left_solve(std::move(exec), A, t, d, B, X,
    [](const auto& x, const auto& y) { return x / y; });
}

template<
  class ExecutionPolicy,
  P1673_MATRIX_TEMPLATE_PARAMETERS( A ),
  class Triangle,
  class DiagonalStorage,
  P1673_MATRIX_TEMPLATE_PARAMETERS( B ),
  P1673_MATRIX_TEMPLATE_PARAMETERS( X )
>
void triangular_matrix_matrix_left_solve(
  ExecutionPolicy&& exec,
  P1673_MATRIX_PARAMETER( A ),
  Triangle t,
  DiagonalStorage d,
  P1673_MATRIX_PARAMETER( B ),
  P1673_MATRIX_PARAMETER( X ))
{
  constexpr bool use_custom = is_custom_tri_matrix_matrix_left_solve_avail<
    decltype(impl::map_execpolicy_with_check(exec)),
    decltype(A), Triangle, DiagonalStorage, decltype(B), decltype(X)>::value;

  if constexpr (use_custom) {
    triangular_matrix_matrix_left_solve(impl::map_execpolicy_with_check(exec), A, t, d, B, X);
  } else {
    triangular_matrix_matrix_left_solve(impl::inline_exec_t{}, A, t, d, B, X);
  }
}

template<
  P1673_MATRIX_TEMPLATE_PARAMETERS( A ),
  class Triangle,
  class DiagonalStorage,
  P1673_MATRIX_TEMPLATE_PARAMETERS( B ),
  P1673_MATRIX_TEMPLATE_PARAMETERS( X )
>
void triangular_matrix_matrix_left_solve(
  P1673_MATRIX_PARAMETER( A ),
  Triangle t,
  DiagonalStorage d,
  P1673_MATRIX_PARAMETER( B ),
  P1673_MATRIX_PARAMETER( X ))
{
  triangular_matrix_matrix_left_solve(impl::default_exec_t{}, A, t, d, B, X);
}

// triangular_matrix_matrix_right_solve

template<
  P1673_MATRIX_TEMPLATE_PARAMETERS( A ),
  class Triangle,
  class DiagonalStorage,
  P1673_MATRIX_TEMPLATE_PARAMETERS( B ),
  P1673_MATRIX_TEMPLATE_PARAMETERS( X ),
  class BinaryDivideOp
>
void triangular_matrix_matrix_right_solve(
  impl::inline_exec_t&& /* exec */,
  P1673_MATRIX_PARAMETER( A ),
  Triangle /* t */,
  DiagonalStorage d,
  P1673_MATRIX_PARAMETER( B ),
  P1673_MATRIX_PARAMETER( X ),
  BinaryDivideOp divide)
{
  if constexpr (std::is_same_v<Triangle, lower_triangle_t>) {
    trsm_lower_triangular_right_side (A, d, B, X, divide);
  }
  else {
    trsm_upper_triangular_right_side (A, d, B, X, divide);
  }
}

template<
  P1673_MATRIX_TEMPLATE_PARAMETERS( A ),
  class Triangle,
  class DiagonalStorage,
  P1673_MATRIX_TEMPLATE_PARAMETERS( B ),
  P1673_MATRIX_TEMPLATE_PARAMETERS( X )
>
void triangular_matrix_matrix_right_solve(
  impl::inline_exec_t&& exec,
  P1673_MATRIX_PARAMETER( A ),
  Triangle t,
  DiagonalStorage d,
  P1673_MATRIX_PARAMETER( B ),
  P1673_MATRIX_PARAMETER( X ))
{
  triangular_matrix_matrix_right_solve(std::move(exec), A, t, d, B, X,
    [](const auto& x, const auto& y) { return x / y; });
}

template<
  class ExecutionPolicy,
  P1673_MATRIX_TEMPLATE_PARAMETERS( A ),
  class Triangle,
  class DiagonalStorage,
  P1673_MATRIX_TEMPLATE_PARAMETERS( B ),
  P1673_MATRIX_TEMPLATE_PARAMETERS( X )
>
void triangular_matrix_matrix_right_solve(
  ExecutionPolicy&& exec,
  P1673_MATRIX_PARAMETER( A ),
  Triangle t,
  DiagonalStorage d,
  P1673_MATRIX_PARAMETER( B ),
  P1673_MATRIX_PARAMETER( X ))
{
  constexpr bool use_custom = is_custom_tri_matrix_matrix_right_solve_avail<
    decltype(impl::map_execpolicy_with_check(exec)),
    decltype(A), Triangle, DiagonalStorage, decltype(B), decltype(X)>::value;

  if constexpr (use_custom) {
    triangular_matrix_matrix_right_solve(impl::map_execpolicy_with_check(exec), A, t, d, B, X);
  } else {
    triangular_matrix_matrix_right_solve(impl::inline_exec_t{}, A, t, d, B, X);
  }
}

template<
  P1673_MATRIX_TEMPLATE_PARAMETERS( A ),
  class Triangle,
  class DiagonalStorage,
  P1673_MATRIX_TEMPLATE_PARAMETERS( B ),
  P1673_MATRIX_TEMPLATE_PARAMETERS( X )
>
void triangular_matrix_matrix_right_solve(
  P1673_MATRIX_PARAMETER( A ),
  Triangle t,
  DiagonalStorage d,
  P1673_MATRIX_PARAMETER( B ),
  P1673_MATRIX_PARAMETER( X ))
{
  triangular_matrix_matrix_right_solve(impl::default_exec_t{}, A, t, d, B, X);
}


// triangular_matrix_matrix_left_solve: forms taking a BinaryDivideOp, and in-place forms in which B is
// overwritten with the solution X. The kernels read B[i,j] before they
// write X[i,j], and only use elements of X that are final, so X may alias B.

template<class ExecutionPolicy,
         class ElementType_A, class Extents_A, class Layout_A, class Accessor_A,
         class Triangle, class DiagonalStorage,
         class ElementType_B, class Extents_B, class Layout_B, class Accessor_B,
         class ElementType_X, class Extents_X, class Layout_X, class Accessor_X,
         class BinaryDivideOp>
  requires (impl::is_linalg_execution_policy_v<ExecutionPolicy>
            && ! impl::is_inline_exec_v<ExecutionPolicy>)
void triangular_matrix_matrix_left_solve(
  ExecutionPolicy&& /* exec */,
  mdspan<ElementType_A, Extents_A, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, Extents_B, Layout_B, Accessor_B> B,
  mdspan<ElementType_X, Extents_X, Layout_X, Accessor_X> X,
  BinaryDivideOp divide)
{
  triangular_matrix_matrix_left_solve(impl::inline_exec_t{}, A, t, d, B, X, divide);
}

template<class ElementType_A, class Extents_A, class Layout_A, class Accessor_A,
         class Triangle, class DiagonalStorage,
         class ElementType_B, class Extents_B, class Layout_B, class Accessor_B,
         class ElementType_X, class Extents_X, class Layout_X, class Accessor_X,
         class BinaryDivideOp>
void triangular_matrix_matrix_left_solve(
  mdspan<ElementType_A, Extents_A, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, Extents_B, Layout_B, Accessor_B> B,
  mdspan<ElementType_X, Extents_X, Layout_X, Accessor_X> X,
  BinaryDivideOp divide)
{
  triangular_matrix_matrix_left_solve(impl::inline_exec_t{}, A, t, d, B, X, divide);
}

template<class ExecutionPolicy,
         class ElementType_A, class Extents_A, class Layout_A, class Accessor_A,
         class Triangle, class DiagonalStorage,
         class ElementType_B, class Extents_B, class Layout_B, class Accessor_B,
         class BinaryDivideOp>
  requires (impl::is_linalg_execution_policy_v<ExecutionPolicy>
            && ! impl::is_mdspan_v<BinaryDivideOp>)
void triangular_matrix_matrix_left_solve(
  ExecutionPolicy&& exec,
  mdspan<ElementType_A, Extents_A, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, Extents_B, Layout_B, Accessor_B> B,
  BinaryDivideOp divide)
{
  triangular_matrix_matrix_left_solve(std::forward<ExecutionPolicy>(exec), A, t, d, B, B, divide);
}

template<class ExecutionPolicy,
         class ElementType_A, class Extents_A, class Layout_A, class Accessor_A,
         class Triangle, class DiagonalStorage,
         class ElementType_B, class Extents_B, class Layout_B, class Accessor_B>
  requires (impl::is_linalg_execution_policy_v<ExecutionPolicy>)
void triangular_matrix_matrix_left_solve(
  ExecutionPolicy&& exec,
  mdspan<ElementType_A, Extents_A, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, Extents_B, Layout_B, Accessor_B> B)
{
  triangular_matrix_matrix_left_solve(std::forward<ExecutionPolicy>(exec), A, t, d, B, B);
}

template<class ElementType_A, class Extents_A, class Layout_A, class Accessor_A,
         class Triangle, class DiagonalStorage,
         class ElementType_B, class Extents_B, class Layout_B, class Accessor_B,
         class BinaryDivideOp>
  requires (! impl::is_mdspan_v<BinaryDivideOp>)
void triangular_matrix_matrix_left_solve(
  mdspan<ElementType_A, Extents_A, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, Extents_B, Layout_B, Accessor_B> B,
  BinaryDivideOp divide)
{
  triangular_matrix_matrix_left_solve(A, t, d, B, B, divide);
}

template<class ElementType_A, class Extents_A, class Layout_A, class Accessor_A,
         class Triangle, class DiagonalStorage,
         class ElementType_B, class Extents_B, class Layout_B, class Accessor_B>
void triangular_matrix_matrix_left_solve(
  mdspan<ElementType_A, Extents_A, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, Extents_B, Layout_B, Accessor_B> B)
{
  triangular_matrix_matrix_left_solve(A, t, d, B, B);
}

// triangular_matrix_matrix_right_solve: forms taking a BinaryDivideOp, and in-place forms in which B is
// overwritten with the solution X. The kernels read B[i,j] before they
// write X[i,j], and only use elements of X that are final, so X may alias B.

template<class ExecutionPolicy,
         class ElementType_A, class Extents_A, class Layout_A, class Accessor_A,
         class Triangle, class DiagonalStorage,
         class ElementType_B, class Extents_B, class Layout_B, class Accessor_B,
         class ElementType_X, class Extents_X, class Layout_X, class Accessor_X,
         class BinaryDivideOp>
  requires (impl::is_linalg_execution_policy_v<ExecutionPolicy>
            && ! impl::is_inline_exec_v<ExecutionPolicy>)
void triangular_matrix_matrix_right_solve(
  ExecutionPolicy&& /* exec */,
  mdspan<ElementType_A, Extents_A, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, Extents_B, Layout_B, Accessor_B> B,
  mdspan<ElementType_X, Extents_X, Layout_X, Accessor_X> X,
  BinaryDivideOp divide)
{
  triangular_matrix_matrix_right_solve(impl::inline_exec_t{}, A, t, d, B, X, divide);
}

template<class ElementType_A, class Extents_A, class Layout_A, class Accessor_A,
         class Triangle, class DiagonalStorage,
         class ElementType_B, class Extents_B, class Layout_B, class Accessor_B,
         class ElementType_X, class Extents_X, class Layout_X, class Accessor_X,
         class BinaryDivideOp>
void triangular_matrix_matrix_right_solve(
  mdspan<ElementType_A, Extents_A, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, Extents_B, Layout_B, Accessor_B> B,
  mdspan<ElementType_X, Extents_X, Layout_X, Accessor_X> X,
  BinaryDivideOp divide)
{
  triangular_matrix_matrix_right_solve(impl::inline_exec_t{}, A, t, d, B, X, divide);
}

template<class ExecutionPolicy,
         class ElementType_A, class Extents_A, class Layout_A, class Accessor_A,
         class Triangle, class DiagonalStorage,
         class ElementType_B, class Extents_B, class Layout_B, class Accessor_B,
         class BinaryDivideOp>
  requires (impl::is_linalg_execution_policy_v<ExecutionPolicy>
            && ! impl::is_mdspan_v<BinaryDivideOp>)
void triangular_matrix_matrix_right_solve(
  ExecutionPolicy&& exec,
  mdspan<ElementType_A, Extents_A, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, Extents_B, Layout_B, Accessor_B> B,
  BinaryDivideOp divide)
{
  triangular_matrix_matrix_right_solve(std::forward<ExecutionPolicy>(exec), A, t, d, B, B, divide);
}

template<class ExecutionPolicy,
         class ElementType_A, class Extents_A, class Layout_A, class Accessor_A,
         class Triangle, class DiagonalStorage,
         class ElementType_B, class Extents_B, class Layout_B, class Accessor_B>
  requires (impl::is_linalg_execution_policy_v<ExecutionPolicy>)
void triangular_matrix_matrix_right_solve(
  ExecutionPolicy&& exec,
  mdspan<ElementType_A, Extents_A, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, Extents_B, Layout_B, Accessor_B> B)
{
  triangular_matrix_matrix_right_solve(std::forward<ExecutionPolicy>(exec), A, t, d, B, B);
}

template<class ElementType_A, class Extents_A, class Layout_A, class Accessor_A,
         class Triangle, class DiagonalStorage,
         class ElementType_B, class Extents_B, class Layout_B, class Accessor_B,
         class BinaryDivideOp>
  requires (! impl::is_mdspan_v<BinaryDivideOp>)
void triangular_matrix_matrix_right_solve(
  mdspan<ElementType_A, Extents_A, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, Extents_B, Layout_B, Accessor_B> B,
  BinaryDivideOp divide)
{
  triangular_matrix_matrix_right_solve(A, t, d, B, B, divide);
}

template<class ElementType_A, class Extents_A, class Layout_A, class Accessor_A,
         class Triangle, class DiagonalStorage,
         class ElementType_B, class Extents_B, class Layout_B, class Accessor_B>
void triangular_matrix_matrix_right_solve(
  mdspan<ElementType_A, Extents_A, Layout_A, Accessor_A> A,
  Triangle t,
  DiagonalStorage d,
  mdspan<ElementType_B, Extents_B, Layout_B, Accessor_B> B)
{
  triangular_matrix_matrix_right_solve(A, t, d, B, B);
}

} // namespace impl

} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif //LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS3_TRIANGULAR_MATRIX_MATRIX_SOLVE_HPP_
