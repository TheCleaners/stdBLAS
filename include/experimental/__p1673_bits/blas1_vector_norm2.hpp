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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS1_VECTOR_NORM2_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS1_VECTOR_NORM2_HPP_

#include "abs_if_needed.hpp"
#include "blas1_vector_sum_of_squares.hpp"
#include <cmath>
#include <cstdlib>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {
namespace impl {


namespace
{
template <class Exec, class x_t, class Scalar>
struct is_custom_vector_two_norm_avail : std::false_type {};

template <class Exec, class x_t, class Scalar>
  requires (
    std::is_same_v<
      decltype(
	       vector_two_norm(std::declval<Exec>(),
			    std::declval<x_t>(),
			    std::declval<Scalar>())
	       ),
      Scalar
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_vector_two_norm_avail<
  Exec, x_t, Scalar
>
  : std::true_type{};
} // end anonymous namespace

template<class ElementType,
         class IndexType, ::std::size_t ext0,
         class Layout,
         class Accessor,
         class Scalar>
Scalar vector_two_norm(
  impl::inline_exec_t&& exec,
  mdspan<ElementType, extents<IndexType, ext0>, Layout, Accessor> x,
  Scalar init)
{
  // [linalg.algs.blas1.nrm2]: the square root of the sum of the square
  // of init and the squares of the absolute values of the elements of x.
  (void) exec;
  using X = decltype(x);
  return impl::square_sum_norm<Scalar, typename X::value_type, typename X::reference>(
    init, [&](auto&& f) {
      for (IndexType i = 0; i < x.extent(0); ++i) {
        f(x[i]);
      }
    });
}

template<class ExecutionPolicy,
         class ElementType,
         class IndexType, ::std::size_t ext0,
         class Layout,
         class Accessor,
         class Scalar>
Scalar vector_two_norm(
  ExecutionPolicy&& exec,
  mdspan<ElementType, extents<IndexType, ext0>, Layout, Accessor> x,
  Scalar init)
{
  constexpr bool use_custom = is_custom_vector_two_norm_avail<
    decltype(impl::map_execpolicy_with_check(exec)), decltype(x), Scalar
    >::value;

  if constexpr (use_custom) {
    return vector_two_norm(impl::map_execpolicy_with_check(exec), x, init);
  }
  else {
    return vector_two_norm(impl::inline_exec_t{}, x, init);
  }
}

template<class ElementType,
         class IndexType, ::std::size_t ext0,
         class Layout,
         class Accessor,
         class Scalar>
Scalar vector_two_norm(
  mdspan<ElementType, extents<IndexType, ext0>, Layout, Accessor> x,
  Scalar init)
{
  return vector_two_norm(impl::default_exec_t{}, x, init);
}


namespace vector_two_norm_detail {
  using std::abs;

  // The point of this is to do correct ADL for abs,
  // without exposing "using std::abs" in the outer namespace.
  template<
    class ElementType,
    class IndexType, ::std::size_t ext0,
    class Layout,
    class Accessor>
  auto vector_two_norm_return_type_deducer(
    mdspan<ElementType, extents<IndexType, ext0>, Layout, Accessor> x)
  -> decltype(std::declval<impl::abs_t<typename decltype(x)::value_type>>() *
              std::declval<impl::abs_t<typename decltype(x)::value_type>>());
} // namespace vector_two_norm_detail

template<class ElementType,
         class IndexType, ::std::size_t ext0,
         class Layout,
         class Accessor>
auto vector_two_norm(
  mdspan<ElementType, extents<IndexType, ext0>, Layout, Accessor> x)
-> decltype(vector_two_norm_detail::vector_two_norm_return_type_deducer(x))
{
  using return_t = decltype(vector_two_norm_detail::vector_two_norm_return_type_deducer(x));
  return vector_two_norm(x, return_t{});
}

template<class ExecutionPolicy,
         class ElementType,
         class IndexType, ::std::size_t ext0,
         class Layout,
         class Accessor>
auto vector_two_norm(
  ExecutionPolicy&& exec,
  mdspan<ElementType, extents<IndexType, ext0>, Layout, Accessor> x)
-> decltype(vector_two_norm_detail::vector_two_norm_return_type_deducer(x))
{
  using return_t = decltype(vector_two_norm_detail::vector_two_norm_return_type_deducer(x));
  return vector_two_norm(exec, x, return_t{});
}

} // namespace impl

} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif //LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS1_VECTOR_NORM2_HPP_
