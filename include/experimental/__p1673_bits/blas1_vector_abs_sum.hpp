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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS1_VECTOR_ABS_SUM_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS1_VECTOR_ABS_SUM_HPP_

#include <cstdlib>
#include <cmath>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {
namespace impl {


namespace
{
template <class Exec, class v_t, class Scalar>
struct is_custom_vector_abs_sum_avail : std::false_type {};

template <class Exec, class v_t, class Scalar>
  requires (
    std::is_same_v<
      decltype(vector_abs_sum(std::declval<Exec>(),
			      std::declval<v_t>(),
			      std::declval<Scalar>())
	       ),
      Scalar
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_vector_abs_sum_avail<
  Exec, v_t, Scalar
>
  : std::true_type{};

} // end anonymous namespace

template<class ElementType,
         class IndexType, ::std::size_t ext0,
         class Layout,
         class Accessor,
         class Scalar>
Scalar vector_abs_sum(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType, extents<IndexType, ext0>, Layout, Accessor> v,
  Scalar init)
{
  // [linalg.algs.blas1.asum]: GENERALIZED_SUM(plus<>(), init, terms...),
  // with the partial sums in the type plus<> gives them.
  using value_type = typename decltype(v)::value_type;
  const IndexType n = v.extent(0);
  if (n == 0) {
    return init;
  }
  auto term = [&](IndexType i) {
    if constexpr (std::is_arithmetic_v<value_type>) {
      return impl::abs_if_needed(impl::widen<Scalar, value_type>(v[i]));
    } else {
      // One access per element.
      // (The element is bound first: widen may return it by reference.)
      auto&& e = v[i];
      auto&& v_i = impl::widen<Scalar, value_type>(static_cast<decltype(e)&&>(e));
      using R = decltype(v_i);
      return impl::abs_if_needed(impl::real_if_needed(static_cast<R&&>(v_i))) +
             impl::abs_if_needed(impl::imag_if_needed(static_cast<R&&>(v_i)));
    }
  };
  if constexpr (requires { { init + term(0) } -> impl::promotes_from<Scalar>; }) {
    // plus<> promotes: keep the partial sums in the promoted type.
    auto sum = init + term(0);
    for (IndexType i = 1; i < n; ++i) {
      sum += term(i);
    }
    return static_cast<Scalar>(std::move(sum));
  }
  else {
    for (IndexType i = 0; i < n; ++i) {
      init += term(i);
    }
    return init;
  }
}

template<class ExecutionPolicy,
         class ElementType,
         class IndexType, ::std::size_t ext0,
         class Layout,
         class Accessor,
         class Scalar>
Scalar vector_abs_sum(
  ExecutionPolicy&& exec,
  mdspan<ElementType, extents<IndexType, ext0>, Layout, Accessor> v,
  Scalar init)
{
  constexpr bool use_custom = is_custom_vector_abs_sum_avail<
    decltype(impl::map_execpolicy_with_check(exec)), decltype(v), Scalar
    >::value;

  if constexpr (use_custom) {
    return vector_abs_sum(impl::map_execpolicy_with_check(exec), v, init);
  }
  else {
    return vector_abs_sum(impl::inline_exec_t{}, v, init);
  }
}

template<class ElementType,
         class IndexType, ::std::size_t ext0,
         class Layout,
         class Accessor,
         class Scalar>
Scalar vector_abs_sum(
  mdspan<ElementType, extents<IndexType, ext0>, Layout, Accessor> v,
  Scalar init)
{
  return vector_abs_sum(impl::default_exec_t{}, v, init);
}

// [linalg.algs.blas1.asum]: without init, T is InVec::value_type.
template<class ElementType,
         class IndexType, ::std::size_t ext0,
         class Layout,
         class Accessor>
auto vector_abs_sum(
  mdspan<ElementType, extents<IndexType, ext0>, Layout, Accessor> x)
{
  using T = typename decltype(x)::value_type;
  return vector_abs_sum(x, T{});
}

template<class ExecutionPolicy,
         class ElementType,
         class IndexType, ::std::size_t ext0,
         class Layout,
         class Accessor>
  requires (impl::is_linalg_execution_policy_v<ExecutionPolicy>)
auto vector_abs_sum(
  ExecutionPolicy&& exec,
  mdspan<ElementType, extents<IndexType, ext0>, Layout, Accessor> x)
{
  using T = typename decltype(x)::value_type;
  return vector_abs_sum(std::forward<ExecutionPolicy>(exec), x, T{});
}

} // namespace impl

} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif //LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS1_VECTOR_ABS_SUM_HPP_
