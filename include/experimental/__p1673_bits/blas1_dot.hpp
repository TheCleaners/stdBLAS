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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS1_DOT_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS1_DOT_HPP_

#include <type_traits>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {
namespace impl {


// begin anonymous namespace
namespace {

template <class Exec, class v1_t, class v2_t, class Scalar>
struct is_custom_dot_avail : std::false_type {};

template <class Exec, class v1_t, class v2_t, class Scalar>
  requires (
    std::is_same_v<
      decltype(dot
	       (std::declval<Exec>(),
		std::declval<v1_t>(),
		std::declval<v2_t>(),
		std::declval<Scalar>()
		)
	       ),
      Scalar
      >
    && ! impl::is_inline_exec_v<Exec>
  )
struct is_custom_dot_avail<
  Exec, v1_t, v2_t, Scalar
>
  : std::true_type {};

} // end anonymous namespace


template<class ElementType1,
	 class IndexType1,
         ::std::size_t ext1,
         class Layout1,
         class Accessor1,
         class ElementType2,
	 class IndexType2,	 
         ::std::size_t ext2,
         class Layout2,
         class Accessor2,
         class Scalar>
Scalar dot(
  impl::inline_exec_t&& /* exec */,
  mdspan<ElementType1, extents<IndexType1, ext1>, Layout1, Accessor1> v1,
  mdspan<ElementType2, extents<IndexType2, ext2>, Layout2, Accessor2> v2,
  Scalar init)
{
  static_assert(v1.static_extent(0) == dynamic_extent ||
                v2.static_extent(0) == dynamic_extent ||
                v1.static_extent(0) == v2.static_extent(0));

  // [linalg.algs.blas1.dot]: GENERALIZED_SUM(plus<>(), init, v1[0]*v2[0], ...).
  // The partial sums have the type plus<> gives them (an int init with
  // double terms sums in double); only the result is converted to
  // Scalar. Each term is used in the full-expression that forms it,
  // since it may refer to the proxy references it was computed from.
  using size_type = std::common_type_t<IndexType1, IndexType2>;
  const size_type n = v1.extent(0);
  if (n == 0) {
    return init;
  }
  using V1 = typename decltype(v1)::value_type;
  using V2 = typename decltype(v2)::value_type;
  if constexpr (impl::widens_v<Scalar, V1> && impl::widens_v<Scalar, V2> &&
                (! std::is_floating_point_v<Scalar> ||
                 (std::is_floating_point_v<V1> && std::is_floating_point_v<V2>))) {
    // All floating-point or complex (the Remarks): each term and the sum
    // are formed in the most precise of the three types.
    using W1 = impl::widened_t<Scalar, V1>;
    using W2 = impl::widened_t<Scalar, V2>;
    using sum_type = decltype(std::declval<impl::widened_t<V1, Scalar>>() +
                              std::declval<W1>() * std::declval<W2>());
    sum_type sum(init);
    for (size_type k = 0; k < n; ++k) {
      sum += impl::widen<Scalar, V1>(v1[k]) * impl::widen<Scalar, V2>(v2[k]);
    }
    return static_cast<Scalar>(sum);
  }
  else if constexpr (requires { { init + v1[0] * v2[0] } -> impl::promotes_from<Scalar>; }) {
    // plus<> promotes (an int init with double terms): keep the partial
    // sums in the promoted type.
    auto sum = init + v1[0] * v2[0];
    for (size_type k = 1; k < n; ++k) {
      sum += v1[k] * v2[k];
    }
    return static_cast<Scalar>(std::move(sum));
  }
  else {
    // The partial sums have type Scalar (or Scalar has += but no + with
    // the terms): accumulate in init.
    for (size_type k = 0; k < n; ++k) {
      init += v1[k] * v2[k];
    }
    return init;
  }
}

template<class ExecutionPolicy,
         class ElementType1,
	 class IndexType1,	 
         ::std::size_t ext1,
         class Layout1,
         class Accessor1,
         class ElementType2,
	 class IndexType2,
         ::std::size_t ext2,
         class Layout2,
         class Accessor2,
         class Scalar>
Scalar dot(
  ExecutionPolicy&& exec ,
  mdspan<ElementType1, extents<IndexType1, ext1>, Layout1, Accessor1> v1,
  mdspan<ElementType2, extents<IndexType2, ext2>, Layout2, Accessor2> v2,
  Scalar init)
{
  static_assert(v1.static_extent(0) == dynamic_extent ||
                v2.static_extent(0) == dynamic_extent ||
                v1.static_extent(0) == v2.static_extent(0));

  constexpr bool use_custom = is_custom_dot_avail<
    decltype(impl::map_execpolicy_with_check(exec)), decltype(v1), decltype(v2), Scalar
    >::value;

  if constexpr (use_custom) {
    return dot(impl::map_execpolicy_with_check(exec), v1, v2, init);
  }
  else {
    return dot(impl::inline_exec_t{}, v1, v2, init);
  }
}

template<class ElementType1,
	 class IndexType1,
         ::std::size_t ext1,
         class Layout1,
         class Accessor1,
         class ElementType2,
	 class IndexType2,
         ::std::size_t ext2,
         class Layout2,
         class Accessor2,
         class Scalar>
Scalar dot(mdspan<ElementType1, extents<IndexType1, ext1>, Layout1, Accessor1> v1,
           mdspan<ElementType2, extents<IndexType2, ext2>, Layout2, Accessor2> v2,
           Scalar init)
{
  return dot(impl::default_exec_t{}, v1, v2, init);
}

template<class ElementType1,
	 class IndexType1,
         ::std::size_t ext1,
         class Layout1,
         class Accessor1,
         class ElementType2,
	 class IndexType2,
         ::std::size_t ext2,
         class Layout2,
         class Accessor2,
         class Scalar>
Scalar dotc(
  mdspan<ElementType1, extents<IndexType1, ext1>, Layout1, Accessor1> v1,
  mdspan<ElementType2, extents<IndexType2, ext2>, Layout2, Accessor2> v2,
  Scalar init)
{
  // [linalg.algs.blas1.dot]: equivalent to dot(conjugated(v1), v2, init).
  return dot(conjugated(v1), v2, init);
}

template<class ExecutionPolicy,
         class ElementType1,
	 class IndexType1,
         ::std::size_t ext1,
         class Layout1,
         class Accessor1,
         class ElementType2,
	 class IndexType2,
         ::std::size_t ext2,
         class Layout2,
         class Accessor2,
         class Scalar>
Scalar dotc(
  ExecutionPolicy&& exec,
  mdspan<ElementType1, extents<IndexType1, ext1>, Layout1, Accessor1> v1,
  mdspan<ElementType2, extents<IndexType2, ext2>, Layout2, Accessor2> v2,
  Scalar init)
{
  return dot(exec, conjugated(v1), v2, init);
}

namespace dot_detail {
  using std::abs;

  // The point of this is to do correct ADL for abs,
  // without exposing "using std::abs" in the outer namespace.
  template<
    class ElementType1,
    class IndexType1,
    ::std::size_t ext1,
    class Layout1,
    class Accessor1,
    class ElementType2,
    class IndexType2,
    ::std::size_t ext2,
    class Layout2,
    class Accessor2>
  auto dot_return_type_deducer(
    mdspan<ElementType1, extents<IndexType1, ext1>, Layout1, Accessor1> x,
    mdspan<ElementType2, extents<IndexType2, ext2>, Layout2, Accessor2> y)
  -> decltype(std::declval<typename decltype(x)::value_type>() *
              std::declval<typename decltype(y)::value_type>());

  // dotc's T: decltype(conj-if-needed(declval<InVec1::value_type>()) *
  // declval<InVec2::value_type>()).
  template<class X, class Y>
  using dotc_return_t = decltype(impl::conj_if_needed(std::declval<typename X::value_type>()) *
                                 std::declval<typename Y::value_type>());
} // namespace dot_detail


template<class ElementType1,
	 class IndexType1,
         ::std::size_t ext1,
         class Layout1,
         class Accessor1,
         class ElementType2,
	 class IndexType2,
         ::std::size_t ext2,
         class Layout2,
         class Accessor2>
auto dot(
  mdspan<ElementType1, extents<IndexType1, ext1>, Layout1, Accessor1> v1,
  mdspan<ElementType2, extents<IndexType2, ext2>, Layout2, Accessor2> v2)
-> decltype(dot_detail::dot_return_type_deducer(v1, v2))
{
  using return_t = decltype(dot_detail::dot_return_type_deducer(v1, v2));
  return dot(v1, v2, return_t{});
}

template<class ExecutionPolicy,
         class ElementType1,
	 class IndexType1,
         ::std::size_t ext1,
         class Layout1,
         class Accessor1,
         class ElementType2,
	 class IndexType2,
         ::std::size_t ext2,
         class Layout2,
         class Accessor2>
auto dot(
  ExecutionPolicy&& exec,
  mdspan<ElementType1, extents<IndexType1, ext1>, Layout1, Accessor1> v1,
  mdspan<ElementType2, extents<IndexType2, ext2>, Layout2, Accessor2> v2)
-> decltype(dot_detail::dot_return_type_deducer(v1, v2))
{
  using return_t = decltype(dot_detail::dot_return_type_deducer(v1, v2));
  return dot(exec, v1, v2, return_t{});
}

template<class ElementType1,
	 class IndexType1,
         ::std::size_t ext1,
         class Layout1,
         class Accessor1,
         class ElementType2,
	 class IndexType2,
         ::std::size_t ext2,
         class Layout2,
         class Accessor2>
auto dotc(
  mdspan<ElementType1, extents<IndexType1, ext1>, Layout1, Accessor1> v1,
  mdspan<ElementType2, extents<IndexType2, ext2>, Layout2, Accessor2> v2)
  -> dot_detail::dotc_return_t<decltype(v1), decltype(v2)>
{
  using return_t = dot_detail::dotc_return_t<decltype(v1), decltype(v2)>;
  return dotc(v1, v2, return_t{});
}

template<class ExecutionPolicy,
         class ElementType1,
	 class IndexType1,
         ::std::size_t ext1,
         class Layout1,
         class Accessor1,
         class ElementType2,
	 class IndexType2,
         ::std::size_t ext2,
         class Layout2,
         class Accessor2>
auto dotc(
  ExecutionPolicy&& exec,
  mdspan<ElementType1, extents<IndexType1, ext1>, Layout1, Accessor1> v1,
  mdspan<ElementType2, extents<IndexType2, ext2>, Layout2, Accessor2> v2)
 -> dot_detail::dotc_return_t<decltype(v1), decltype(v2)>
{
  using return_t = dot_detail::dotc_return_t<decltype(v1), decltype(v2)>;
  return dotc(exec, v1, v2, return_t{});
}

} // namespace impl

} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif //LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_BLAS1_DOT_HPP_
