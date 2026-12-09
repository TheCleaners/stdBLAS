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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_LINALG_CONCEPTS_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_LINALG_CONCEPTS_HPP_

#include "mdspan_backend.hpp"
#include "layout_tags.hpp"
#include "layout_triangle.hpp"
#include "abs_if_needed.hpp"

#ifdef LINALG_HAS_EXECUTION
#  include <execution>
#endif

#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {
namespace impl {

// [linalg.helpers.concepts]
template<class T>
struct is_mdspan : std::false_type {};
template<class ElementType, class Extents, class Layout, class Accessor>
struct is_mdspan<mdspan<ElementType, Extents, Layout, Accessor>> : std::true_type {};
template<class T>
inline constexpr bool is_mdspan_v = is_mdspan<T>::value;

template<class T>
concept in_vector = is_mdspan_v<T> && T::rank() == 1;
template<class T>
concept out_vector = is_mdspan_v<T> && T::rank() == 1 &&
  std::is_assignable_v<typename T::reference, typename T::element_type> && T::is_always_unique();
template<class T>
concept inout_vector = is_mdspan_v<T> && T::rank() == 1 &&
  std::is_assignable_v<typename T::reference, typename T::element_type> && T::is_always_unique();
template<class T>
concept in_matrix = is_mdspan_v<T> && T::rank() == 2;
template<class T>
concept out_matrix = is_mdspan_v<T> && T::rank() == 2 &&
  std::is_assignable_v<typename T::reference, typename T::element_type> && T::is_always_unique();
template<class T>
concept inout_matrix = is_mdspan_v<T> && T::rank() == 2 &&
  std::is_assignable_v<typename T::reference, typename T::element_type> && T::is_always_unique();

template<class T>
inline constexpr bool is_layout_blas_packed_v = false;
template<class Triangle, class StorageOrder>
inline constexpr bool is_layout_blas_packed_v<layout_blas_packed<Triangle, StorageOrder>> = true;

template<class T>
concept possibly_packed_out_matrix = is_mdspan_v<T> && T::rank() == 2 &&
  std::is_assignable_v<typename T::reference, typename T::element_type> &&
  (T::is_always_unique() || is_layout_blas_packed_v<typename T::layout_type>);
template<class T>
concept in_object = is_mdspan_v<T> && (T::rank() == 1 || T::rank() == 2);
template<class T>
concept out_object = is_mdspan_v<T> && (T::rank() == 1 || T::rank() == 2) &&
  std::is_assignable_v<typename T::reference, typename T::element_type> && T::is_always_unique();
template<class T>
concept inout_object = is_mdspan_v<T> && (T::rank() == 1 || T::rank() == 2) &&
  std::is_assignable_v<typename T::reference, typename T::element_type> && T::is_always_unique();

template<class T>
inline constexpr bool is_std_execution_policy_v =
#ifdef LINALG_HAS_EXECUTION
  std::is_execution_policy_v<T>;
#else
  false;
#endif

template<class T>
concept scalar = std::semiregular<T> && (! is_mdspan_v<T>) && (! is_std_execution_policy_v<T>);

// [linalg.algs.reqs]: what the template parameter names ExecutionPolicy,
// Triangle and DiagonalStorage require when they are not otherwise
// constrained. is_execution_policy is applied to the type without
// cv-ref qualifiers, since a policy passed as an lvalue deduces
// ExecutionPolicy as a reference.
template<class T>
inline constexpr bool is_execution_policy_param_v = is_std_execution_policy_v<std::remove_cvref_t<T>>;
template<class T>
inline constexpr bool is_triangle_v =
  std::is_same_v<T, upper_triangle_t> || std::is_same_v<T, lower_triangle_t>;
template<class T>
inline constexpr bool is_diagonal_storage_v =
  std::is_same_v<T, implicit_unit_diagonal_t> || std::is_same_v<T, explicit_diagonal_t>;

// "a floating-point type, or a specialization of complex"
template<class T>
inline constexpr bool is_floating_point_or_complex_v = std::is_floating_point_v<T>;
template<class T>
inline constexpr bool is_floating_point_or_complex_v<std::complex<T>> = true;

// The Remarks of dot, vector_two_norm, vector_abs_sum, matrix_frob_norm,
// matrix_one_norm and matrix_inf_norm: if the value types and Scalar
// are all floating-point types or specializations of complex, and Scalar
// has higher precision than a value type, "intermediate terms in the
// sum use Scalar's precision or greater". widen<Scalar, V>(e) is the
// element e (a reference to a V) as a value of the more precise of the
// two (keeping V complex or real); for other types it is e unchanged.
template<class T>
struct real_type_of { using type = T; };
template<class T>
struct real_type_of<std::complex<T>> { using type = T; };

template<class A, class B>
using more_precise_t = std::conditional_t<
  (std::numeric_limits<A>::digits >= std::numeric_limits<B>::digits), A, B>;

template<class Scalar, class V>
inline constexpr bool widens_v =
  is_floating_point_or_complex_v<Scalar> && is_floating_point_or_complex_v<V>;

template<class Scalar, class V>
  requires widens_v<Scalar, V>
using widened_t = std::conditional_t<
  std::is_floating_point_v<V>,
  more_precise_t<typename real_type_of<Scalar>::type, V>,
  std::complex<more_precise_t<typename real_type_of<Scalar>::type, typename real_type_of<V>::type>>>;

// The type an element is widened from: the reference's own type if that
// is floating-point or complex (an accessor may read more precisely
// than its value_type), else the value type.
template<class V, class Ref>
using widen_source_t = std::conditional_t<
  is_floating_point_or_complex_v<std::remove_cvref_t<Ref>>,
  std::remove_cvref_t<Ref>, std::remove_cv_t<V>>;

template<class Scalar, class V, class Ref>
constexpr decltype(auto) widen(Ref&& e) {
  using S = widen_source_t<V, Ref>;
  if constexpr (widens_v<Scalar, S>) {
    if constexpr (std::is_same_v<widened_t<Scalar, S>, S>) {
      // Already precise enough: the element itself, so the helpers see
      // its reference type as the specification's v[i] would.
      return std::forward<Ref>(e);
    } else {
      return widened_t<Scalar, S>(S(std::forward<Ref>(e)));
    }
  }
  else {
    return std::forward<Ref>(e);
  }
}

// The element as a value: of its widen-source type, widened if Scalar is
// more precise.
template<class Scalar, class V, class Ref>
constexpr auto widen_value(Ref&& e) {
  using S = widen_source_t<V, Ref>;
  if constexpr (widens_v<Scalar, S>) {
    return widened_t<Scalar, S>(S(std::forward<Ref>(e)));
  } else {
    return S(std::forward<Ref>(e));
  }
}

// The magnitude type of a value type V: decltype(abs-if-needed(declval<V>())),
// as a value.
template<class V>
using abs_t = std::remove_cvref_t<decltype(abs_if_needed(std::declval<V>()))>;

// |e| for the norms the specification defines mathematically (two,
// Frobenius, one and infinity norms), in at least Scalar's precision
// when all types are floating-point or complex (their Remarks). A proxy
// reference's own abs (found by ADL) is used if it is precise enough;
// otherwise, or if it has none, the element's value is used.
template<class Scalar, class V, class Ref>
constexpr auto magnitude(Ref&& e) {
  using R = std::remove_cvref_t<Ref>;
  if constexpr (is_floating_point_or_complex_v<R>) {
    return abs_if_needed(widen<Scalar, V>(std::forward<Ref>(e)));
  }
  else if constexpr (requires { abs_if_needed(std::forward<Ref>(e)); }) {
    using M = abs_t<Ref>;
    if constexpr (widens_v<Scalar, V> && std::is_floating_point_v<M> &&
                  (std::numeric_limits<M>::digits <
                   std::numeric_limits<typename real_type_of<Scalar>::type>::digits)) {
      return abs_if_needed(widen_value<Scalar, V>(std::forward<Ref>(e)));
    } else {
      return abs_if_needed(std::forward<Ref>(e));
    }
  }
  else {
    return abs_if_needed(widen_value<Scalar, V>(std::forward<Ref>(e)));
  }
}

// For the two and Frobenius norms of a floating-point Scalar: a type
// whose exponent range holds the square of any finite Scalar (and of its
// smallest values) and that is at least as precise, so a plain sum of
// squares in it neither overflows nor underflows spuriously, and its
// square root rounds to Scalar's precision; void if there is none.
template<class Scalar>
struct square_sum_type { using type = void; };
template<class Scalar>
  requires std::is_floating_point_v<Scalar>
struct square_sum_type<Scalar> {
  template<class W>
  static constexpr bool holds =
    std::numeric_limits<W>::is_iec559 && std::numeric_limits<Scalar>::is_iec559 &&
    std::numeric_limits<W>::max_exponent >= 2 * std::numeric_limits<Scalar>::max_exponent &&
    std::numeric_limits<W>::min_exponent - std::numeric_limits<W>::digits <=
      2 * (std::numeric_limits<Scalar>::min_exponent - std::numeric_limits<Scalar>::digits) &&
    std::numeric_limits<W>::digits > std::numeric_limits<Scalar>::digits;
  using type = std::conditional_t<holds<double>, double,
               std::conditional_t<holds<long double>, long double, void>>;
};
template<class Scalar>
using square_sum_t = typename square_sum_type<Scalar>::type;

// sqrt(|init|^2 + sum of |e|^2) over the elements for_each passes to its
// callback: the two and Frobenius norms.
template<class Scalar, class V, class Ref, class ForEach>
Scalar square_sum_norm(Scalar init, ForEach for_each) {
  using std::sqrt;
  using M = decltype(magnitude<Scalar, V>(std::declval<Ref>()));
  using W = square_sum_t<Scalar>;
  if constexpr (std::is_floating_point_v<M> && ! std::is_void_v<W>) {
    // A plain sum in a wider type: no scaling needed, and an
    // overflowing norm becomes infinity on conversion.
    if constexpr (std::numeric_limits<M>::digits <= std::numeric_limits<W>::digits) {
      const W init_abs = W(abs_if_needed(init));
      W sum = init_abs * init_abs;
      for_each([&](auto&& e) {
        const W m = W(magnitude<Scalar, V>(static_cast<decltype(e)&&>(e)));
        sum += m * m;
      });
      return static_cast<Scalar>(sqrt(sum));
    }
  }
  if constexpr (std::is_floating_point_v<Scalar> && std::is_floating_point_v<M>) {
    // Rescaling, as in LAPACK's xLASSQ: the sum of squares is
    // scale^2 * ssq.
    using T = std::conditional_t<(std::numeric_limits<M>::digits > std::numeric_limits<Scalar>::digits), M, Scalar>;
    T scale = T(abs_if_needed(init));
    T ssq = scale == T{} ? T{} : T(1);
    for_each([&](auto&& e) {
      const T m = T(magnitude<Scalar, V>(static_cast<decltype(e)&&>(e)));
      if (m != T{}) {
        if (scale < m) {
          const T q = scale / m;
          ssq = T(1) + ssq * q * q;
          scale = m;
        } else {
          const T q = m / scale;
          ssq += q * q;
        }
      }
    });
    return static_cast<Scalar>(scale * sqrt(ssq));
  }
  else {
    auto sum = abs_if_needed(init) * abs_if_needed(init);
    for_each([&](auto&& e) {
      const auto m = magnitude<Scalar, V>(static_cast<decltype(e)&&>(e));
      sum += m * m;
    });
    return static_cast<Scalar>(sqrt(sum));
  }
}

// A sum init + term whose type is not Scalar: plus<> promotes it.
template<class T, class Scalar>
concept promotes_from = ! std::is_same_v<std::remove_cvref_t<T>, Scalar>;

// [linalg.helpers.mandates]
template<class MDS1, class MDS2>
  requires (is_mdspan_v<MDS1> && is_mdspan_v<MDS2>)
constexpr bool compatible_static_extents(std::size_t r1, std::size_t r2) {
  return MDS1::static_extent(r1) == dynamic_extent ||
         MDS2::static_extent(r2) == dynamic_extent ||
         MDS1::static_extent(r1) == MDS2::static_extent(r2);
}

template<in_vector In1, in_vector In2, in_vector Out>
constexpr bool possibly_addable() {
  return compatible_static_extents<Out, In1>(0, 0) &&
         compatible_static_extents<Out, In2>(0, 0) &&
         compatible_static_extents<In1, In2>(0, 0);
}
template<in_matrix In1, in_matrix In2, in_matrix Out>
constexpr bool possibly_addable() {
  return compatible_static_extents<Out, In1>(0, 0) &&
         compatible_static_extents<Out, In1>(1, 1) &&
         compatible_static_extents<Out, In2>(0, 0) &&
         compatible_static_extents<Out, In2>(1, 1) &&
         compatible_static_extents<In1, In2>(0, 0) &&
         compatible_static_extents<In1, In2>(1, 1);
}

template<in_matrix InMat, in_vector InVec, in_vector OutVec>
constexpr bool possibly_multipliable() {
  return compatible_static_extents<OutVec, InMat>(0, 0) &&
         compatible_static_extents<InMat, InVec>(1, 0);
}
template<in_vector InVec, in_matrix InMat, in_vector OutVec>
constexpr bool possibly_multipliable() {
  return compatible_static_extents<OutVec, InMat>(0, 1) &&
         compatible_static_extents<InMat, InVec>(0, 0);
}
template<in_matrix InMat1, in_matrix InMat2, in_matrix OutMat>
constexpr bool possibly_multipliable() {
  return compatible_static_extents<OutMat, InMat1>(0, 0) &&
         compatible_static_extents<OutMat, InMat2>(1, 1) &&
         compatible_static_extents<InMat1, InMat2>(1, 0);
}

// "For all r in the range [0, x.rank()), compatible-static-extents<X, Y>(r, r)"
template<class MDS1, class MDS2>
constexpr bool compatible_static_extents_all() {
  for (std::size_t r = 0; r < MDS1::rank(); ++r) {
    if (! compatible_static_extents<MDS1, MDS2>(r, r)) {
      return false;
    }
  }
  return true;
}

// "If MDS has layout_blas_packed layout, then the layout's Triangle
// template argument has the same type as the function's Triangle
// template argument"
template<class Layout, class Triangle>
inline constexpr bool packed_triangle_matches_v = true;
template<class PackedTriangle, class StorageOrder, class Triangle>
inline constexpr bool packed_triangle_matches_v<layout_blas_packed<PackedTriangle, StorageOrder>, Triangle> =
  std::is_same_v<PackedTriangle, Triangle>;

} // namespace impl
} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif // LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_LINALG_CONCEPTS_HPP_
