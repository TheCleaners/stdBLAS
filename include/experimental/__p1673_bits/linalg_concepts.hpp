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

#ifdef LINALG_HAS_EXECUTION
#  include <execution>
#endif

#include <complex>
#include <concepts>
#include <cstddef>
#include <type_traits>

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
