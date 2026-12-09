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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_SCALED_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_SCALED_HPP_

#include "mdspan_backend.hpp"

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {

// [linalg.scaled.scaledaccessor]
template<class ScalingFactor, class NestedAccessor>
class scaled_accessor {
public:
  using element_type =
    const decltype(std::declval<ScalingFactor>() *
                   std::declval<typename NestedAccessor::element_type>());
  using reference = std::remove_const_t<element_type>;
  using data_handle_type = typename NestedAccessor::data_handle_type;
  using offset_policy =
    scaled_accessor<ScalingFactor, typename NestedAccessor::offset_policy>;

private:
  static_assert(std::is_copy_constructible_v<reference>);
  static_assert(! std::is_reference_v<element_type>);
  static_assert(std::semiregular<ScalingFactor>);

public:
  constexpr scaled_accessor() = default;

  template<class OtherNestedAccessor>
    requires (std::is_constructible_v<NestedAccessor, const OtherNestedAccessor&>)
  constexpr explicit(! std::is_convertible_v<OtherNestedAccessor, NestedAccessor>)
    scaled_accessor(const scaled_accessor<ScalingFactor, OtherNestedAccessor>& other)
    : scaling_factor_(other.scaling_factor()),
      nested_accessor_(other.nested_accessor())
  {}

  constexpr scaled_accessor(const ScalingFactor& s, const NestedAccessor& a)
    : scaling_factor_(s), nested_accessor_(a)
  {}

  constexpr reference access(data_handle_type p, std::size_t i) const {
    return scaling_factor_ *
      typename NestedAccessor::element_type(nested_accessor_.access(p, i));
  }

  constexpr typename offset_policy::data_handle_type
  offset(data_handle_type p, std::size_t i) const {
    return nested_accessor_.offset(p, i);
  }

  constexpr const ScalingFactor& scaling_factor() const noexcept { return scaling_factor_; }
  constexpr const NestedAccessor& nested_accessor() const noexcept { return nested_accessor_; }

private:
  ScalingFactor scaling_factor_{};
  NestedAccessor nested_accessor_{};
};

// [linalg.scaled.scaled]
template<class ScalingFactor,
         class ElementType, class Extents, class Layout, class Accessor>
constexpr auto scaled(ScalingFactor alpha, mdspan<ElementType, Extents, Layout, Accessor> x)
{
  using SA = scaled_accessor<ScalingFactor, Accessor>;
  return mdspan<typename SA::element_type, Extents, Layout, SA>(
    x.data_handle(), x.mapping(), SA(alpha, x.accessor()));
}

} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif // LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_SCALED_HPP_
