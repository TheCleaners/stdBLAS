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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_CONJUGATED_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_CONJUGATED_HPP_

#include "mdspan_backend.hpp"
#include "conj_if_needed.hpp"

#include <cstddef>
#include <type_traits>
#include <utility>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {

// [linalg.conj.conjugatedaccessor]
template<class NestedAccessor>
class conjugated_accessor {
public:
  using element_type =
    const decltype(impl::conj_if_needed(std::declval<typename NestedAccessor::element_type>()));
  using reference = std::remove_const_t<element_type>;
  using data_handle_type = typename NestedAccessor::data_handle_type;
  using offset_policy = conjugated_accessor<typename NestedAccessor::offset_policy>;

private:
  static_assert(std::is_copy_constructible_v<reference>);
  static_assert(! std::is_reference_v<element_type>);

public:
  constexpr conjugated_accessor() = default;

  constexpr conjugated_accessor(const NestedAccessor& acc)
    : nested_accessor_(acc)
  {}

  template<class OtherNestedAccessor>
    requires (std::is_constructible_v<NestedAccessor, const OtherNestedAccessor&>)
  constexpr explicit(! std::is_convertible_v<OtherNestedAccessor, NestedAccessor>)
    conjugated_accessor(const conjugated_accessor<OtherNestedAccessor>& other)
    : nested_accessor_(other.nested_accessor())
  {}

  constexpr reference access(data_handle_type p, std::size_t i) const {
    return impl::conj_if_needed(
      typename NestedAccessor::element_type(nested_accessor_.access(p, i)));
  }

  constexpr typename offset_policy::data_handle_type
  offset(data_handle_type p, std::size_t i) const {
    return nested_accessor_.offset(p, i);
  }

  constexpr const NestedAccessor& nested_accessor() const noexcept { return nested_accessor_; }

private:
  NestedAccessor nested_accessor_{};
};

namespace impl {
template<class T>
inline constexpr bool is_conjugated_accessor_v = false;
template<class NestedAccessor>
inline constexpr bool is_conjugated_accessor_v<conjugated_accessor<NestedAccessor>> = true;
} // namespace impl

// [linalg.conj.conjugated]
template<class ElementType, class Extents, class Layout, class Accessor>
constexpr auto conjugated(mdspan<ElementType, Extents, Layout, Accessor> a)
{
  using value_type = std::remove_cvref_t<ElementType>;
  if constexpr (impl::is_conjugated_accessor_v<Accessor>) {
    // Conjugating twice gives back the nested accessor.
    using A = std::remove_cvref_t<decltype(a.accessor().nested_accessor())>;
    return mdspan<typename A::element_type, Extents, Layout, A>(
      a.data_handle(), a.mapping(), a.accessor().nested_accessor());
  }
  else if constexpr (std::is_arithmetic_v<value_type> || ! impl::has_conj<value_type>::value) {
    return a;
  }
  else {
    using A = conjugated_accessor<Accessor>;
    return mdspan<typename A::element_type, Extents, Layout, A>(
      a.data_handle(), a.mapping(), A(a.accessor()));
  }
}

} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif // LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_CONJUGATED_HPP_
