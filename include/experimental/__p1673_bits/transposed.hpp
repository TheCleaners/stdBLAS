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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_TRANSPOSED_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_TRANSPOSED_HPP_

#include "mdspan_backend.hpp"
#include "layout_tags.hpp"
#include "layout_triangle.hpp"
#include "linalg_concepts.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {

// [linalg.transp.helpers]
namespace impl {
template<class IndexType, std::size_t InputExtent0, std::size_t InputExtent1>
constexpr extents<IndexType, InputExtent1, InputExtent0>
transpose_extents(const extents<IndexType, InputExtent0, InputExtent1>& in)
{
  return extents<IndexType, InputExtent1, InputExtent0>(in.extent(1), in.extent(0));
}

template<class InputExtents>
using transpose_extents_t = decltype(transpose_extents(std::declval<InputExtents>()));
} // namespace impl

// [linalg.transp.layout.transpose]
template<class Layout>
class layout_transpose {
public:
  using nested_layout_type = Layout;

  template<class Extents>
  struct mapping {
  private:
    static_assert(Extents::rank() == 2, "layout_transpose: the extents must have rank 2");
    using nested_mapping_type =
      typename Layout::template mapping<impl::transpose_extents_t<Extents>>;

  public:
    using extents_type = Extents;
    using index_type = typename extents_type::index_type;
    using size_type = typename extents_type::size_type;
    using rank_type = typename extents_type::rank_type;
    using layout_type = layout_transpose;

    constexpr explicit mapping(const nested_mapping_type& map)
      : nested_mapping_(map), extents_(impl::transpose_extents(map.extents()))
    {}

    constexpr const extents_type& extents() const noexcept { return extents_; }

    constexpr index_type required_span_size() const
      { return nested_mapping_.required_span_size(); }

    template<class Index0, class Index1>
    constexpr index_type operator()(Index0 ind0, Index1 ind1) const
      { return nested_mapping_(ind1, ind0); }

    constexpr const nested_mapping_type& nested_mapping() const noexcept
      { return nested_mapping_; }

    static constexpr bool is_always_unique() noexcept
      { return nested_mapping_type::is_always_unique(); }
    static constexpr bool is_always_exhaustive() noexcept
      { return nested_mapping_type::is_always_exhaustive(); }
    static constexpr bool is_always_strided() noexcept
      { return nested_mapping_type::is_always_strided(); }

    constexpr bool is_unique() const { return nested_mapping_.is_unique(); }
    constexpr bool is_exhaustive() const { return nested_mapping_.is_exhaustive(); }
    constexpr bool is_strided() const { return nested_mapping_.is_strided(); }

    // Preconditions: is_strided() and r < 2.
    constexpr index_type stride(std::size_t r) const
      { return nested_mapping_.stride(r == 0 ? 1 : 0); }

    template<class OtherExtents>
    friend constexpr bool operator==(const mapping& x, const mapping<OtherExtents>& y)
      requires requires { { x.nested_mapping() == y.nested_mapping() } -> std::convertible_to<bool>; }
    {
      return x.nested_mapping() == y.nested_mapping();
    }

  private:
    nested_mapping_type nested_mapping_;
    extents_type extents_;
  };
};

// [linalg.transp.transposed]
namespace impl {
template<class Layout>
struct transposed_layout { using type = layout_transpose<Layout>; };
template<>
struct transposed_layout<layout_left> { using type = layout_right; };
template<>
struct transposed_layout<layout_right> { using type = layout_left; };
template<>
struct transposed_layout<layout_stride> { using type = layout_stride; };
#if LINALG_HAS_PADDED_LAYOUTS
template<std::size_t PaddingValue>
struct transposed_layout<layout_left_padded<PaddingValue>> {
  using type = layout_right_padded<PaddingValue>;
};
template<std::size_t PaddingValue>
struct transposed_layout<layout_right_padded<PaddingValue>> {
  using type = layout_left_padded<PaddingValue>;
};
#endif
template<class Triangle, class StorageOrder>
struct transposed_layout<layout_blas_packed<Triangle, StorageOrder>> {
  using type = layout_blas_packed<
    std::conditional_t<std::is_same_v<Triangle, upper_triangle_t>, lower_triangle_t, upper_triangle_t>,
    std::conditional_t<std::is_same_v<StorageOrder, column_major_t>, row_major_t, column_major_t>>;
};
template<class NestedLayout>
struct transposed_layout<layout_transpose<NestedLayout>> { using type = NestedLayout; };

template<class Layout>
inline constexpr bool is_layout_transpose_v = false;
template<class NestedLayout>
inline constexpr bool is_layout_transpose_v<layout_transpose<NestedLayout>> = true;

template<class Layout>
inline constexpr bool is_layout_left_padded_v = false;
template<class Layout>
inline constexpr bool is_layout_right_padded_v = false;
#if LINALG_HAS_PADDED_LAYOUTS
template<std::size_t PaddingValue>
inline constexpr bool is_layout_left_padded_v<layout_left_padded<PaddingValue>> = true;
template<std::size_t PaddingValue>
inline constexpr bool is_layout_right_padded_v<layout_right_padded<PaddingValue>> = true;
#endif
} // namespace impl

template<class ElementType, class Extents, class Layout, class Accessor>
constexpr auto transposed(mdspan<ElementType, Extents, Layout, Accessor> a)
{
  static_assert(Extents::rank() == 2, "transposed: the mdspan must have rank 2");
  using ReturnExtents = impl::transpose_extents_t<Extents>;
  using ReturnLayout = typename impl::transposed_layout<Layout>::type;
  using ReturnMapping = typename ReturnLayout::template mapping<ReturnExtents>;
  using R = mdspan<ElementType, ReturnExtents, ReturnLayout, Accessor>;

  if constexpr (std::is_same_v<Layout, layout_left> || std::is_same_v<Layout, layout_right> ||
                impl::is_layout_blas_packed_v<Layout>) {
    return R(a.data_handle(), ReturnMapping(impl::transpose_extents(a.mapping().extents())),
             a.accessor());
  }
  // [linalg.transp.transposed] passes the padded stride as the padding
  // argument. For a static padding_value P that violates the padded
  // mapping constructor's precondition (the argument must equal P)
  // whenever the stride is a larger multiple of P. Both arguments give
  // the same stride, so we pass P when it is static.
  else if constexpr (impl::is_layout_left_padded_v<Layout>) {
    if constexpr (std::remove_cvref_t<decltype(a.mapping())>::padding_value == dynamic_extent) {
      return R(a.data_handle(), ReturnMapping(impl::transpose_extents(a.mapping().extents()),
                                              a.mapping().stride(1)), a.accessor());
    } else {
      return R(a.data_handle(), ReturnMapping(impl::transpose_extents(a.mapping().extents())),
               a.accessor());
    }
  }
  else if constexpr (impl::is_layout_right_padded_v<Layout>) {
    if constexpr (std::remove_cvref_t<decltype(a.mapping())>::padding_value == dynamic_extent) {
      return R(a.data_handle(), ReturnMapping(impl::transpose_extents(a.mapping().extents()),
                                              a.mapping().stride(0)), a.accessor());
    } else {
      return R(a.data_handle(), ReturnMapping(impl::transpose_extents(a.mapping().extents())),
               a.accessor());
    }
  }
  else if constexpr (std::is_same_v<Layout, layout_stride>) {
    return R(a.data_handle(), ReturnMapping(impl::transpose_extents(a.mapping().extents()),
                                            std::array{a.mapping().stride(1), a.mapping().stride(0)}),
             a.accessor());
  }
  else if constexpr (impl::is_layout_transpose_v<Layout>) {
    return R(a.data_handle(), a.mapping().nested_mapping(), a.accessor());
  }
  else {
    return R(a.data_handle(), ReturnMapping(a.mapping()), a.accessor());
  }
}

} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif // LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_TRANSPOSED_HPP_
