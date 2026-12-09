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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_PACKED_LAYOUT_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_PACKED_LAYOUT_HPP_

#include "mdspan_backend.hpp"
#include "layout_tags.hpp"
#include "layout_triangle.hpp"

#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {

// [linalg.layout.packed]: a square matrix of which only one triangle is
// stored, packed contiguously in column-major or row-major order (the
// BLAS' SP, HP and TP formats). Elements of the other triangle map to
// their mirror image, so element (i, j) and element (j, i) share storage.
template<class Triangle, class StorageOrder>
class layout_blas_packed {
public:
  using triangle_type = Triangle;
  using storage_order_type = StorageOrder;

  template<class Extents>
  struct mapping {
  public:
    using extents_type = Extents;
    using index_type = typename extents_type::index_type;
    using size_type = typename extents_type::size_type;
    using rank_type = typename extents_type::rank_type;
    using layout_type = layout_blas_packed;

  private:
    static_assert(std::is_same_v<Triangle, upper_triangle_t> ||
                  std::is_same_v<Triangle, lower_triangle_t>,
                  "layout_blas_packed: Triangle must be upper_triangle_t or lower_triangle_t");
    static_assert(std::is_same_v<StorageOrder, column_major_t> ||
                  std::is_same_v<StorageOrder, row_major_t>,
                  "layout_blas_packed: StorageOrder must be column_major_t or row_major_t");
    static_assert(Extents::rank() == 2, "layout_blas_packed: the matrix must have rank 2");
    static_assert(Extents::static_extent(0) == dynamic_extent ||
                  Extents::static_extent(1) == dynamic_extent ||
                  Extents::static_extent(0) == Extents::static_extent(1),
                  "layout_blas_packed: the matrix must be square");
    static constexpr bool static_size_fits() {
      if constexpr (Extents::rank_dynamic() == 0) {
        // N (N + 1) must be representable as index_type.
        constexpr auto N = Extents::static_extent(0);
        using limits = std::numeric_limits<index_type>;
        return N == 0 || (N + 1) <= static_cast<std::size_t>(limits::max()) / N;
      }
      return true;
    }
    static_assert(static_size_fits(),
                  "layout_blas_packed: N (N + 1) must be representable as index_type");

    // Indices of elements stored with the formula i + j (j + 1) / 2,
    // given i <= j; the other two combinations use j + N i - i (i + 1) / 2.
    static constexpr bool upper_column_or_lower_row =
      (std::is_same_v<StorageOrder, column_major_t> && std::is_same_v<Triangle, upper_triangle_t>) ||
      (std::is_same_v<StorageOrder, row_major_t> && std::is_same_v<Triangle, lower_triangle_t>);

  public:
    // [linalg.layout.packed.cons]
    constexpr mapping() noexcept = default;
    constexpr mapping(const mapping&) noexcept = default;
    constexpr mapping(const extents_type& e) noexcept : extents_(e) {}
    template<class OtherExtents>
      requires (std::is_constructible_v<extents_type, OtherExtents>)
    constexpr explicit(!std::is_convertible_v<OtherExtents, extents_type>)
      mapping(const mapping<OtherExtents>& other) noexcept
      : extents_(other.extents()) {}

    constexpr mapping& operator=(const mapping&) noexcept = default;

    // [linalg.layout.packed.obs]
    constexpr const extents_type& extents() const noexcept { return extents_; }

    constexpr index_type required_span_size() const noexcept {
      const index_type N = extents_.extent(0);
      return N * (N + 1) / 2;
    }

    template<class Index0, class Index1>
      requires (std::is_convertible_v<Index0, index_type> &&
                std::is_convertible_v<Index1, index_type> &&
                std::is_nothrow_constructible_v<index_type, Index0> &&
                std::is_nothrow_constructible_v<index_type, Index1>)
    constexpr index_type operator() (Index0 ind0, Index1 ind1) const noexcept {
      return index(static_cast<index_type>(std::move(ind0)),
                   static_cast<index_type>(std::move(ind1)));
    }

    static constexpr bool is_always_unique() noexcept {
      return (extents_type::static_extent(0) != dynamic_extent &&
              extents_type::static_extent(0) < 2) ||
             (extents_type::static_extent(1) != dynamic_extent &&
              extents_type::static_extent(1) < 2);
    }
    static constexpr bool is_always_exhaustive() noexcept { return true; }
    static constexpr bool is_always_strided() noexcept { return is_always_unique(); }

    constexpr bool is_unique() const noexcept { return extents_.extent(0) < 2; }
    constexpr bool is_exhaustive() const noexcept { return true; }
    constexpr bool is_strided() const noexcept { return extents_.extent(0) < 2; }

    // Precondition: is_strided(), i.e. the matrix has at most one element.
    constexpr index_type stride(rank_type) const noexcept { return 1; }

    template<class OtherExtents>
    friend constexpr bool operator==(const mapping& x, const mapping<OtherExtents>& y) noexcept {
      return x.extents() == y.extents();
    }

  private:
    constexpr index_type index(index_type i, index_type j) const noexcept {
      if (i > j) {
        return index(j, i);
      }
      if constexpr (upper_column_or_lower_row) {
        return i + j * (j + 1) / 2;
      }
      else {
        const index_type N = extents_.extent(0);
        return j + N * i - i * (i + 1) / 2;
      }
    }

    extents_type extents_{};
  };
};

} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif //LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_PACKED_LAYOUT_HPP_
