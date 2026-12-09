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
//@HEADER

#ifndef LINALG_INCLUDE_EXPERIMENTAL_BITS_MDSPAN_BACKEND_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL_BITS_MDSPAN_BACKEND_HPP_

// The library lives in namespace stdblas (linalg in stdblas::linalg) and works
// on mdspan, chosen at compile time:
//
// - the standard library's std::mdspan, whenever it provides one
//   (__cpp_lib_mdspan), so that linalg takes the mdspan objects user code
//   already has;
// - otherwise the Kokkos reference implementation of mdspan
//   (https://github.com/kokkos/mdspan), from wherever it was configured to put
//   its names (MDSPAN_IMPL_STANDARD_NAMESPACE, Kokkos by default).
//
// Define LINALG_USE_KOKKOS_MDSPAN to use the Kokkos implementation even when the
// standard library has std::mdspan. LINALG_MDSPAN_IS_STD tells which is in use.
//
// The C++26 additions to mdspan are used when present: submdspan (P2630) and
// the padded layouts (P2642). The Kokkos implementation has both;
// LINALG_HAS_SUBMDSPAN and LINALG_HAS_PADDED_LAYOUTS say whether they are there.
//
// Either way the mdspan vocabulary is brought into namespace stdblas, so that
// stdblas::mdspan is the mdspan type in use, and linalg's own code names it
// without qualification.

#include <version>

#if defined(__cpp_lib_mdspan) && !defined(LINALG_USE_KOKKOS_MDSPAN)
#  include <mdspan>
#  include <span> // std::dynamic_extent
#  define LINALG_MDSPAN_IS_STD 1
#  define LINALG_IMPL_MDSPAN_NAMESPACE ::std
#  if defined(__cpp_lib_submdspan)
#    define LINALG_HAS_SUBMDSPAN 1
#  else
#    define LINALG_HAS_SUBMDSPAN 0
#  endif
#  if defined(__cpp_lib_submdspan) && __cpp_lib_submdspan >= 202403L
#    define LINALG_HAS_PADDED_LAYOUTS 1
#  else
#    define LINALG_HAS_PADDED_LAYOUTS 0
#  endif
#else
#  include <mdspan/mdspan.hpp>
#  define LINALG_MDSPAN_IS_STD 0
#  define LINALG_IMPL_MDSPAN_NAMESPACE ::MDSPAN_IMPL_STANDARD_NAMESPACE
#  define LINALG_HAS_SUBMDSPAN 1
#  define LINALG_HAS_PADDED_LAYOUTS 1
#endif

namespace stdblas {
  using LINALG_IMPL_MDSPAN_NAMESPACE::mdspan;
  using LINALG_IMPL_MDSPAN_NAMESPACE::extents;
  using LINALG_IMPL_MDSPAN_NAMESPACE::dextents;
  using LINALG_IMPL_MDSPAN_NAMESPACE::layout_left;
  using LINALG_IMPL_MDSPAN_NAMESPACE::layout_right;
  using LINALG_IMPL_MDSPAN_NAMESPACE::layout_stride;
  using LINALG_IMPL_MDSPAN_NAMESPACE::default_accessor;
  using LINALG_IMPL_MDSPAN_NAMESPACE::dynamic_extent;
#if LINALG_HAS_SUBMDSPAN
  using LINALG_IMPL_MDSPAN_NAMESPACE::submdspan;
  using LINALG_IMPL_MDSPAN_NAMESPACE::full_extent;
  using LINALG_IMPL_MDSPAN_NAMESPACE::full_extent_t;
#endif
#if LINALG_HAS_PADDED_LAYOUTS
  using LINALG_IMPL_MDSPAN_NAMESPACE::layout_left_padded;
  using LINALG_IMPL_MDSPAN_NAMESPACE::layout_right_padded;
#endif
} // namespace stdblas

#undef LINALG_IMPL_MDSPAN_NAMESPACE

#endif // LINALG_INCLUDE_EXPERIMENTAL_BITS_MDSPAN_BACKEND_HPP_
