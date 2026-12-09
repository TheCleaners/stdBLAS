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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_IMAG_IF_NEEDED_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_IMAG_IF_NEEDED_HPP_

#include <complex>
#include <type_traits>
#include <utility>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {
namespace impl {
namespace imag_lookup {
// [linalg.helpers.imag]: imag(E) is looked up with this declaration in
// context, so only argument-dependent lookup can find a user's imag.
template<class U> U imag(const U&) = delete;

template<class T>
struct has_imag : std::bool_constant<requires(const T& t) { imag(t); }> {};

// imag-if-needed(E), with T the type of E, is expression-equivalent to
// imag(E) if T is not arithmetic and that is valid; otherwise
// ((void)E, T{}).
struct imag_if_needed_fn {
  template<class E>
  constexpr decltype(auto) operator()(E&& e) const {
    using T = std::remove_reference_t<E>;
    if constexpr (! std::is_arithmetic_v<T> &&
                  requires { imag(std::forward<E>(e)); }) {
      return imag(std::forward<E>(e));
    }
    else {
      return ((void) std::forward<E>(e), T{});
    }
  }
};
} // namespace imag_lookup

using imag_lookup::has_imag;
inline constexpr imag_lookup::imag_if_needed_fn imag_if_needed{};
} // end namespace impl
} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif //LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_IMAG_IF_NEEDED_HPP_
