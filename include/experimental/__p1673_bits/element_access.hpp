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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_ELEMENT_ACCESS_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_ELEMENT_ACCESS_HPP_

// How the algorithms write elements whose accessor's reference is a
// proxy rather than element_type&.
//
// [linalg.reqs.alg] specifies the algorithms' arithmetic on linear
// algebra value types, with the results assigned to output elements;
// an output mdspan's reference need only be assignable from its element
// type (the out-* concepts of [linalg.helpers.concepts]). The public
// algorithms therefore hand the implementations, for each output mdspan
// with a proxy reference, a view whose reference converts to the value
// type, assigns through, and gives compound assignment and arithmetic in
// terms of the value. Each such reference accesses its element once.
//
// Input mdspans are passed unchanged: the algorithms' Effects are written
// in terms of their references (for example v1[i] * v2[i] in dot), so a
// proxy reference's own operators and conj, abs, real and imag apply.

#include "mdspan_backend.hpp"

#include <cstddef>
#include <type_traits>
#include <utility>

namespace stdblas {
inline namespace __p1673_version_0 {
namespace linalg {
namespace impl {

namespace element_access {

template<class Accessor>
using value_type_of = std::remove_cv_t<typename Accessor::element_type>;

template<class Accessor>
class output_ref;

template<class T>
inline constexpr bool is_output_ref_v = false;
template<class A>
inline constexpr bool is_output_ref_v<output_ref<A>> = true;

// An operand of arithmetic with an output element: the element's own
// reference if the operation is valid on it (so a proxy's operators
// apply, as they would to the unwrapped mdspan), otherwise its value.
template<class T>
constexpr decltype(auto) ref_of(T&& t) {
  if constexpr (is_output_ref_v<std::remove_cvref_t<T>>) {
    // As an rvalue, as x[i] is a prvalue in the unwrapped expression.
    using nested_t = std::remove_reference_t<decltype(t.nested())>;
    return static_cast<nested_t&&>(t.nested());
  } else {
    return std::forward<T>(t);
  }
}
template<class T>
constexpr decltype(auto) value_of(T&& t) {
  if constexpr (is_output_ref_v<std::remove_cvref_t<T>>) {
    return t.value();
  } else {
    return std::forward<T>(t);
  }
}

// Output view: an element is an output_ref.
template<class Accessor>
class output_ref {
public:
  using value_type = value_type_of<Accessor>;
  using nested_reference = typename Accessor::reference;
  using data_handle_type = typename Accessor::data_handle_type;

  // Accesses the element once; nested_reference may be neither
  // copyable nor movable, which guaranteed copy elision allows here.
  constexpr output_ref(const Accessor& a, data_handle_type p, std::size_t i) : ref_(a.access(p, i)) {}

  constexpr value_type value() const { return value_type(ref_); }
  constexpr nested_reference& nested() const noexcept { return ref_; }
  constexpr operator value_type() const { return value(); }

  // Assignment writes the value; it never rebinds.
  constexpr const output_ref& operator=(const output_ref& other) const {
    assign(other.value());
    return *this;
  }
  template<class T>
    requires (! std::is_same_v<std::remove_cvref_t<T>, output_ref>)
  constexpr const output_ref& operator=(T&& t) const {
    assign(element_access::value_of(std::forward<T>(t)));
    return *this;
  }
  template<class T>
  constexpr const output_ref& operator+=(T&& t) const {
    assign(*this + std::forward<T>(t));
    return *this;
  }
  template<class T>
  constexpr const output_ref& operator-=(T&& t) const {
    assign(*this - std::forward<T>(t));
    return *this;
  }
  template<class T>
  constexpr const output_ref& operator*=(T&& t) const {
    assign(*this * std::forward<T>(t));
    return *this;
  }
  template<class T>
  constexpr const output_ref& operator/=(T&& t) const {
    assign(*this / std::forward<T>(t));
    return *this;
  }

private:
  // A proxy reference may be assignable only as an rvalue (like a
  // prvalue returned by access); an lvalue reference is assigned as is.
  template<class T>
  constexpr void assign(T&& t) const {
    if constexpr (std::is_lvalue_reference_v<nested_reference>) {
      ref_ = std::forward<T>(t);
    } else if constexpr (requires { std::move(ref_) = std::forward<T>(t); }) {
      std::move(ref_) = std::forward<T>(t);
    } else {
      ref_ = std::forward<T>(t);
    }
  }

  mutable nested_reference ref_;
};

template<class L, class R>
concept involves_output_ref =
  is_output_ref_v<std::remove_cvref_t<L>> || is_output_ref_v<std::remove_cvref_t<R>>;

#define LINALG_OUTPUT_REF_BINARY_OP(OP) \
template<class L, class R> requires involves_output_ref<L, R> \
constexpr decltype(auto) operator OP(L&& l, R&& r) { \
  if constexpr (requires { ref_of(l) OP ref_of(r); }) { \
    return ref_of(l) OP ref_of(r); \
  } else { \
    return value_of(l) OP value_of(r); \
  } \
}
LINALG_OUTPUT_REF_BINARY_OP(+)
LINALG_OUTPUT_REF_BINARY_OP(-)
LINALG_OUTPUT_REF_BINARY_OP(*)
LINALG_OUTPUT_REF_BINARY_OP(/)
#undef LINALG_OUTPUT_REF_BINARY_OP

template<class A>
constexpr decltype(auto) operator-(const output_ref<A>& r) {
  if constexpr (requires { -r.nested(); }) { return -r.nested(); }
  else { return -r.value(); }
}
template<class A>
constexpr decltype(auto) operator+(const output_ref<A>& r) {
  if constexpr (requires { +r.nested(); }) { return +r.nested(); }
  else { return +r.value(); }
}

// Swapping two output elements swaps their values.
template<class A1, class A2>
constexpr void swap(output_ref<A1> a, output_ref<A2> b) {
  auto t = a.value();
  a = b.value();
  b = std::move(t);
}

template<class Accessor>
struct output_accessor {
  using element_type = typename Accessor::element_type;
  using reference = output_ref<Accessor>;
  using data_handle_type = typename Accessor::data_handle_type;
  using offset_policy = output_accessor<typename Accessor::offset_policy>;

  constexpr output_accessor() = default;
  constexpr explicit output_accessor(const Accessor& a) : nested_(a) {}
  template<class Other>
    requires std::is_constructible_v<Accessor, const Other&>
  constexpr output_accessor(const output_accessor<Other>& other) : nested_(other.nested()) {}

  constexpr reference access(data_handle_type p, std::size_t i) const {
    return reference(nested_, p, i);
  }
  constexpr typename offset_policy::data_handle_type offset(data_handle_type p, std::size_t i) const {
    return nested_.offset(p, i);
  }
  constexpr const Accessor& nested() const noexcept { return nested_; }

private:
  Accessor nested_{};
};

template<class MDS>
inline constexpr bool reference_is_lvalue_v =
  std::is_lvalue_reference_v<typename MDS::reference>;

} // namespace element_access

// The view of an output mdspan that the implementations write to.
template<class MDS>
constexpr auto output_view(MDS m) {
  if constexpr (element_access::reference_is_lvalue_v<MDS>) {
    return m;
  } else {
    using A = element_access::output_accessor<typename MDS::accessor_type>;
    return mdspan<typename A::element_type, typename MDS::extents_type, typename MDS::layout_type, A>(
      m.data_handle(), m.mapping(), A(m.accessor()));
  }
}

// The value of an element: its reference converted to the value type
// (as conjugated_accessor and scaled_accessor read elements).
template<class MDS, class... Indices>
constexpr typename MDS::value_type element_value(const MDS& m, Indices... i) {
  return typename MDS::value_type(m[i...]);
}

// [algorithms.parallel.exceptions]: in a parallel algorithm called with
// one of the standard execution policies, an exception that escapes an
// element access function calls std::terminate. (The algorithms do not
// allocate, so there is no bad_alloc to let through.)
template<class F>
constexpr decltype(auto) call_parallel(F&& f) noexcept {
  return std::forward<F>(f)();
}

} // namespace impl
} // end namespace linalg
} // end inline namespace __p1673_version_0
} // end namespace stdblas

#endif // LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_ELEMENT_ACCESS_HPP_
