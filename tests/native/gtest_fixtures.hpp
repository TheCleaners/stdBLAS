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

#ifndef LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_FIXTURES_HPP_
#define LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_FIXTURES_HPP_

#include "gtest/gtest.h"

// Tests currently use parentheses (e.g., A(i,j))
// for the array access operator,
// instead of square brackets (e.g., A[i,j]).
// This must be defined before including any mdspan headers.

#include "experimental/__p1673_bits/mdspan_backend.hpp"
#include <experimental/linalg>
#include <array>
#include <complex>
#include <vector>


namespace MdSpan = stdblas;
namespace LinearAlgebra = ::stdblas::linalg;

using MdSpan::default_accessor;
using MdSpan::dextents; // not in experimental namespace
using MdSpan::dynamic_extent;
using MdSpan::extents;
using MdSpan::layout_left;
using MdSpan::layout_right;
using MdSpan::layout_stride;
using MdSpan::mdspan;
#if LINALG_HAS_SUBMDSPAN
using MdSpan::full_extent;
using MdSpan::submdspan;
#endif
#if LINALG_HAS_PADDED_LAYOUTS
using MdSpan::layout_left_padded;
using MdSpan::layout_right_padded;
#endif

using dbl_vector_t = mdspan<double, extents<std::size_t, dynamic_extent>>;
using cpx_vector_t = mdspan<std::complex<double>, extents<std::size_t, dynamic_extent>>;
constexpr ptrdiff_t NROWS = 10u;

// 1-norm:   4.6
// inf-norm: 0.9
class unsigned_double_vector : public ::testing::Test {
protected:
  unsigned_double_vector() :
    storage(10),
    v(storage.data(), 10)
  {
    v[0] = 0.5;
    v[1] = 0.2;
    v[2] = 0.1;
    v[3] = 0.4;
    v[4] = 0.8;
    v[5] = 0.7;
    v[6] = 0.3;
    v[7] = 0.5;
    v[8] = 0.2;
    v[9] = 0.9;
  }

  std::vector<double> storage;
  dbl_vector_t v;
}; // end class unsigned_double_vector

// 1-norm:   4.6
// inf-norm: 0.9
class signed_double_vector : public ::testing::Test {
protected:
  signed_double_vector() :
    storage(10),
    v(storage.data(), 10)
  {
    v[0] =  0.5;
    v[1] =  0.2;
    v[2] =  0.1;
    v[3] =  0.4;
    v[4] = -0.8;
    v[5] = -0.7;
    v[6] = -0.3;
    v[7] =  0.5;
    v[8] =  0.2;
    v[9] = -0.9;
  }

  std::vector<double> storage;
  dbl_vector_t v;
}; // end class signed_double_vector

// 1-norm:   3.5188912597625004
// 2-norm:   1.6673332000533068
// inf-norm: 1.063014581273465
class signed_complex_vector : public ::testing::Test {
protected:
  signed_complex_vector() :
    storage(6),
    v(storage.data(), 6)
  {
    v[0] = std::complex<double>( 0.5,  0.2);
    v[1] = std::complex<double>( 0.1,  0.4);
    v[2] = std::complex<double>(-0.8,  0.7);
    v[3] = std::complex<double>(-0.79, -0.711);
    v[4] = std::complex<double>(-0.3,  0.5);
    v[5] = std::complex<double>( 0.2, -0.9);
  }

  std::vector<std::complex<double>> storage;
  cpx_vector_t v;
}; // end class signed_double_vector

#endif //LINALG_INCLUDE_EXPERIMENTAL___P1673_BITS_FIXTURES_HPP_
