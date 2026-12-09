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

#include <experimental/linalg>
#include <array>
#include <iostream>
#include <vector>

namespace MdSpan = stdblas;
namespace LinearAlgebra = ::stdblas::linalg;

using MdSpan::mdspan;
using MdSpan::extents;
using MdSpan::dynamic_extent;

int main(int argc, char* argv[]) {
  std::cout << "Matrix Vector Product MixedPrec" << std::endl;
  int M = 40;
  {
    // Create Data
    std::vector<float> A_vec(M * 8 * 4);
    std::vector<double> x_vec(M * 4);
    std::vector<double> y_vec(M * 8);

    // Create and initialize mdspan
    mdspan<float, extents<int, dynamic_extent, 8, 4>> A(A_vec.data(), M);
    mdspan<double, extents<int, 4, dynamic_extent>> x(x_vec.data(), M);
    mdspan<double, extents<int, dynamic_extent, 8>> y(y_vec.data(), M);
    for (int m = 0; m < A.extent(0); ++m) {
      for (int i = 0; i < A.extent(1); ++i) {
        for (int j = 0; j < A.extent(2); ++j) {
          A[m,i,j] = 1000.0 * m + 100.0 * i + j;
        }
      }
    }
    for (int i = 0; i < x.extent(0); ++i) {
      for (int m = 0; m < x.extent(1); ++m) {
        x[i,m] = 33.0 * i + 0.33 * m;
      }
    }
    for (int m = 0; m < y.extent(0); ++m) {
      for (int i = 0; i < y.extent(1); ++i) {
        y[m,i] = 33.0 * m + 0.33 * i;
      }
    }

    for (int m = 0; m < M; ++m) {
#if LINALG_HAS_SUBMDSPAN
      using MdSpan::full_extent;
      auto A_m = MdSpan::submdspan(A, m, full_extent, full_extent);
      auto x_m = MdSpan::submdspan(x, full_extent, m);
      auto y_m = MdSpan::submdspan(y, m, full_extent);
#else
      // Without submdspan (C++26), take the same slices by hand. A and y are
      // row-major, so A[m, :, :] and y[m, :] are contiguous; x[:, m] steps
      // over a whole row of x per element.
      mdspan<float, extents<int, 8, 4>> A_m(&A[m, 0, 0]);
      mdspan<double, extents<int, 4>, MdSpan::layout_stride> x_m(
        &x[0, m], {extents<int, 4>{}, std::array{static_cast<int>(x.stride(0))}});
      mdspan<double, extents<int, 8>> y_m(&y[m, 0]);
#endif
      // y_m = A * x_m
      LinearAlgebra::matrix_vector_product(A_m, x_m, y_m);
    }

    for (int i = 0; i < y.extent(0); i += 5) {
      std::cout << i << " " << y[i,1] << std::endl;
    }
  }
}
