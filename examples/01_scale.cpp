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
#include <iostream>
#include <vector>

#ifdef LINALG_HAS_EXECUTION
#  include <execution>
#endif

namespace MdSpan = stdblas;
namespace LinearAlgebra = ::stdblas::linalg;

using MdSpan::mdspan;
using MdSpan::extents;
using MdSpan::dynamic_extent;

int main(int argc, char* argv[]) {
  std::cout << "Scale" << std::endl;
  int N = 40;
  {
    // Create Data
    std::vector<double> x_vec(N);

    // Create and initialize mdspan
    //
    // With CTAD working we could do the following.
    // GCC 11.1 works but some other compilers are buggy.
    //
    // mdspan x(x_vec.data(), N);
    mdspan<double, extents<int, dynamic_extent>> x(x_vec.data(), N);
    for (int i = 0; i < x.extent(0); ++i) {
      x[i] = i;
    }

    // Call linalg::scale x = 2.0*x;
    LinearAlgebra::scale(2.0, x);
#ifdef LINALG_HAS_EXECUTION
    LinearAlgebra::scale(std::execution::par, 2.0, x);
#else
    LinearAlgebra::scale(2.0, x);
#endif

    for (int i = 0; i < x.extent(0); i += 5) {
      std::cout << i << " " << x[i] << std::endl;
    }
  }
}
