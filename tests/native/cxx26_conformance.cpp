// Checks the library against the C++26 [linalg] synopsis and wording:
// every declaration form is called as the standard declares it, with and
// without an execution policy, and the results of the forms whose meaning
// changed late in standardization (P3371: overwriting vs. updating rank
// updates, setup_givens_rotation_result) are checked by value.
// Outputs are filled with 99 first, so a function that accumulates into its
// output instead of overwriting it fails.

// The standard library's own precondition checks are on (libstdc++): a
// call that breaks one of mdspan's preconditions aborts the test.
#ifndef _GLIBCXX_ASSERTIONS
#  define _GLIBCXX_ASSERTIONS 1
#endif

#include "./gtest_fixtures.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>
#if LINALG_HAS_EXECUTION
#  include <execution>
#endif

namespace {

namespace la = ::stdblas::linalg;
using cd = std::complex<double>;

template<class T>
auto vec(std::vector<T>& s) {
  return MdSpan::mdspan<T, dextents<int, 1>>(s.data(), static_cast<int>(s.size()));
}
template<class T>
auto mat(std::vector<T>& s, int rows, int cols) {
  return MdSpan::mdspan<T, dextents<int, 2>>(s.data(), rows, cols);
}

// Calls f() without a policy, then with each standard policy there is.
template<class F>
void with_and_without_policy(F f) {
  f();
#if LINALG_HAS_EXECUTION
  f(std::execution::seq);
  f(std::execution::par);
#endif
}

constexpr double tol = 1e-12;

// True if T can be copy-list-initialized from {}, which the explicit default
// constructors of the tag classes forbid ([linalg.tags]).
template<class T>
concept implicitly_default_constructible = requires { [](T) {}({}); };

TEST(cxx26_conformance, tags_and_layouts) {
  static_assert(!implicitly_default_constructible<la::column_major_t>);
  static_assert(!implicitly_default_constructible<la::row_major_t>);
  static_assert(!implicitly_default_constructible<la::upper_triangle_t>);
  static_assert(!implicitly_default_constructible<la::lower_triangle_t>);
  static_assert(!implicitly_default_constructible<la::implicit_unit_diagonal_t>);
  static_assert(!implicitly_default_constructible<la::explicit_diagonal_t>);
  static_assert(std::is_default_constructible_v<la::column_major_t>);
  static_assert(std::is_same_v<decltype(la::column_major), const la::column_major_t>);
  static_assert(std::is_same_v<decltype(la::row_major), const la::row_major_t>);
  static_assert(std::is_same_v<decltype(la::upper_triangle), const la::upper_triangle_t>);
  static_assert(std::is_same_v<decltype(la::lower_triangle), const la::lower_triangle_t>);
  static_assert(std::is_same_v<decltype(la::implicit_unit_diagonal), const la::implicit_unit_diagonal_t>);
  static_assert(std::is_same_v<decltype(la::explicit_diagonal), const la::explicit_diagonal_t>);

}

// Offsets of the stored triangle in the order [linalg.layout.packed.overview]
// describes: column by column from the top, or row by row from the left.
template<class Triangle, class StorageOrder>
std::vector<std::array<int, 2>> packed_order(int N) {
  constexpr bool upper = std::is_same_v<Triangle, la::upper_triangle_t>;
  std::vector<std::array<int, 2>> order;
  if constexpr (std::is_same_v<StorageOrder, la::column_major_t>) {
    for (int j = 0; j < N; ++j)
      for (int i = upper ? 0 : j; i < (upper ? j + 1 : N); ++i) order.push_back({i, j});
  } else {
    for (int i = 0; i < N; ++i)
      for (int j = upper ? i : 0; j < (upper ? N : i + 1); ++j) order.push_back({i, j});
  }
  return order;
}

template<class Triangle, class StorageOrder>
void check_packed_mapping() {
  using layout = la::layout_blas_packed<Triangle, StorageOrder>;
  using mapping = typename layout::template mapping<dextents<int, 2>>;
  static_assert(std::is_trivially_copyable_v<mapping>);
  static_assert(std::regular<mapping>);
  static_assert(std::is_same_v<typename mapping::layout_type, layout>);
  static_assert(std::is_same_v<typename layout::triangle_type, Triangle>);
  static_assert(std::is_same_v<typename layout::storage_order_type, StorageOrder>);
  static_assert(mapping::is_always_exhaustive());
  static_assert(!mapping::is_always_unique());
  static_assert(layout::template mapping<MdSpan::extents<int, 1, 1>>::is_always_unique());

  for (int N : {0, 1, 2, 5}) {
    mapping m(dextents<int, 2>(N, N));
    EXPECT_EQ(m.required_span_size(), N * (N + 1) / 2);
    EXPECT_EQ(m.is_unique(), N < 2);
    EXPECT_EQ(m.is_strided(), N < 2);
    const auto order = packed_order<Triangle, StorageOrder>(N);
    for (int k = 0; k < static_cast<int>(order.size()); ++k) {
      auto [i, j] = order[k];
      EXPECT_EQ(m(i, j), k) << N << ": (" << i << ", " << j << ")";
      EXPECT_EQ(m(j, i), k) << N << ": mirror of (" << i << ", " << j << ")";
    }
  }
  // Static extents convert to dynamic ones (implicitly) and back (explicitly).
  typename layout::template mapping<MdSpan::extents<int, 3, 3>> ms;
  mapping md = ms;
  EXPECT_EQ(md.extents().extent(0), 3);
  EXPECT_TRUE(md == ms);
  static_assert(!std::is_convertible_v<mapping, decltype(ms)>);
  static_assert(std::is_constructible_v<decltype(ms), mapping>);
}

TEST(cxx26_conformance, layout_blas_packed) {
  check_packed_mapping<la::upper_triangle_t, la::column_major_t>();
  check_packed_mapping<la::upper_triangle_t, la::row_major_t>();
  check_packed_mapping<la::lower_triangle_t, la::column_major_t>();
  check_packed_mapping<la::lower_triangle_t, la::row_major_t>();

  // BLAS SP storage of [1 2 4; 2 3 5; 4 5 6] (upper, column major).
  using packed = la::layout_blas_packed<la::upper_triangle_t, la::column_major_t>;
  std::vector<double> s{1, 2, 3, 4, 5, 6};
  MdSpan::mdspan<double, dextents<int, 2>, packed> P(s.data(), 3, 3);
  EXPECT_EQ((P[1, 2]), 5);
  EXPECT_EQ((P[2, 1]), 5);

  // transposed: the opposite triangle in the opposite order, same storage.
  auto PT = la::transposed(P);
  static_assert(std::is_same_v<typename decltype(PT)::layout_type,
      la::layout_blas_packed<la::lower_triangle_t, la::row_major_t>>);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) EXPECT_EQ((PT[i, j]), (P[j, i]));

  // A packed symmetric matrix as an input.
  std::vector<double> xs{1, 1, 1}, ys(3, 99.0);
  la::symmetric_matrix_vector_product(P, la::upper_triangle, vec(xs), vec(ys));
  EXPECT_EQ(ys, (std::vector<double>{7, 10, 15}));
}

// The symmetric and Hermitian updates take possibly-packed-out-matrix outputs:
// writing into packed storage must give the dense result's triangle.
TEST(cxx26_conformance, updates_into_packed_storage) {
  with_and_without_policy([](auto&&... pol) {
    using upper_packed = la::layout_blas_packed<la::upper_triangle_t, la::column_major_t>;
    using lower_packed = la::layout_blas_packed<la::lower_triangle_t, la::row_major_t>;
    auto packed = [](auto& s, auto layout) {
      using T = typename std::remove_reference_t<decltype(s)>::value_type;
      return MdSpan::mdspan<T, dextents<int, 2>, decltype(layout)>(s.data(), 3, 3);
    };
    std::vector<cd> xs{{1, 1}, {2, 0}, {0, -1}}, ys{{0, 1}, {1, 1}, {3, 0}};
    std::vector<cd> as{{1, 0}, {2, 1}, {0, 2}, {1, -1}, {3, 0}, {1, 1}};  // 3x2
    auto x = vec(xs); auto y = vec(ys); auto A = mat(as, 3, 2);

    auto compare = [](auto P, auto D, bool upper, const char* what) {
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          if (upper ? i <= j : i >= j)
            EXPECT_NEAR(std::abs((P[i, j]) - (D[i, j])), 0.0, tol) << what << " (" << i << ", " << j << ")";
    };
    auto run = [&](auto layout, auto t, bool upper) {
      std::vector<cd> ps(6, cd(99, 99)), ds(9, cd(99, 99));
      auto P = packed(ps, layout); auto D = mat(ds, 3, 3);
      la::symmetric_matrix_rank_1_update(pol..., 2.0, x, P, t);
      la::symmetric_matrix_rank_1_update(pol..., 2.0, x, D, t);
      compare(P, D, upper, "symmetric rank-1");
      la::hermitian_matrix_rank_1_update(pol..., 2.0, x, P, t);
      la::hermitian_matrix_rank_1_update(pol..., 2.0, x, D, t);
      compare(P, D, upper, "hermitian rank-1");
      la::symmetric_matrix_rank_2_update(pol..., x, y, P, t);
      la::symmetric_matrix_rank_2_update(pol..., x, y, D, t);
      compare(P, D, upper, "symmetric rank-2");
      la::hermitian_matrix_rank_2_update(pol..., x, y, P, t);
      la::hermitian_matrix_rank_2_update(pol..., x, y, D, t);
      compare(P, D, upper, "hermitian rank-2");
      la::symmetric_matrix_rank_k_update(pol..., 1.0, A, P, t);
      la::symmetric_matrix_rank_k_update(pol..., 1.0, A, D, t);
      compare(P, D, upper, "symmetric rank-k");
      la::hermitian_matrix_rank_k_update(pol..., 1.0, A, P, t);
      la::hermitian_matrix_rank_k_update(pol..., 1.0, A, D, t);
      compare(P, D, upper, "hermitian rank-k");
      la::symmetric_matrix_rank_2k_update(pol..., A, A, P, t);
      la::symmetric_matrix_rank_2k_update(pol..., A, A, D, t);
      compare(P, D, upper, "symmetric rank-2k");
      la::hermitian_matrix_rank_2k_update(pol..., A, A, P, t);
      la::hermitian_matrix_rank_2k_update(pol..., A, A, D, t);
      compare(P, D, upper, "hermitian rank-2k");
      // Updating forms, reading E from (and writing back into) packed storage.
      la::hermitian_matrix_rank_1_update(pol..., 2.0, x, P, P, t);
      la::hermitian_matrix_rank_1_update(pol..., 2.0, x, D, D, t);
      compare(P, D, upper, "updating hermitian rank-1");
      la::symmetric_matrix_rank_k_update(pol..., 1.0, A, P, P, t);
      la::symmetric_matrix_rank_k_update(pol..., 1.0, A, D, D, t);
      compare(P, D, upper, "updating symmetric rank-k");
    };
    run(upper_packed{}, la::upper_triangle, true);
    run(lower_packed{}, la::lower_triangle, false);
  });
}

TEST(cxx26_conformance, in_place_transformations) {
  std::vector<cd> s{{1, 1}, {2, -1}, {3, 0}, {4, 2}, {5, 5}, {6, -6}};
  auto A = mat(s, 2, 3);

  auto S = la::scaled(2.0, A);
  static_assert(std::is_same_v<typename decltype(S)::accessor_type,
                               la::scaled_accessor<double, default_accessor<cd>>>);
  EXPECT_EQ((S[1, 2]), cd(12, -12));

  auto C = la::conjugated(A);
  static_assert(std::is_same_v<typename decltype(C)::accessor_type,
                               la::conjugated_accessor<default_accessor<cd>>>);
  EXPECT_EQ((C[0, 0]), cd(1, -1));
  // conjugated(conjugated(a)) gives back a's accessor ([linalg.conj.conjugated]).
  static_assert(std::is_same_v<typename decltype(la::conjugated(C))::accessor_type,
                               default_accessor<cd>>);

  auto T = la::transposed(A);
  EXPECT_EQ(T.extent(0), 3);
  EXPECT_EQ((T[2, 1]), (A[1, 2]));
  // transposed of layout_right is layout_left ([linalg.transp.transposed]).
  static_assert(std::is_same_v<typename decltype(T)::layout_type, MdSpan::layout_left>);
  // layout_stride stays layout_stride, and transposing twice gives the original layout.
  static_assert(std::is_same_v<typename decltype(la::transposed(
      MdSpan::mdspan<cd, dextents<int, 2>, MdSpan::layout_stride>{}))::layout_type,
      MdSpan::layout_stride>);
  static_assert(std::is_same_v<typename decltype(la::transposed(T))::layout_type,
                               MdSpan::layout_right>);

  auto H = la::conjugate_transposed(A);
  EXPECT_EQ((H[2, 1]), std::conj(A[1, 2]));
}

TEST(cxx26_conformance, givens) {
  // setup_givens_rotation returns setup_givens_rotation_result and is noexcept.
  static_assert(std::is_same_v<decltype(la::setup_givens_rotation(3.0, 4.0)),
                               la::setup_givens_rotation_result<double>>);
  static_assert(noexcept(la::setup_givens_rotation(3.0, 4.0)));
  static_assert(std::is_same_v<decltype(la::setup_givens_rotation(cd{}, cd{})),
                               la::setup_givens_rotation_result<cd>>);
  static_assert(std::is_same_v<decltype(la::setup_givens_rotation_result<cd>::c), double>);
  static_assert(std::is_same_v<decltype(la::setup_givens_rotation_result<cd>::s), cd>);
  static_assert(std::is_same_v<decltype(la::setup_givens_rotation_result<cd>::r), cd>);

  // [c s; -s c] [a; b] = [r; 0]
  auto [c, s, r] = la::setup_givens_rotation(3.0, 4.0);
  EXPECT_NEAR(c * c + s * s, 1.0, tol);
  EXPECT_NEAR(c * 3.0 + s * 4.0, r, tol);
  EXPECT_NEAR(-s * 3.0 + c * 4.0, 0.0, tol);

  // [c s; -conj(s) c] [a; b] = [r; 0]
  const cd a{1, 2}, b{-3, 1};
  auto [cc, sc, rc] = la::setup_givens_rotation(a, b);
  EXPECT_NEAR(cc * cc + std::norm(sc), 1.0, tol);
  EXPECT_NEAR(std::abs(cc * a + sc * b - rc), 0.0, tol);
  EXPECT_NEAR(std::abs(-std::conj(sc) * a + cc * b), 0.0, tol);

  // Inputs near underflow and overflow take LAPACK's rescaling paths.
  for (double scale : {1e-300, 1e300}) {
    auto [cr, sr, rr] = la::setup_givens_rotation(3.0 * scale, 4.0 * scale);
    EXPECT_NEAR(cr, 0.6, tol) << scale;
    EXPECT_NEAR(sr, 0.8, tol) << scale;
    EXPECT_NEAR(rr / scale, 5.0, tol) << scale;

    const cd as = a * scale, bs = b * scale;
    auto [cz, sz, rz] = la::setup_givens_rotation(as, bs);
    EXPECT_NEAR(cz * cz + std::norm(sz), 1.0, tol) << scale;
    EXPECT_NEAR(std::abs(rz) / scale, std::sqrt(std::norm(a) + std::norm(b)), 1e-10) << scale;
    EXPECT_NEAR(std::abs(-std::conj(sz) * as + cz * bs) / scale, 0.0, tol) << scale;
  }

  with_and_without_policy([&](auto&&... pol) {
    std::vector<double> xs{3, 1}, ys{4, 2};
    la::apply_givens_rotation(pol..., vec(xs), vec(ys), c, s);
    EXPECT_NEAR(xs[0], r, tol);
    EXPECT_NEAR(ys[0], 0.0, tol);

    std::vector<cd> xc{a}, yc{b};
    la::apply_givens_rotation(pol..., vec(xc), vec(yc), cc, sc);
    EXPECT_NEAR(std::abs(xc[0] - rc), 0.0, tol);
    EXPECT_NEAR(std::abs(yc[0]), 0.0, tol);
  });
}

TEST(cxx26_conformance, blas1) {
  with_and_without_policy([](auto&&... pol) {
    std::vector<double> xs{1, -5, 3}, ys{4, 5, 6}, zs(3, 99.0);
    auto x = vec(xs); auto y = vec(ys); auto z = vec(zs);

    la::swap_elements(pol..., x, y);
    EXPECT_EQ(xs[1], 5); EXPECT_EQ(ys[1], -5);
    la::swap_elements(pol..., x, y);

    la::scale(pol..., 2.0, z);
    EXPECT_EQ(zs[0], 198);
    la::copy(pol..., x, z);
    EXPECT_EQ(zs[1], -5);
    la::add(pol..., x, y, z);
    EXPECT_EQ(zs[2], 9);

    static_assert(std::is_same_v<decltype(la::dot(pol..., x, y, 0.0f)), float>);
    EXPECT_EQ(la::dot(pol..., x, y, 1.0), 1 + 4 - 25 + 18);
    EXPECT_EQ(la::dot(pol..., x, y), -3);
    EXPECT_NEAR(la::vector_two_norm(pol..., x), std::sqrt(35.0), tol);
    EXPECT_NEAR(la::vector_two_norm(pol..., x, 0.0), std::sqrt(35.0), tol);
    EXPECT_EQ(la::vector_abs_sum(pol..., x), 9);
    EXPECT_EQ(la::vector_abs_sum(pol..., x, 1.0), 10);

    // vector_idx_abs_max returns InVec::size_type (LWG 4136 wording, post-C++26 draft).
    static_assert(std::is_same_v<decltype(la::vector_idx_abs_max(pol..., x)),
                                 typename decltype(x)::size_type>);
    EXPECT_EQ(la::vector_idx_abs_max(pol..., x), 1u);

    std::vector<cd> us{{1, 1}, {0, 2}}, vs{{2, 0}, {1, -1}};
    // dotc conjugates its first argument: sum conj(u_i) v_i.
    EXPECT_EQ(la::dotc(pol..., vec(us), vec(vs)), cd(1, -1) * cd(2, 0) + cd(0, -2) * cd(1, -1));
    EXPECT_EQ(la::dotc(pol..., vec(us), vec(vs), cd{}), la::dotc(vec(us), vec(vs)));

    std::vector<double> as{1, -2, 3, -4};
    auto A = mat(as, 2, 2);
    EXPECT_NEAR(la::matrix_frob_norm(pol..., A), std::sqrt(30.0), tol);
    EXPECT_NEAR(la::matrix_frob_norm(pol..., A, 0.0), std::sqrt(30.0), tol);
    // Norms with init are sqrt(|init|^2 + sum |a|^2), not init + norm; entries
    // of decreasing magnitude exercise both branches of the rescaling.
    std::vector<double> ds{4, -3, 2, -1}, ws{4, -3};
    EXPECT_NEAR(la::matrix_frob_norm(pol..., mat(ds, 2, 2)), std::sqrt(30.0), tol);
    EXPECT_NEAR(la::matrix_frob_norm(pol..., mat(ds, 2, 2), 5.0), std::sqrt(55.0), tol);
    EXPECT_NEAR(la::vector_two_norm(pol..., vec(ws), 12.0), 13.0, tol);
    std::vector<cd> fz{{3, 4}, {0, -1}};
    EXPECT_NEAR(la::matrix_frob_norm(pol..., mat(fz, 1, 2)), std::sqrt(26.0), tol);
    EXPECT_EQ(la::matrix_one_norm(pol..., A), 6);       // max column sum
    EXPECT_EQ(la::matrix_one_norm(pol..., A, 0.0), 6);
    EXPECT_EQ(la::matrix_inf_norm(pol..., A), 7);       // max row sum
    EXPECT_EQ(la::matrix_inf_norm(pol..., A, 0.0), 7);
  });
}

TEST(cxx26_conformance, blas2_products_and_solves) {
  with_and_without_policy([](auto&&... pol) {
    // A = [1 2; 3 4], x = [1 1]
    std::vector<double> as{1, 2, 3, 4}, xs{1, 1}, es{10, 20}, ys(2, 99.0);
    auto A = mat(as, 2, 2); auto x = vec(xs); auto e = vec(es); auto y = vec(ys);

    la::matrix_vector_product(pol..., A, x, y);
    EXPECT_EQ(ys[0], 3); EXPECT_EQ(ys[1], 7);
    la::matrix_vector_product(pol..., A, x, e, y);
    EXPECT_EQ(ys[0], 13); EXPECT_EQ(ys[1], 27);

    // Symmetric from the upper triangle: [1 2; 2 4]
    la::symmetric_matrix_vector_product(pol..., A, la::upper_triangle, x, y);
    EXPECT_EQ(ys[1], 6);
    la::symmetric_matrix_vector_product(pol..., A, la::upper_triangle, x, e, y);
    EXPECT_EQ(ys[1], 26);

    std::vector<cd> hs{{1, 0}, {0, 1}, {9, 9}, {2, 0}}, hx{{1, 0}, {1, 0}}, he{{1, 0}, {1, 0}}, hy(2, 99.0);
    // Hermitian from the upper triangle: [1 i; -i 2]
    la::hermitian_matrix_vector_product(pol..., mat(hs, 2, 2), la::upper_triangle, vec(hx), vec(hy));
    EXPECT_EQ(hy[1], cd(2, -1));
    la::hermitian_matrix_vector_product(pol..., mat(hs, 2, 2), la::upper_triangle, vec(hx), vec(he), vec(hy));
    EXPECT_EQ(hy[1], cd(3, -1));

    // Lower triangle with explicit diagonal: [1 0; 3 4]
    la::triangular_matrix_vector_product(pol..., A, la::lower_triangle, la::explicit_diagonal, x, y);
    EXPECT_EQ(ys[1], 7);
    la::triangular_matrix_vector_product(pol..., A, la::lower_triangle, la::implicit_unit_diagonal, x, e, y);
    EXPECT_EQ(ys[1], 24);
    std::vector<double> inout{1, 1};
    la::triangular_matrix_vector_product(pol..., A, la::lower_triangle, la::explicit_diagonal, vec(inout));
    EXPECT_EQ(inout[1], 7);

    // Solve [1 0; 3 4] x = [1 7] -> x = [1 1]
    std::vector<double> b{1, 7}, sol(2, 99.0);
    auto divide = [](auto p, auto q) { return p / q; };
    la::triangular_matrix_vector_solve(pol..., A, la::lower_triangle, la::explicit_diagonal, vec(b), vec(sol));
    EXPECT_EQ(sol[1], 1);
    la::triangular_matrix_vector_solve(pol..., A, la::lower_triangle, la::explicit_diagonal, vec(b), vec(sol), divide);
    EXPECT_EQ(sol[1], 1);
    std::vector<double> bb = b;
    la::triangular_matrix_vector_solve(pol..., A, la::lower_triangle, la::explicit_diagonal, vec(bb));
    EXPECT_EQ(bb[1], 1);
    bb = b;
    la::triangular_matrix_vector_solve(pol..., A, la::lower_triangle, la::explicit_diagonal, vec(bb), divide);
    EXPECT_EQ(bb[1], 1);
  });
}

TEST(cxx26_conformance, blas2_rank_updates_overwrite) {
  with_and_without_policy([](auto&&... pol) {
    std::vector<double> xs{1, 2}, ys{3, 4}, es{1, 1, 1, 1}, as(4, 99.0);
    auto x = vec(xs); auto y = vec(ys); auto E = mat(es, 2, 2); auto A = mat(as, 2, 2);

    // A = x y^T  (overwriting)
    la::matrix_rank_1_update(pol..., x, y, A);
    EXPECT_EQ(as[0], 3); EXPECT_EQ(as[3], 8);
    // A = E + x y^T  (updating)
    la::matrix_rank_1_update(pol..., x, y, E, A);
    EXPECT_EQ(as[0], 4); EXPECT_EQ(as[3], 9);

    std::vector<cd> cx{{0, 1}}, cy{{0, 1}}, ce{{1, 0}}, ca(1, 99.0);
    // A = x y^H
    la::matrix_rank_1_update_c(pol..., vec(cx), vec(cy), mat(ca, 1, 1));
    EXPECT_EQ(ca[0], cd(1, 0));
    la::matrix_rank_1_update_c(pol..., vec(cx), vec(cy), mat(ce, 1, 1), mat(ca, 1, 1));
    EXPECT_EQ(ca[0], cd(2, 0));

    // A = alpha x x^T on the upper triangle
    std::ranges::fill(as, 99.0);
    la::symmetric_matrix_rank_1_update(pol..., 2.0, x, A, la::upper_triangle);
    EXPECT_EQ(as[0], 2); EXPECT_EQ(as[1], 4); EXPECT_EQ(as[3], 8);
    la::symmetric_matrix_rank_1_update(pol..., 2.0, x, E, A, la::upper_triangle);
    EXPECT_EQ(as[0], 3); EXPECT_EQ(as[1], 5); EXPECT_EQ(as[3], 9);

    // A = alpha x x^H
    std::vector<cd> hx{{1, 0}, {0, 1}}, he{1, 1, 1, 1}, ha(4, 99.0);
    la::hermitian_matrix_rank_1_update(pol..., 2.0, vec(hx), mat(ha, 2, 2), la::upper_triangle);
    EXPECT_EQ(ha[1], cd(0, -2)); EXPECT_EQ(ha[3], cd(2, 0));
    la::hermitian_matrix_rank_1_update(pol..., 2.0, vec(hx), mat(he, 2, 2), mat(ha, 2, 2), la::upper_triangle);
    EXPECT_EQ(ha[1], cd(1, -2)); EXPECT_EQ(ha[3], cd(3, 0));

    // A = x y^T + y x^T
    std::ranges::fill(as, 99.0);
    la::symmetric_matrix_rank_2_update(pol..., x, y, A, la::upper_triangle);
    EXPECT_EQ(as[0], 6); EXPECT_EQ(as[1], 10); EXPECT_EQ(as[3], 16);
    la::symmetric_matrix_rank_2_update(pol..., x, y, E, A, la::upper_triangle);
    EXPECT_EQ(as[0], 7); EXPECT_EQ(as[1], 11); EXPECT_EQ(as[3], 17);

    // A = x y^H + y x^H
    std::vector<cd> hy{{1, 0}, {1, 0}};
    std::ranges::fill(ha, 99.0);
    la::hermitian_matrix_rank_2_update(pol..., vec(hx), vec(hy), mat(ha, 2, 2), la::upper_triangle);
    EXPECT_EQ(ha[0], cd(2, 0)); EXPECT_EQ(ha[1], cd(1, -1));
    la::hermitian_matrix_rank_2_update(pol..., vec(hx), vec(hy), mat(he, 2, 2), mat(ha, 2, 2), la::upper_triangle);
    EXPECT_EQ(ha[0], cd(3, 0)); EXPECT_EQ(ha[1], cd(2, -1));
  });
}

TEST(cxx26_conformance, blas3) {
  with_and_without_policy([](auto&&... pol) {
    // A = [1 2; 3 4], B = I, E = all ones
    std::vector<double> as{1, 2, 3, 4}, bs{1, 0, 0, 1}, es{1, 1, 1, 1}, cs(4, 99.0);
    auto A = mat(as, 2, 2); auto B = mat(bs, 2, 2); auto E = mat(es, 2, 2); auto C = mat(cs, 2, 2);

    la::matrix_product(pol..., A, B, C);
    EXPECT_EQ(cs[2], 3);
    la::matrix_product(pol..., A, B, E, C);
    EXPECT_EQ(cs[2], 4);

    // symmetric / triangular, A on the left and on the right, with and without E
    la::symmetric_matrix_product(pol..., A, la::upper_triangle, B, C);
    EXPECT_EQ(cs[2], 2);
    la::symmetric_matrix_product(pol..., B, A, la::upper_triangle, C);
    EXPECT_EQ(cs[2], 2);
    la::symmetric_matrix_product(pol..., A, la::upper_triangle, B, E, C);
    EXPECT_EQ(cs[2], 3);
    la::symmetric_matrix_product(pol..., B, A, la::upper_triangle, E, C);
    EXPECT_EQ(cs[2], 3);
    la::triangular_matrix_product(pol..., A, la::lower_triangle, la::explicit_diagonal, B, C);
    EXPECT_EQ(cs[1], 0);
    la::triangular_matrix_product(pol..., B, A, la::lower_triangle, la::explicit_diagonal, C);
    EXPECT_EQ(cs[1], 0);
    la::triangular_matrix_product(pol..., A, la::lower_triangle, la::explicit_diagonal, B, E, C);
    EXPECT_EQ(cs[1], 1);
    la::triangular_matrix_product(pol..., B, A, la::lower_triangle, la::explicit_diagonal, E, C);
    EXPECT_EQ(cs[1], 1);

    std::vector<cd> hs{{1, 0}, {0, 1}, {9, 9}, {2, 0}}, hb{1, 0, 0, 1}, he{1, 1, 1, 1}, hc(4, 99.0);
    auto H = mat(hs, 2, 2); auto HB = mat(hb, 2, 2); auto HE = mat(he, 2, 2); auto HC = mat(hc, 2, 2);
    la::hermitian_matrix_product(pol..., H, la::upper_triangle, HB, HC);
    EXPECT_EQ(hc[2], cd(0, -1));
    la::hermitian_matrix_product(pol..., HB, H, la::upper_triangle, HC);
    EXPECT_EQ(hc[2], cd(0, -1));
    la::hermitian_matrix_product(pol..., H, la::upper_triangle, HB, HE, HC);
    EXPECT_EQ(hc[2], cd(1, -1));
    la::hermitian_matrix_product(pol..., HB, H, la::upper_triangle, HE, HC);
    EXPECT_EQ(hc[2], cd(1, -1));

    // In place: C = tril(A) C  and  C = C tril(A)
    std::vector<double> ip{1, 0, 0, 1};
    la::triangular_matrix_left_product(pol..., A, la::lower_triangle, la::explicit_diagonal, mat(ip, 2, 2));
    EXPECT_EQ(ip[2], 3); EXPECT_EQ(ip[1], 0);
    ip = {1, 0, 0, 1};
    la::triangular_matrix_right_product(pol..., A, la::lower_triangle, la::explicit_diagonal, mat(ip, 2, 2));
    EXPECT_EQ(ip[2], 3); EXPECT_EQ(ip[1], 0);

    // C = alpha A A^T (overwriting) and C = E + alpha A A^T (updating), upper triangle
    std::ranges::fill(cs, 99.0);
    la::symmetric_matrix_rank_k_update(pol..., 1.0, A, C, la::upper_triangle);
    EXPECT_EQ(cs[0], 5); EXPECT_EQ(cs[1], 11); EXPECT_EQ(cs[3], 25);
    la::symmetric_matrix_rank_k_update(pol..., 1.0, A, E, C, la::upper_triangle);
    EXPECT_EQ(cs[0], 6); EXPECT_EQ(cs[1], 12); EXPECT_EQ(cs[3], 26);
    std::ranges::fill(hc, 99.0);
    la::hermitian_matrix_rank_k_update(pol..., 1.0, H, HC, la::upper_triangle);
    EXPECT_EQ(hc[0], cd(2, 0)); EXPECT_EQ(hc[1], cd(9, -7));  // 1 conj(9+9i) + i conj(2)
    la::hermitian_matrix_rank_k_update(pol..., 1.0, H, HE, HC, la::upper_triangle);
    EXPECT_EQ(hc[0], cd(3, 0)); EXPECT_EQ(hc[1], cd(10, -7));

    // C = A B^T + B A^T, with B = I: C = A + A^T
    std::ranges::fill(cs, 99.0);
    la::symmetric_matrix_rank_2k_update(pol..., A, B, C, la::upper_triangle);
    EXPECT_EQ(cs[0], 2); EXPECT_EQ(cs[1], 5); EXPECT_EQ(cs[3], 8);
    la::symmetric_matrix_rank_2k_update(pol..., A, B, E, C, la::upper_triangle);
    EXPECT_EQ(cs[0], 3); EXPECT_EQ(cs[1], 6); EXPECT_EQ(cs[3], 9);
    std::ranges::fill(hc, 99.0);
    la::hermitian_matrix_rank_2k_update(pol..., H, HB, HC, la::upper_triangle);
    EXPECT_EQ(hc[0], cd(2, 0)); EXPECT_EQ(hc[1], cd(9, -8));
    la::hermitian_matrix_rank_2k_update(pol..., H, HB, HE, HC, la::upper_triangle);
    EXPECT_EQ(hc[0], cd(3, 0)); EXPECT_EQ(hc[1], cd(10, -8));

    // Solves with L = [1 0; 3 4]: L X = L gives X = I, and X L = L gives X = I.
    auto divide = [](auto p, auto q) { return p / q; };
    std::vector<double> ls{1, 0, 3, 4}, xs(4, 99.0), io;
    auto L = mat(ls, 2, 2); auto X = mat(xs, 2, 2);
    for (int form = 0; form < 4; ++form) {
      std::ranges::fill(xs, 99.0);
      io = ls;
      switch (form) {
        case 0:
          la::triangular_matrix_matrix_left_solve(pol..., A, la::lower_triangle, la::explicit_diagonal, L, X);
          la::triangular_matrix_matrix_left_solve(pol..., A, la::lower_triangle, la::explicit_diagonal, mat(io, 2, 2));
          break;
        case 1:
          la::triangular_matrix_matrix_left_solve(pol..., A, la::lower_triangle, la::explicit_diagonal, L, X, divide);
          la::triangular_matrix_matrix_left_solve(pol..., A, la::lower_triangle, la::explicit_diagonal, mat(io, 2, 2), divide);
          break;
        case 2:
          la::triangular_matrix_matrix_right_solve(pol..., A, la::lower_triangle, la::explicit_diagonal, L, X);
          la::triangular_matrix_matrix_right_solve(pol..., A, la::lower_triangle, la::explicit_diagonal, mat(io, 2, 2));
          break;
        case 3:
          la::triangular_matrix_matrix_right_solve(pol..., A, la::lower_triangle, la::explicit_diagonal, L, X, divide);
          la::triangular_matrix_matrix_right_solve(pol..., A, la::lower_triangle, la::explicit_diagonal, mat(io, 2, 2), divide);
          break;
      }
      EXPECT_EQ(xs, (std::vector<double>{1, 0, 0, 1})) << "form " << form;
      EXPECT_EQ(io, (std::vector<double>{1, 0, 0, 1})) << "form " << form;
    }
  });
}

// An accessor over const T whose reference is a wider type R: it reads
// more precisely than its value_type ([linalg.algs.blas1.dot] and the
// norms use the references; the two-parameter overloads take their
// result type from value_type).
template<class T, class R>
struct wider_accessor {
  using offset_policy = wider_accessor;
  using element_type = const T;
  using reference = R;
  using data_handle_type = const R*;
  constexpr reference access(data_handle_type p, std::size_t i) const noexcept { return p[i]; }
  constexpr data_handle_type offset(data_handle_type p, std::size_t i) const noexcept { return p + i; }
};

// A writable proxy that counts element accesses: its reference can be
// assigned only as an rvalue, and is neither copyable nor movable.
struct counted_proxy {
  double* p;
  int* accesses;
  counted_proxy(double* p_, int* a) : p(p_), accesses(a) {}
  counted_proxy(const counted_proxy&) = delete;
  counted_proxy& operator=(const counted_proxy&) = delete;
  operator double() const { return *p; }
  const counted_proxy& operator=(double v) const&& { *p = v; return *this; }
};
struct counted_accessor {
  using offset_policy = counted_accessor;
  using element_type = double;
  using reference = counted_proxy;
  using data_handle_type = double*;
  int* accesses = nullptr;
  reference access(data_handle_type p, std::size_t i) const { ++*accesses; return {p + i, accesses}; }
  data_handle_type offset(data_handle_type p, std::size_t i) const { return p + i; }
};

TEST(cxx26_conformance, dot_generalized_sum) {
  // GENERALIZED_SUM(plus<>(), init, ...): with an int init and double
  // terms the partial sums are double; only the result becomes int.
  std::vector<double> x{0.5, 0.5, 0.5, 0.5}, y{1.0, 1.0, 1.0, 1.0};
  with_and_without_policy([&](auto... exec) {
    EXPECT_EQ(la::dot(exec..., vec(x), vec(y), 0), 2);
    EXPECT_EQ(la::dotc(exec..., vec(x), vec(y), 0), 2);
    EXPECT_EQ(la::vector_abs_sum(exec..., vec(x), 0), 2);
  });

  // Remarks: with a more precise Scalar, the terms use its precision.
  std::vector<float> f1{1.0f + 0x1p-23f}, f2{1.0f - 0x1p-23f};
  EXPECT_EQ(la::dot(vec(f1), vec(f2), -1.0), -0x1p-46);
  std::vector<std::complex<float>> c1{{1.0f + 0x1p-23f, 1.0f + 0x1p-23f}},
                                   c2{{1.0f - 0x1p-23f, 1.0f - 0x1p-23f}};
  EXPECT_EQ(la::dot(vec(c1), vec(c2), cd{}), cd(0.0, 2.0 - 0x1p-45));
  EXPECT_EQ(la::dotc(vec(c1), vec(c2), cd{}), cd(2.0 - 0x1p-45, 0.0));

  // A narrower complex init keeps the wider terms' precision.
  std::vector<cd> w1{{1.0, 1.0}, {1.0, 1.0}}, w2{{1.0, 0.0}, {1.0, 0.0}};
  const std::complex<float> init{0x1p24f, 0x1p24f};
  EXPECT_EQ(la::dot(vec(w1), vec(w2), init), std::complex<float>(0x1p24f + 2.0f, 0x1p24f + 2.0f));
}

TEST(cxx26_conformance, results_from_value_types_and_references) {
  // The two-parameter dot's T is decltype(declval<value_type>() * ...),
  // here float, though the references are double.
  const double data[]{1.0 + 0x1p-40, 2.0};
  using V = MdSpan::mdspan<const float, extents<int, 2>, MdSpan::layout_right,
                           wider_accessor<float, double>>;
  const V v(data);
  static_assert(std::is_same_v<decltype(la::dot(v, v)), float>);
  static_assert(std::is_same_v<decltype(la::vector_two_norm(v)), float>);
  static_assert(std::is_same_v<decltype(la::vector_abs_sum(v)), float>);
  // With a double init the double references are used as they are.
  EXPECT_EQ(la::vector_abs_sum(v, 0.0), 3.0 + 0x1p-40);
  EXPECT_EQ(la::dot(v, v, 0.0), (1.0 + 0x1p-40) * (1.0 + 0x1p-40) + 4.0);
}

TEST(cxx26_conformance, matrix_norms_with_complex_init) {
  // The result is init plus the norm, so Scalar may be complex.
  std::vector<cd> a{{3.0, 4.0}, {0.0, 0.0}, {1.0, -1.0}, {-2.0, 0.0}};
  const cd init{1.0, 2.0};
  const cd one = la::matrix_one_norm(mat(a, 2, 2), init);
  const cd inf = la::matrix_inf_norm(mat(a, 2, 2), init);
  EXPECT_NEAR(one.real(), 6.0 + std::sqrt(2.0), tol);
  EXPECT_EQ(one.imag(), 2.0);
  EXPECT_NEAR(inf.real(), 6.0, tol);
  EXPECT_EQ(inf.imag(), 2.0);
}

TEST(cxx26_conformance, two_norms_near_overflow) {
  // sqrt(init^2 + 128 * (2^997)^2) is finite, though init^2 is not.
  std::vector<double> x(128, 0x1p+997);
  const double init = 0x1.fffffffffffcep+1023;
  const double expected = 0x1.fffffffffffeep+1023;
  const double two = la::vector_two_norm(vec(x), init);
  const double frob = la::matrix_frob_norm(mat(x, 1, 128), init);
  EXPECT_TRUE(std::isfinite(two));
  EXPECT_TRUE(std::isfinite(frob));
  // (Within a few ulps: exact enough where a wider type holds the squares,
  // as long double does on x86; the rescaling fallback is a little less.)
  EXPECT_NEAR(two / expected, 1.0, 1e-14);
  EXPECT_NEAR(frob / expected, 1.0, 1e-14);
}

TEST(cxx26_conformance, complex_givens_near_overflow) {
  // r has the phase of a (here real), and no cancellation error from
  // forming it out of the huge b.
  const auto g = la::setup_givens_rotation(cd{1.0, 0.0}, cd{1.7976931146382683e308, 2.696539671957402e304});
  EXPECT_EQ(g.r.imag(), 0.0);
  EXPECT_EQ(g.r.real(), std::numeric_limits<double>::max());
  // The norm of (a, b) overflows, but r's components do not.
  const double component = 0x1.6b4b27c8b7836p+1023;
  const auto h = la::setup_givens_rotation(cd{12.0, 1.0}, cd{component, component});
  EXPECT_TRUE(std::isfinite(h.r.imag()));
  EXPECT_NEAR(h.r.imag() / 0x1.5555555555555p+1020, 1.0, 1e-15);
}

TEST(cxx26_conformance, proxy_outputs) {
  // Outputs need only be assignable: rvalue-only, non-copyable proxies.
  // scale accesses each element once.
  std::vector<double> x{1.0, 2.0, 3.0};
  int accesses = 0;
  using V = MdSpan::mdspan<double, extents<int, 3>, MdSpan::layout_right, counted_accessor>;
  V v(x.data(), V::mapping_type{}, counted_accessor{&accesses});
  la::scale(2.0, v);
  EXPECT_EQ(x, (std::vector<double>{2.0, 4.0, 6.0}));
  EXPECT_EQ(accesses, 3);

  // A solve writing its result through such proxies.
  std::vector<double> a{2.0, 1.0, 0.0, 2.0}, b{4.0, 4.0}, out{0.0, 0.0};
  using W = MdSpan::mdspan<double, extents<int, 2>, MdSpan::layout_right, counted_accessor>;
  la::triangular_matrix_vector_solve(mat(a, 2, 2), la::upper_triangle, la::explicit_diagonal,
                                     vec(b), W(out.data(), W::mapping_type{}, counted_accessor{&accesses}));
  EXPECT_EQ(out, (std::vector<double>{1.0, 2.0}));
}

#if LINALG_HAS_PADDED_LAYOUTS
TEST(cxx26_conformance, transposed_padded_static) {
  // A static padding value (2) different from the padded stride (4): the
  // draft's transposed passes the stride as the padding argument, which
  // the padded mapping's precondition forbids; the same stride is kept.
  using L = MdSpan::layout_left_padded<2>;
  std::vector<double> s(12);
  for (int i = 0; i < 12; ++i) s[i] = i;
  MdSpan::mdspan<double, dextents<int, 2>, L> a(s.data(), L::mapping<dextents<int, 2>>(dextents<int, 2>(3, 3)));
  auto t = la::transposed(a);
  static_assert(std::is_same_v<decltype(t)::layout_type, MdSpan::layout_right_padded<2>>);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      EXPECT_EQ((t[i, j]), (a[j, i]));
}
#endif

} // namespace
