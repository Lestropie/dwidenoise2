/* Required Notice: Copyright (c) 2026 Robert E. Smith <robert.smith@florey.edu.au>;
 * Required Notice: The Florey Institute of Neuroscience and Mental Health.
 *
 * Licensed under the PolyForm Noncommercial License 1.0.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at:
 *
 *     https://polyformproject.org/licenses/noncommercial/1.0.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * either express or implied.
 * See the License of the specific language
 * governing permissions and limitations under the License.
 */

// Self-contained unit test for the assembly and solution of the least-squares fill of a noise level
//   map (Denoise::NoiseFill), below the level of condition_noise_map.
//
// What is asserted, and why each matters:
//
//   1. The assembled system is the energy. Every entry of A and b is recovered from a brute-force
//      evaluation of the energy, written term by term from its definition with natural boundary
//      conditions and sharing nothing with the assembly: A_rs = (E(e_r + e_s) - E(e_r) - E(e_s) +
//      E(0)) / 2 and b_r = (E(-e_r) - E(e_r)) / 4, since E(u) = u^T A u - 2 b^T u + const. This
//      pins the stencils, their weights and spacings, and the omission of every term that a face
//      truncates.
//   2. A is symmetric bit for bit, and positive definite, including for data confined to one plane
//      at a very large length scale, where the thin-plate term alone is singular.
//   3. The multigrid-preconditioned solve agrees with a direct sparse Cholesky solution of the same
//      system, on grids large enough to build several levels, on degenerate grids one or two voxels
//      thick, and at a hole fraction approaching one.
//   4. A solve stopped short by its iteration limit reports non-convergence, and its finite iterate
//      is accepted by condition_noise_map rather than rejected.
//   5. At the largest admitted length scale (see max_noise_fill_length_scale_ratio), A is still
//      finite, symmetric bit for bit and positive definite in double precision (dense Cholesky
//      succeeds) for the most degenerate data: a single voxel, a single line and a single plane, on
//      small anisotropic grids so that the finest spacing is the binding one. On these grids the
//      bound on l / h is the one that binds.
//   6. condition_noise_map rejects a length scale beyond the admitted bound with an Exception,
//      before any system is formed: just beyond it, at the bound on l / h alone where that is not
//      the binding one, and where l^2 would overflow. A system that was formed would fail the debug
//      assertion in assemble() that every entry of A is finite, aborting this executable rather
//      than reporting a check.
//   7. On grids with one long axis the bound on the product of l / h and E / h is the binding one,
//      and at the largest length scale it admits the same degenerate data still give an operator
//      that is positive definite in double precision. Here a sparse Cholesky factorisation must
//      succeed, an LDL^T factorisation must have no non-positive pivot, and the quadratic form of A
//      at the affine field that vanishes on the data must be positive. That field is the direction
//      the thin-plate term annihilates in exact arithmetic, so its quadratic form under A, minus
//      that under the membrane-only operator, is pure rounding error. Accumulated in double-double
//      arithmetic, that rounding error must be less than a tenth of the membrane part.
//
// A plain executable whose non-zero exit status indicates failure, following
//   testing/unit_tests/noise_conditioning.cpp.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include "algo/loop.h"
#include "denoise/denoise.h"
#include "denoise/noise_fill.h"
#include "exception.h"
#include "header.h"
#include "image.h"
#include "mrtrix.h"
#include "types.h"

using MR::default_type;
using MR::Denoise::NoiseFillParameters;
using MR::Denoise::NoiseFill::grid_size_type;
using MR::Denoise::NoiseFill::grid_spacing_type;

namespace {

int failures = 0;

void check(const bool condition, const std::string &message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    ++failures;
  }
}

constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

size_t canonical(const grid_size_type &size, const ssize_t i, const ssize_t j, const ssize_t k) {
  return size_t(i + size[0] * (j + size[1] * k));
}

// The energy of a complete field u, from its definition. Every term whose voxels all lie within the
//   grid is included, data-only terms too: they are constants, and cancel in the differences taken
//   from this function.
double brute_force_energy(const std::vector<double> &u,
                          const grid_size_type &size,
                          const grid_spacing_type &h,
                          const double l) {
  const auto value = [&](const std::array<ssize_t, 3> &p) { return u[canonical(size, p[0], p[1], p[2])]; };
  const auto inside = [&](const std::array<ssize_t, 3> &p) {
    return p[0] >= 0 && p[0] < size[0] && p[1] >= 0 && p[1] < size[1] && p[2] >= 0 && p[2] < size[2];
  };
  double membrane = 0.0, pure = 0.0, mixed = 0.0;
  for (ssize_t k = 0; k != size[2]; ++k) {
    for (ssize_t j = 0; j != size[1]; ++j) {
      for (ssize_t i = 0; i != size[0]; ++i) {
        const std::array<ssize_t, 3> p{i, j, k};
        for (size_t a = 0; a != 3; ++a) {
          std::array<ssize_t, 3> plus = p, minus = p;
          ++plus[a];
          --minus[a];
          if (inside(plus))
            membrane += std::pow((value(plus) - value(p)) / h[a], 2);
          if (inside(plus) && inside(minus))
            pure += std::pow((value(minus) - 2.0 * value(p) + value(plus)) / (h[a] * h[a]), 2);
          for (size_t b = a + 1; b != 3; ++b) {
            std::array<ssize_t, 3> pb = p, pab = plus;
            ++pb[b];
            ++pab[b];
            if (inside(pab))
              mixed += std::pow((value(pab) - value(plus) - value(pb) + value(p)) / (h[a] * h[b]), 2);
          }
        }
      }
    }
  }
  return membrane + l * l * (pure + 2.0 * mixed);
}

std::vector<double> random_field(const grid_size_type &size, const double hole_fraction, std::mt19937_64 &rng) {
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  std::vector<double> x(size_t(size[0] * size[1] * size[2]));
  for (double &value : x)
    value = uniform(rng) < hole_fraction ? NaN : -1.0 + 3.0 * uniform(rng);
  return x;
}

// 1. The assembled system is the energy.
void test_assembly_is_energy() {
  std::fprintf(stderr, "\n-- the assembled system reproduces the brute-force energy --\n");
  std::mt19937_64 rng(20261015);
  const grid_size_type size{5, 4, 6};
  const grid_spacing_type spacing{1.25, 0.8, 2.1};
  const std::vector<double> x = random_field(size, 0.35, rng);
  for (const double l : {0.0, 1.7, 13.0}) {
    const MR::Denoise::NoiseFill::System system = MR::Denoise::NoiseFill::assemble(x, size, spacing, l);
    const size_t n = system.unknowns.size();
    const auto energy = [&](const Eigen::VectorXd &u_H) {
      std::vector<double> u = x;
      for (size_t r = 0; r != n; ++r)
        u[system.unknowns[r]] = u_H[Eigen::Index(r)];
      return brute_force_energy(u, size, spacing, l);
    };
    const Eigen::MatrixXd A = Eigen::MatrixXd(system.A);
    const double E0 = energy(Eigen::VectorXd::Zero(Eigen::Index(n)));
    double scale = 0.0;
    double worst_A = 0.0;
    double worst_b = 0.0;
    for (size_t r = 0; r != n; ++r) {
      Eigen::VectorXd er = Eigen::VectorXd::Zero(Eigen::Index(n));
      er[Eigen::Index(r)] = 1.0;
      const double Er = energy(er);
      worst_b = std::max(worst_b, std::fabs((energy(-er) - Er) / 4.0 - system.b[Eigen::Index(r)]));
      for (size_t s = 0; s != n; ++s) {
        Eigen::VectorXd es = Eigen::VectorXd::Zero(Eigen::Index(n));
        es[Eigen::Index(s)] = 1.0;
        const double expected = 0.5 * (energy(er + es) - Er - energy(es) + E0);
        worst_A = std::max(worst_A, std::fabs(expected - A(Eigen::Index(r), Eigen::Index(s))));
        scale = std::max(scale, std::fabs(expected));
      }
    }
    std::fprintf(stderr,
                 "   l %g mm: %zu unknowns; largest |A_rs| %.4g; worst error in A %.3g, in b %.3g\n",
                 l,
                 n,
                 scale,
                 worst_A,
                 worst_b);
    check(n > 0, "the test field does contain holes");
    check(worst_A <= 1e-9 * scale, "every entry of A is the second difference of the energy (l " + MR::str(l) + " mm)");
    check(worst_b <= 1e-9 * std::max(1.0, scale),
          "every entry of b is the first difference of the energy (l " + MR::str(l) + " mm)");
  }
}

// 2. Symmetry and positive definiteness.
void test_symmetric_positive_definite() {
  std::fprintf(stderr, "\n-- the reduced operator is symmetric bit for bit, and positive definite --\n");
  std::mt19937_64 rng(20261016);
  const grid_size_type size{9, 7, 8};
  const grid_spacing_type spacing{1.0, 1.5, 2.5};
  const std::vector<double> random = random_field(size, 0.5, rng);
  std::vector<double> plane(size_t(size[0] * size[1] * size[2]), NaN);
  for (ssize_t j = 0; j != size[1]; ++j)
    for (ssize_t i = 0; i != size[0]; ++i)
      plane[canonical(size, i, j, 0)] = 0.1 * double(i) - 0.2 * double(j);
  for (const auto &[name, x] : {std::pair<std::string, const std::vector<double> &>{"random holes", random},
                                std::pair<std::string, const std::vector<double> &>{"data on one face plane", plane}}) {
    for (const double l : {0.0, 4.0, 1000.0}) {
      const MR::Denoise::NoiseFill::System system = MR::Denoise::NoiseFill::assemble(x, size, spacing, l);
      const Eigen::SparseMatrix<double> At = system.A.transpose();
      const Eigen::MatrixXd A = Eigen::MatrixXd(system.A);
      const Eigen::MatrixXd A_transpose = Eigen::MatrixXd(At);
      const std::string label = " (" + name + ", l " + MR::str(l) + " mm)";
      check((A.array() == A_transpose.array()).all(), "A is symmetric bit for bit" + label);
      const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(A, Eigen::EigenvaluesOnly);
      const double lambda_min = eig.eigenvalues().minCoeff();
      const double lambda_max = eig.eigenvalues().maxCoeff();
      std::fprintf(stderr,
                   "  %s: %zu unknowns; eigenvalues of A in [%.3g, %.3g]\n",
                   label.c_str(),
                   system.unknowns.size(),
                   lambda_min,
                   lambda_max);
      check(lambda_min > 1e-12 * lambda_max, "A is positive definite" + label);
    }
  }
}

// The solve of the assembled system by sparse Cholesky, as an independent reference.
std::vector<double> direct_fill(const std::vector<double> &x,
                                const grid_size_type &size,
                                const grid_spacing_type &spacing,
                                const double l) {
  const MR::Denoise::NoiseFill::System system = MR::Denoise::NoiseFill::assemble(x, size, spacing, l);
  std::vector<double> out = x;
  if (system.unknowns.empty())
    return out;
  Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> llt(system.A);
  const Eigen::VectorXd u = llt.solve(system.b);
  for (size_t r = 0; r != system.unknowns.size(); ++r)
    out[system.unknowns[r]] = u[Eigen::Index(r)];
  return out;
}

// 3. The iterative solve against the direct one.
void test_solve_matches_direct() {
  std::fprintf(stderr, "\n-- the preconditioned solve agrees with a direct solve --\n");
  std::mt19937_64 rng(20261017);
  struct Case {
    std::string name;
    grid_size_type size;
    grid_spacing_type spacing;
    double hole_fraction;
    size_t min_levels;
  };
  const std::vector<Case> cases{
      {"random holes, several levels", {26, 22, 17}, {1.0, 1.5, 2.5}, 0.6, 2},
      {"nearly all holes, several levels", {30, 24, 12}, {2.0, 2.0, 2.5}, 0.995, 2},
      {"a single row", {6000, 1, 1}, {1.5, 1.0, 1.0}, 0.7, 2},
      {"a slab two voxels thick", {40, 37, 2}, {1.0, 1.25, 3.0}, 0.7, 2},
      {"a column one voxel wide", {1, 2, 3000}, {1.0, 1.0, 0.5}, 0.8, 2},
      {"a small grid, solved on one level", {7, 6, 5}, {1.0, 1.5, 2.0}, 0.5, 1},
      {"one voxel of data", {3, 3, 3}, {1.0, 1.0, 1.0}, 2.0, 1},
  };
  for (const Case &test : cases) {
    std::vector<double> x = random_field(test.size, test.hole_fraction, rng);
    if (std::none_of(x.begin(), x.end(), [](const double value) { return std::isfinite(value); }))
      x[x.size() / 2] = 0.75;
    for (const double l : {0.0, 10.0}) {
      NoiseFillParameters parameters;
      parameters.length_scale = l;
      parameters.tolerance = 1e-12;
      std::vector<double> iterative = x;
      const MR::Denoise::NoiseFill::Report report =
          MR::Denoise::NoiseFill::solve(iterative, test.size, test.spacing, parameters);
      const std::vector<double> direct = direct_fill(x, test.size, test.spacing, l);
      double worst = 0.0;
      bool data_untouched = true;
      for (size_t v = 0; v != x.size(); ++v) {
        worst = std::max(worst, std::fabs(iterative[v] - direct[v]));
        if (std::isfinite(x[v]) && iterative[v] != x[v])
          data_untouched = false;
      }
      const std::string label = " (" + test.name + ", l " + MR::str(l) + " mm)";
      std::fprintf(stderr,
                   "  %s: %zu unknowns, %zu level(s), %zd iteration(s), residual %.3g; worst |u - u_direct| %.3g\n",
                   label.c_str(),
                   report.unknowns,
                   report.levels,
                   report.iterations,
                   report.error,
                   worst);
      check(report.converged && report.multigrid, "the solve converges with the multigrid preconditioner" + label);
      check(report.levels >= test.min_levels, "the multigrid hierarchy has the expected depth" + label);
      check(worst <= 1e-8, "the iterative solution is the direct solution" + label);
      check(data_untouched, "the data are returned bit for bit" + label);
    }
  }
}

// 4. Non-convergence.
void test_non_convergence() {
  std::fprintf(stderr, "\n-- a solve stopped by its iteration limit --\n");
  std::mt19937_64 rng(20261018);
  const grid_size_type size{30, 28, 20};
  const grid_spacing_type spacing{2.0, 2.0, 2.5};
  std::vector<double> x(size_t(size[0] * size[1] * size[2]), NaN);
  for (ssize_t k = 0; k != size[2]; ++k)
    for (ssize_t j = 0; j != size[1]; ++j)
      for (ssize_t i = 0; i != 8; ++i)
        x[canonical(size, i, j, k)] = 0.5 + 0.03 * double(i) + 0.01 * std::sin(double(j * k));
  NoiseFillParameters parameters;
  parameters.length_scale = 40.0;
  parameters.tolerance = 1e-14;
  parameters.max_iterations = 1;
  std::vector<double> y = x;
  const MR::Denoise::NoiseFill::Report report = MR::Denoise::NoiseFill::solve(y, size, spacing, parameters);
  std::fprintf(stderr,
               "   %zu unknowns: %zd iteration(s), relative residual %.3g, converged %d\n",
               report.unknowns,
               report.iterations,
               report.error,
               int(report.converged));
  check(!report.converged, "a solve stopped after one iteration short of its tolerance reports non-convergence");
  check(report.iterations == 1, "the iteration limit is honoured");
  check(std::all_of(y.begin(), y.end(), [](const double value) { return std::isfinite(value); }),
        "the unconverged iterate is finite at every voxel");

  // The same through condition_noise_map: a WARN, and the iterate is used.
  MR::Header H;
  H.ndim() = 3;
  for (size_t axis = 0; axis != 3; ++axis) {
    H.size(axis) = size[axis];
    H.spacing(axis) = spacing[axis];
    H.stride(axis) = ssize_t(axis) + 1;
  }
  H.transform().setIdentity();
  H.datatype() = MR::DataType::from<float>();
  MR::Image<float> map = MR::Image<float>::scratch(H, "unconverged fill test map");
  for (auto l = MR::Loop(map)(map); l; ++l) {
    const double value = x[canonical(size, map.index(0), map.index(1), map.index(2))];
    map.value() = std::isfinite(value) ? float(std::exp(0.5 * value)) : std::numeric_limits<float>::quiet_NaN();
  }
  bool threw = false;
  MR::Image<float> out;
  try {
    out = MR::Denoise::condition_noise_map(map,
                                           MR::Denoise::noise_impute_type::NONE,
                                           MR::Denoise::noise_pad_type::PAD,
                                           0.0,
                                           nullptr,
                                           nullptr,
                                           MR::Denoise::noise_unfilled_type::THROW,
                                           "unconverged fill test map",
                                           parameters);
  } catch (MR::Exception &) {
    threw = true;
  }
  check(!threw, "an unconverged but finite fill does not throw");
  if (!threw) {
    bool valid = true;
    for (auto l = MR::Loop(out)(out); l; ++l)
      valid = valid && MR::Denoise::noise_level_is_valid(out.value());
    check(valid, "and the map it returns is valid at every voxel");
  }
}

MR::Header make_header(const grid_size_type &size, const grid_spacing_type &spacing) {
  MR::Header H;
  H.ndim() = 3;
  for (size_t axis = 0; axis != 3; ++axis) {
    H.size(axis) = size[axis];
    H.spacing(axis) = spacing[axis];
    H.stride(axis) = ssize_t(axis) + 1;
  }
  H.transform().setIdentity();
  H.datatype() = MR::DataType::from<float>();
  return H;
}

MR::Image<float> map_from_log(const MR::Header &H, const std::vector<double> &x) {
  const grid_size_type size{H.size(0), H.size(1), H.size(2)};
  MR::Image<float> map = MR::Image<float>::scratch(H, "length scale bound test map");
  for (auto l = MR::Loop(map)(map); l; ++l) {
    const double value = x[canonical(size, map.index(0), map.index(1), map.index(2))];
    map.value() = std::isfinite(value) ? float(std::exp(0.5 * value)) : std::numeric_limits<float>::quiet_NaN();
  }
  return map;
}

struct DegenerateCase {
  std::string name;
  grid_size_type size;
  grid_spacing_type spacing;
  std::vector<double> x;
};

// Data confined to a single voxel, a single line and a single plane, each on two anisotropic grids
//   whose finest spacing lies along different axes.
std::vector<DegenerateCase> degenerate_cases() {
  std::vector<DegenerateCase> cases;
  for (const grid_spacing_type &spacing : {grid_spacing_type{1.0, 1.3, 2.0}, grid_spacing_type{2.5, 1.5, 0.8}}) {
    const std::string grid =
        " (spacing " + MR::str(spacing[0], 3) + ", " + MR::str(spacing[1], 3) + ", " + MR::str(spacing[2], 3) + " mm)";
    {
      DegenerateCase c{"single datum at a corner" + grid, {5, 5, 5}, spacing, {}};
      c.x.assign(size_t(5 * 5 * 5), NaN);
      c.x[0] = 0.7;
      cases.push_back(c);
    }
    {
      DegenerateCase c{"data on face plane k = 0 only" + grid, {6, 6, 6}, spacing, {}};
      c.x.assign(size_t(6 * 6 * 6), NaN);
      for (ssize_t j = 0; j != 6; ++j)
        for (ssize_t i = 0; i != 6; ++i)
          c.x[canonical(c.size, i, j, 0)] = 0.1 * double(i) - 0.2 * double(j);
      cases.push_back(c);
    }
    {
      DegenerateCase c{"data on the single line (i, 0, 0)" + grid, {6, 6, 6}, spacing, {}};
      c.x.assign(size_t(6 * 6 * 6), NaN);
      for (ssize_t i = 0; i != 6; ++i)
        c.x[canonical(c.size, i, 0, 0)] = 0.1 * double(i);
      cases.push_back(c);
    }
  }
  return cases;
}

default_type finest(const grid_spacing_type &spacing) { return std::min({spacing[0], spacing[1], spacing[2]}); }

// The largest length scale admitted for a fill solved on a grid of the given size, evaluated in the
//   same order of operations as in condition_noise_map, so that the comparison at the bound is exact.
default_type largest_admitted_length_scale(const grid_size_type &size, const grid_spacing_type &spacing) {
  const default_type h = finest(spacing);
  default_type extent = 0.0;
  for (size_t axis = 0; axis != 3; ++axis)
    extent = std::max(extent, default_type(size[axis]) * spacing[axis]);
  return h * std::min(MR::Denoise::max_noise_fill_length_scale_ratio,
                      MR::Denoise::max_noise_fill_scale_extent_product * h / extent);
}

// The grid that condition_noise_map pads a map of the given size to, with noise_pad_type::PAD and
//   no coverage header: two voxels either side.
grid_size_type padded(const grid_size_type &size) { return {size[0] + 4, size[1] + 4, size[2] + 4}; }

// 5. The operator at the largest admitted length scale.
void test_largest_admitted_length_scale() {
  std::fprintf(stderr, "\n-- the reduced operator at the largest admitted length scale --\n");
  for (const DegenerateCase &c : degenerate_cases()) {
    const double l = largest_admitted_length_scale(c.size, c.spacing);
    check(l == MR::Denoise::max_noise_fill_length_scale_ratio * finest(c.spacing),
          "on a small grid the bound on l / h is the binding one (" + c.name + ")");
    const MR::Denoise::NoiseFill::System system = MR::Denoise::NoiseFill::assemble(c.x, c.size, c.spacing, l);
    const Eigen::MatrixXd A = Eigen::MatrixXd(system.A);
    const Eigen::MatrixXd A_transpose = Eigen::MatrixXd(Eigen::SparseMatrix<double>(system.A.transpose()));
    const std::string label = " (" + c.name + ", l " + MR::str(l) + " mm)";
    const bool finite = A.allFinite() && system.b.allFinite();
    check(finite, "A and b are finite" + label);
    check((A.array() == A_transpose.array()).all(), "A is symmetric bit for bit" + label);
    const Eigen::LLT<Eigen::MatrixXd> llt(A);
    check(llt.info() == Eigen::Success, "the Cholesky factorisation of A succeeds" + label);
    if (finite) {
      const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(A, Eigen::EigenvaluesOnly);
      std::fprintf(stderr,
                   "  %s: %zu unknowns; Cholesky %s; eigenvalues of A in [%.3g, %.3g]\n",
                   label.c_str(),
                   system.unknowns.size(),
                   llt.info() == Eigen::Success ? "succeeds" : "FAILS",
                   eig.eigenvalues().minCoeff(),
                   eig.eigenvalues().maxCoeff());
    }
  }
}

// A grid with one long axis, holding data on a single voxel at a corner, on the single line
//   (i, 0, 0) or on the face plane k = 0 only.
DegenerateCase long_grid_case(const std::string &kind, const grid_size_type &size, const grid_spacing_type &spacing) {
  DegenerateCase c{"data " + kind + " on " + MR::str(size[0]) + "x" + MR::str(size[1]) + "x" + MR::str(size[2]) +
                       " (spacing " + MR::str(spacing[0], 3) + ", " + MR::str(spacing[1], 3) + ", " +
                       MR::str(spacing[2], 3) + " mm)",
                   size,
                   spacing,
                   {}};
  c.x.assign(size_t(size[0] * size[1] * size[2]), NaN);
  for (ssize_t j = 0; j != size[1]; ++j)
    for (ssize_t i = 0; i != size[0]; ++i) {
      const bool data = kind == "at a corner" ? (i == 0 && j == 0) : kind == "on a line" ? (j == 0) : true;
      if (data)
        c.x[canonical(size, i, j, 0)] = 0.1 * double(i) - 0.05 * double(j) + 0.3;
    }
  return c;
}

// 6. condition_noise_map enforces the bound.
void test_length_scale_bound() {
  std::fprintf(stderr, "\n-- condition_noise_map rejects a length scale beyond the admitted bound --\n");
  const std::vector<DegenerateCase> cases = degenerate_cases();
  // On the small grids the bound on l / h binds; on the long one the bound on the product with E / h
  //   does, and the length scale admitted on a small grid is far beyond it.
  const DegenerateCase long_case = long_grid_case("at a corner", {9, 9, 1500}, {2.3, 2.3, 2.3});
  for (const DegenerateCase &c : {cases[1], cases[4], long_case}) {
    const MR::Header H = make_header(c.size, c.spacing);
    const double bound = largest_admitted_length_scale(padded(c.size), c.spacing);
    const double ratio_bound = MR::Denoise::max_noise_fill_length_scale_ratio * finest(c.spacing);
    std::vector<double> length_scales{
        bound, std::nextafter(bound, std::numeric_limits<double>::infinity()), 2.0 * bound, 1e160};
    if (ratio_bound > bound)
      length_scales.push_back(ratio_bound);
    for (const double l : length_scales) {
      MR::Image<float> map = map_from_log(H, c.x);
      NoiseFillParameters parameters;
      parameters.length_scale = l;
      bool threw = false;
      MR::Image<float> out;
      try {
        out = MR::Denoise::condition_noise_map(map,
                                               MR::Denoise::noise_impute_type::NONE,
                                               MR::Denoise::noise_pad_type::PAD,
                                               0.0,
                                               nullptr,
                                               nullptr,
                                               MR::Denoise::noise_unfilled_type::THROW,
                                               "length scale bound test map",
                                               parameters);
      } catch (MR::Exception &) {
        threw = true;
      }
      const std::string label = " (" + c.name + ", l " + MR::str(l, 17) + " mm, bound " + MR::str(bound) + " mm)";
      std::fprintf(stderr, "  %s: %s\n", label.c_str(), threw ? "Exception" : "accepted");
      if (l <= bound) {
        check(!threw, "a length scale at the bound is accepted" + label);
        if (!threw) {
          bool valid = true;
          for (auto v = MR::Loop(out)(out); v; ++v)
            valid = valid && MR::Denoise::noise_level_is_valid(out.value());
          check(valid, "and the map it returns is valid at every voxel" + label);
        }
      } else {
        check(threw, "a length scale beyond the bound throws an Exception" + label);
      }
    }
  }
}

// v^T A v, accumulated in double-double arithmetic: each product is formed exactly to within a
//   relative 2^-104 or so by fused multiply-add, and summed with error-free transformations, so that
//   the sign and leading digits survive the cancellation between entries of order l^2 / h^4 and a
//   result of order 1 / E^2.
double quadratic_form(const Eigen::SparseMatrix<double> &A, const std::vector<double> &v) {
  double sum = 0.0, compensation = 0.0;
  for (Eigen::Index column = 0; column != A.outerSize(); ++column) {
    for (Eigen::SparseMatrix<double>::InnerIterator entry(A, column); entry; ++entry) {
      const double left = v[size_t(entry.row())];
      const double right = v[size_t(entry.col())];
      const double partial = left * entry.value();
      const double partial_error = std::fma(left, entry.value(), -partial);
      const double product = partial * right;
      const double product_error = std::fma(partial, right, -product) + partial_error * right;
      const double total = sum + product;
      const double recovered = total - sum;
      compensation += (sum - (total - recovered)) + (product - recovered) + product_error;
      sum = total;
    }
  }
  return sum + compensation;
}

// 7. The operator at the largest admitted length scale on grids with one long axis.
void test_long_grids() {
  std::fprintf(stderr, "\n-- the reduced operator at the largest admitted length scale on long grids --\n");
  std::vector<DegenerateCase> cases;
  for (const std::string kind : {"at a corner", "on a line", "on a plane"}) {
    cases.push_back(long_grid_case(kind, {9, 9, 1500}, {2.3, 2.3, 2.3}));
    cases.push_back(long_grid_case(kind, {5, 5, 3000}, {0.9, 1.1, 1.3}));
  }
  for (const DegenerateCase &c : cases) {
    // The bound for any map whose padded grid is this one.
    const double l = largest_admitted_length_scale(c.size, c.spacing);
    const std::string label = " (" + c.name + ", l " + MR::str(l) + " mm)";
    check(l < MR::Denoise::max_noise_fill_length_scale_ratio * finest(c.spacing),
          "on a long grid the bound on the product of l / h and E / h is the binding one" + label);
    const MR::Denoise::NoiseFill::System system = MR::Denoise::NoiseFill::assemble(c.x, c.size, c.spacing, l);
    const MR::Denoise::NoiseFill::System membrane = MR::Denoise::NoiseFill::assemble(c.x, c.size, c.spacing, 0.0);
    const Eigen::SparseMatrix<double> &A = system.A;
    check(Eigen::Map<const Eigen::VectorXd>(A.valuePtr(), A.nonZeros()).allFinite() && system.b.allFinite(),
          "A and b are finite" + label);
    const Eigen::SparseMatrix<double> A_transpose(A.transpose());
    bool symmetric = A.nonZeros() == A_transpose.nonZeros();
    for (Eigen::Index n = 0; symmetric && n <= A.outerSize(); ++n)
      symmetric = A.outerIndexPtr()[n] == A_transpose.outerIndexPtr()[n];
    for (Eigen::Index n = 0; symmetric && n != A.nonZeros(); ++n)
      symmetric =
          A.innerIndexPtr()[n] == A_transpose.innerIndexPtr()[n] && A.valuePtr()[n] == A_transpose.valuePtr()[n];
    check(symmetric, "A is symmetric bit for bit" + label);
    const Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> llt(A);
    check(llt.info() == Eigen::Success, "the sparse Cholesky factorisation of A succeeds" + label);
    const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(A);
    const bool ldlt_success = ldlt.info() == Eigen::Success;
    const double min_pivot = ldlt_success ? ldlt.vectorD().minCoeff() : NaN;
    check(ldlt_success && min_pivot > 0.0, "every pivot of the LDL^T factorisation of A is positive" + label);
    // The affine field along the long axis, vanishing at k = 0 and so on all of the data.
    std::vector<double> v(system.unknowns.size());
    for (size_t r = 0; r != v.size(); ++r)
      v[r] = double(system.unknowns[r] / size_t(c.size[0] * c.size[1])) * c.spacing[2];
    double norm = 0.0;
    for (const double e : v)
      norm += e * e;
    const double full = quadratic_form(A, v) / norm;
    const double membrane_part = quadratic_form(membrane.A, v) / norm;
    const double rounding = full - membrane_part;
    check(full > 0.0, "the quadratic form of A at the affine field vanishing on the data is positive" + label);
    check(std::fabs(rounding) < 0.1 * membrane_part,
          "the rounding error of the thin-plate term there is under a tenth of the membrane part" + label);
    std::fprintf(stderr,
                 "  %s: %zu unknowns; sparse Cholesky %s; smallest LDL^T pivot %.3g;"
                 " v'Av / v'v = %.4g, of which membrane %.4g and rounding %.3g\n",
                 label.c_str(),
                 system.unknowns.size(),
                 llt.info() == Eigen::Success ? "succeeds" : "FAILS",
                 min_pivot,
                 full,
                 membrane_part,
                 rounding);
  }
}

} // namespace

int main() {
  test_assembly_is_energy();
  test_symmetric_positive_definite();
  test_solve_matches_direct();
  test_non_convergence();
  test_largest_admitted_length_scale();
  test_length_scale_bound();
  test_long_grids();

  if (failures == 0)
    std::fprintf(stderr, "\nnoise_fill_assembly: all checks passed\n");
  else
    std::fprintf(stderr, "\nnoise_fill_assembly: %d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
