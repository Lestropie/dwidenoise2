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

// Self-contained unit test for the least-squares fill of the voxels of a noise level map that hold
//   no estimate.
//
// Denoise::condition_noise_map fills every such voxel ("hole") by minimising, over the hole values
//   alone and with every other voxel held fixed, the energy
//
//     E(u) = sum_membrane ((u_{i+e_a} - u_i) / h_a)^2
//          + l^2 [ sum_pure ((u_{i-e_a} - 2 u_i + u_{i+e_a}) / h_a^2)^2
//                + 2 sum_mixed ((u_{i+e_a+e_b} - u_{i+e_a} - u_{i+e_b} + u_i) / (h_a h_b))^2 ]
//
//   of u = log(sigma^2), where h_a is the spacing of axis a in millimetres and l is the length scale
//   of NoiseFillParameters, also in millimetres. A term enters only if every voxel it references
//   lies within the grid (natural boundary conditions). Every expectation below is a consequence of
//   that definition and of the documented contract of condition_noise_map, not of any particular
//   way of solving it:
//
//   LS-CONST                 Constants are in the null space of both terms: any hole is filled with
//                            the constant, at any length scale.
//   LS-AFFINE-INTERIOR       Affine fields are in the null space of the thin-plate term and are
//                            discrete-harmonic, so a hole none of whose stencils is truncated by a
//                            face is filled with the affine field exactly, at any length scale.
//   LS-AFFINE-EDGE-MONOTONE  At a face the membrane term's natural boundary condition flattens the
//                            fill; the thin-plate term continues the slope, increasingly so as l
//                            grows, so the error of an affine continuation falls monotonically.
//   LS-MEMBRANE-MAXPRINCIPLE At l = 0 the fill is discrete-harmonic, and obeys the maximum
//                            principle.
//   LS-TENSION-FLATTENS      In one dimension the fill is a tension spline: the slope of the data
//                            is continued at the edge of the hole and decays as exp(-d / l) away
//                            from it.
//   LS-DATA-HARD             Valid voxels are hard constraints: without smoothing they are returned
//                            unchanged.
//   LS-SMOOTHING-SEPARATED   Smoothing acts on the valid voxels alone; it does not decide the holes.
//   LS-SCALE-INVARIANT       Scaling every spacing and the length scale by one factor scales the
//                            energy by a constant, leaving the minimiser unchanged.
//   LS-AXIS-ORDER            The energy is symmetric under any relabelling of the axes that carries
//                            their spacings with them, and indifferent to memory layout.
//   LS-ALL-INVALID           A map without a single valid voxel throws or is retained as NaN
//                            according to the unfilled policy, or is filled from the patch-derived
//                            bound wherever that bound is valid.
//   LS-SINGLE-PLANE          The membrane term keeps the system positive definite when the only
//                            data lie in one plane, a case in which the thin-plate term alone is
//                            singular.
//   LS-POSTCONDITION         The returned map is finite and strictly positive everywhere, padding
//                            included.
//   LS-LARGE-HOLE            A map valid only within a central ellipsoid, as for a head inside a
//                            zero-filled field of view, is filled, and continuously so.
//   LS-PARAM-REJECT          A negative or non-finite length scale is rejected with an Exception.
//   LS-HOLE-FREE             A map without holes does not depend on the fill parameters at all.
//
// Comparisons are made in the log domain, x = 2 log(sigma), at tolerances suited to the float
//   storage of the map. Spacings are anisotropic wherever the property must hold for them.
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

#include "algo/loop.h"
#include "datatype.h"
#include "denoise/denoise.h"
#include "exception.h"
#include "header.h"
#include "image.h"
#include "mrtrix.h"
#include "types.h"

using MR::default_type;
using MR::Denoise::condition_noise_map;
using MR::Denoise::noise_impute_type;
using MR::Denoise::noise_level_is_valid;
using MR::Denoise::noise_pad_type;
using MR::Denoise::noise_unfilled_type;

namespace {

int failures = 0;

[[maybe_unused]] void check(const bool condition, const std::string &message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    ++failures;
  }
}

[[maybe_unused]] void
check_relative(const double value, const double target, const double tol, const std::string &message) {
  const double denom = std::fabs(target) > 0.0 ? std::fabs(target) : 1.0;
  if (!(std::fabs(value - target) / denom <= tol)) {
    std::fprintf(stderr,
                 "FAIL: %s (got %.10g, expected %.10g, relative difference %.3g > %.3g)\n",
                 message.c_str(),
                 value,
                 target,
                 std::fabs(value - target) / denom,
                 tol);
    ++failures;
  }
}

constexpr float NaN = std::numeric_limits<float>::quiet_NaN();

// Relative residual at which the conjugate-gradient solve is asked to stop wherever a test compares
//   a fill against an exact expectation, so that what is compared is the minimiser of the energy
//   rather than how nearly the solver approached it.
[[maybe_unused]] constexpr default_type exact_tolerance = 1e-12;

// Absolute tolerance on x = log(sigma^2) for a comparison against an exact expectation: float
//   storage of sigma, of x and of the result each contribute a relative error of order 1e-7.
[[maybe_unused]] constexpr double log_tolerance = 1e-5;

using Spacing = std::array<default_type, 3>;

// A 3D grid of the requested size and voxel spacing, with the identity transform, so that the
//   scanner-space position of voxel (i, j, k) is (i h_0, j h_1, k h_2) millimetres.
[[maybe_unused]] MR::Header make_header(const ssize_t nx, const ssize_t ny, const ssize_t nz, const Spacing &spacing) {
  MR::Header H;
  H.ndim() = 3;
  H.size(0) = nx;
  H.size(1) = ny;
  H.size(2) = nz;
  for (size_t axis = 0; axis != 3; ++axis) {
    H.spacing(axis) = spacing[axis];
    H.stride(axis) = ssize_t(axis) + 1;
  }
  H.transform().setIdentity();
  H.datatype() = MR::DataType::from<float>();
  return H;
}

[[maybe_unused]] MR::Image<float> make_map(const MR::Header &H, const std::string &name = "test noise level map") {
  return MR::Image<float>::scratch(H, name);
}

[[maybe_unused]] float at(MR::Image<float> &image, const ssize_t i, const ssize_t j, const ssize_t k) {
  image.index(0) = i;
  image.index(1) = j;
  image.index(2) = k;
  return image.value();
}

[[maybe_unused]] void
set(MR::Image<float> &image, const ssize_t i, const ssize_t j, const ssize_t k, const float value) {
  image.index(0) = i;
  image.index(1) = j;
  image.index(2) = k;
  image.value() = value;
}

// x = log(sigma^2) at a voxel of a map that stores sigma.
[[maybe_unused]] double log_level(MR::Image<float> &image, const ssize_t i, const ssize_t j, const ssize_t k) {
  return 2.0 * std::log(double(at(image, i, j, k)));
}

// A map of sigma whose log(sigma^2) at voxel (i, j, k) is x(i, j, k); a NaN from x makes a hole.
template <class Function> MR::Image<float> map_from_log(const MR::Header &H, Function &&x) {
  MR::Image<float> image = make_map(H);
  for (ssize_t k = 0; k != H.size(2); ++k)
    for (ssize_t j = 0; j != H.size(1); ++j)
      for (ssize_t i = 0; i != H.size(0); ++i) {
        const double value = x(i, j, k);
        set(image, i, j, k, std::isfinite(value) ? float(std::exp(0.5 * value)) : NaN);
      }
  return image;
}

[[maybe_unused]] bool all_valid(MR::Image<float> &image) {
  for (auto l = MR::Loop(image)(image); l; ++l)
    if (!noise_level_is_valid(image.value()))
      return false;
  return true;
}

// ---------------------------------------------------------------------------------------------
// LS-CONST

void test_ls_const() {
  std::fprintf(stderr, "\n-- LS-CONST: a constant field is filled with the constant --\n");
  const Spacing spacing{1.0, 1.5, 2.5};
  const MR::Header H = make_header(12, 10, 9, spacing);
  const double x_level = 2.0 * std::log(3.0);
  // One hole wholly inside the grid, and one touching the faces i = 11 and k = 0.
  const auto interior_hole = [](const ssize_t i, const ssize_t j, const ssize_t k) {
    return i >= 3 && i <= 6 && j >= 3 && j <= 5 && k >= 3 && k <= 5;
  };
  const auto face_hole = [](const ssize_t i, const ssize_t j, const ssize_t k) {
    return i >= 8 && j >= 2 && j <= 6 && k <= 3;
  };
  MR::Image<float> map = map_from_log(H, [&](const ssize_t i, const ssize_t j, const ssize_t k) {
    return interior_hole(i, j, k) || face_hole(i, j, k) ? std::numeric_limits<double>::quiet_NaN() : x_level;
  });

  for (const default_type length_scale : {0.0, 5.0, 50.0}) {
    for (const default_type fwhm : {0.0, 3.0}) {
      MR::Denoise::NoiseFillParameters fill;
      fill.length_scale = length_scale;
      fill.tolerance = exact_tolerance;
      MR::Image<float> out = condition_noise_map(map,
                                                 noise_impute_type::NONE,
                                                 noise_pad_type::NONE,
                                                 fwhm,
                                                 nullptr,
                                                 nullptr,
                                                 noise_unfilled_type::THROW,
                                                 "LS-CONST map",
                                                 fill);
      const std::string label = " (l " + MR::str(length_scale) + " mm, fwhm " + MR::str(fwhm) + " mm)";
      check(all_valid(out), "every voxel holds a valid level" + label);
      double worst = 0.0;
      for (ssize_t k = 0; k != H.size(2); ++k)
        for (ssize_t j = 0; j != H.size(1); ++j)
          for (ssize_t i = 0; i != H.size(0); ++i)
            worst = std::max(worst, std::fabs(log_level(out, i, j, k) - x_level));
      std::fprintf(stderr, "  %s: worst |x - x_const| %.3g\n", label.c_str(), worst);
      check(worst <= log_tolerance, "every voxel, filled or not, is the constant" + label);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// LS-AFFINE-INTERIOR

void test_ls_affine_interior() {
  std::fprintf(stderr, "\n-- LS-AFFINE-INTERIOR: an interior hole in an affine field is filled exactly --\n");
  const Spacing spacing{1.0, 1.5, 2.5};
  const MR::Header H = make_header(14, 12, 10, spacing);
  const auto affine = [&](const ssize_t i, const ssize_t j, const ssize_t k) {
    return 0.4 + 0.05 * double(i) * spacing[0] - 0.03 * double(j) * spacing[1] + 0.02 * double(k) * spacing[2];
  };
  // At least two voxels inside every face, so that every membrane, pure and mixed term touching the
  //   hole references voxels of the grid alone: none of them is truncated. Every second difference
  //   of an affine field is zero, and so is its discrete Laplacian, so the affine field is a
  //   stationary point of both terms over the hole whatever the weight between them.
  const auto hole = [](const ssize_t i, const ssize_t j, const ssize_t k) {
    return i >= 3 && i <= 10 && j >= 2 && j <= 8 && k >= 2 && k <= 7;
  };
  check(H.size(0) - 1 - 10 >= 2 && H.size(1) - 1 - 8 >= 2 && H.size(2) - 1 - 7 >= 2,
        "the hole lies at least two voxels inside every face");
  MR::Image<float> map = map_from_log(H, [&](const ssize_t i, const ssize_t j, const ssize_t k) {
    return hole(i, j, k) ? std::numeric_limits<double>::quiet_NaN() : affine(i, j, k);
  });

  for (const default_type length_scale : {0.0, 5.0, 50.0}) {
    MR::Denoise::NoiseFillParameters fill;
    fill.length_scale = length_scale;
    fill.tolerance = exact_tolerance;
    MR::Image<float> out = condition_noise_map(map,
                                               noise_impute_type::NONE,
                                               noise_pad_type::NONE,
                                               0.0,
                                               nullptr,
                                               nullptr,
                                               noise_unfilled_type::THROW,
                                               "LS-AFFINE-INTERIOR map",
                                               fill);
    double worst = 0.0;
    for (ssize_t k = 0; k != H.size(2); ++k)
      for (ssize_t j = 0; j != H.size(1); ++j)
        for (ssize_t i = 0; i != H.size(0); ++i)
          if (hole(i, j, k))
            worst = std::max(worst, std::fabs(log_level(out, i, j, k) - affine(i, j, k)));
    std::fprintf(stderr, "   l %g mm: worst |x - x_affine| over the hole %.3g\n", length_scale, worst);
    check(worst <= log_tolerance,
          "the interior hole is filled with the affine field (l " + MR::str(length_scale) + " mm)");
  }
}

// ---------------------------------------------------------------------------------------------
// LS-AFFINE-EDGE-MONOTONE

void test_ls_affine_edge_monotone() {
  std::fprintf(stderr, "\n-- LS-AFFINE-EDGE-MONOTONE: continuation of an affine field towards a face --\n");
  const Spacing spacing{1.5, 1.0, 2.0};
  const MR::Header H = make_header(20, 10, 8, spacing);
  const auto affine = [&](const ssize_t i, const ssize_t j, const ssize_t k) {
    return 0.4 + 0.05 * double(i) * spacing[0] - 0.03 * double(j) * spacing[1] + 0.02 * double(k) * spacing[2];
  };
  // A slab seven voxels deep against the face i = 19, across the whole of the other two axes.
  //   The membrane term alone (l = 0) imposes a zero normal derivative at every face the hole
  //   touches, so it cannot continue the slope; the thin-plate term annihilates the affine field,
  //   so as l grows the fill is drawn towards it. In one dimension the slope error at distance d
  //   into a hole of depth L is s [1 - cosh((L - d) / l) / cosh(L / l)], which falls monotonically
  //   with l at every d.
  constexpr ssize_t first_hole = 13;
  MR::Image<float> map = map_from_log(H, [&](const ssize_t i, const ssize_t j, const ssize_t k) {
    return i >= first_hole ? std::numeric_limits<double>::quiet_NaN() : affine(i, j, k);
  });

  std::vector<double> rms;
  for (const default_type length_scale : {0.0, 2.0, 8.0, 32.0, 128.0}) {
    MR::Denoise::NoiseFillParameters fill;
    fill.length_scale = length_scale;
    fill.tolerance = exact_tolerance;
    MR::Image<float> out = condition_noise_map(map,
                                               noise_impute_type::NONE,
                                               noise_pad_type::NONE,
                                               0.0,
                                               nullptr,
                                               nullptr,
                                               noise_unfilled_type::THROW,
                                               "LS-AFFINE-EDGE-MONOTONE map",
                                               fill);
    double sum_sq = 0.0;
    size_t count = 0;
    for (ssize_t k = 0; k != H.size(2); ++k)
      for (ssize_t j = 0; j != H.size(1); ++j)
        for (ssize_t i = first_hole; i != H.size(0); ++i) {
          const double error = log_level(out, i, j, k) - affine(i, j, k);
          sum_sq += error * error;
          ++count;
        }
    rms.push_back(std::sqrt(sum_sq / double(count)));
    std::fprintf(stderr, "   l %5g mm: RMS log error over the hole %.6g\n", length_scale, rms.back());
  }
  check(rms.front() > 1e-2, "the membrane fill does depart from the affine field at the face");
  bool decreasing = true;
  for (size_t n = 1; n != rms.size(); ++n)
    if (!(rms[n] < rms[n - 1]))
      decreasing = false;
  check(decreasing, "the RMS log error over the hole strictly decreases as the length scale grows");
  check(rms.back() < 0.1 * rms.front(), "at l = 128 mm the RMS log error is below a tenth of that at l = 0");
}

// ---------------------------------------------------------------------------------------------
// LS-MEMBRANE-MAXPRINCIPLE

void test_ls_membrane_maxprinciple() {
  std::fprintf(stderr, "\n-- LS-MEMBRANE-MAXPRINCIPLE: at l = 0 the fill lies within the range of the data --\n");
  const Spacing spacing{1.2, 1.0, 2.0};
  const MR::Header H = make_header(13, 11, 9, spacing);
  std::mt19937_64 rng(20261009);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  // An irregular hole: an ellipsoidal blob, a wedge against two faces, and a scattering of
  //   isolated voxels. At l = 0 every hole value is the spacing-weighted mean of its face neighbours
  //   (weights 1 / h_a^2, all positive), so no hole value can lie outside the range of the data.
  const auto hole = [&](const ssize_t i, const ssize_t j, const ssize_t k) {
    const double blob = std::pow((double(i) - 6.0) / 4.0, 2) + std::pow((double(j) - 5.0) / 3.0, 2) +
                        std::pow((double(k) - 4.0) / 2.5, 2);
    return blob <= 1.0 || i + j < 4 || uniform(rng) < 0.15;
  };
  double lo = std::numeric_limits<double>::infinity();
  double hi = -std::numeric_limits<double>::infinity();
  std::vector<bool> is_hole;
  MR::Image<float> map = map_from_log(H, [&](const ssize_t i, const ssize_t j, const ssize_t k) {
    const double value = -1.0 + 3.0 * uniform(rng);
    const bool h = hole(i, j, k);
    is_hole.push_back(h);
    if (h)
      return std::numeric_limits<double>::quiet_NaN();
    // The bounds are those of x as the map will actually store it.
    const double stored = 2.0 * std::log(double(float(std::exp(0.5 * value))));
    lo = std::min(lo, stored);
    hi = std::max(hi, stored);
    return value;
  });

  MR::Denoise::NoiseFillParameters fill;
  fill.length_scale = 0.0;
  fill.tolerance = exact_tolerance;
  MR::Image<float> out = condition_noise_map(map,
                                             noise_impute_type::NONE,
                                             noise_pad_type::NONE,
                                             0.0,
                                             nullptr,
                                             nullptr,
                                             noise_unfilled_type::THROW,
                                             "LS-MEMBRANE-MAXPRINCIPLE map",
                                             fill);
  size_t filled = 0;
  double below = 0.0;
  double above = 0.0;
  size_t index = 0;
  for (ssize_t k = 0; k != H.size(2); ++k)
    for (ssize_t j = 0; j != H.size(1); ++j)
      for (ssize_t i = 0; i != H.size(0); ++i, ++index) {
        if (!is_hole[index])
          continue;
        ++filled;
        const double x = log_level(out, i, j, k);
        below = std::max(below, lo - x);
        above = std::max(above, x - hi);
      }
  std::fprintf(stderr,
               "   %zu hole voxel(s); data range [%.4f, %.4f]; worst excursion below %.3g, above %.3g\n",
               filled,
               lo,
               hi,
               below,
               above);
  check(filled > 0, "the test does contain holes");
  check(all_valid(out), "every voxel holds a valid level");
  check(below <= log_tolerance && above <= log_tolerance, "every filled value lies within the range of the valid data");
}

// ---------------------------------------------------------------------------------------------
// LS-TENSION-FLATTENS

// The data are a ramp of slope s along axis 0, constant along the other two, and the hole runs
//   from the last data voxel to the far face along axis 0. Since nothing varies across axes 1 and
//   2, and the natural boundary conditions at their faces are satisfied by any field that does not
//   vary across them either, the unique minimiser is a function of the axis-0 position alone: the
//   one-dimensional problem of minimising the integral of u'^2 + l^2 u''^2 over the hole.
//
// Write v = u' and let d be the distance into the hole from the last data voxel. The thin-plate
//   term spans the junction, so v is continuous there: v(0) = s. The Euler-Lagrange equation is
//   v - l^2 v'' = 0, and the natural boundary condition at the far face, at depth L, is v'(L) = 0.
//   Hence
//
//     v(d) = s cosh((L - d) / l) / cosh(L / l),
//
//   which for L >> l is s exp(-d / l): the slope of the data is continued at the edge of the hole
//   and decays over the length scale. With h the spacing along the axis, l = 8 h and L = 64 h = 8 l:
//
//   - The central difference at the first hole voxel estimates v(h) ~ s exp(-1/8) ~ 0.88 s. The
//     check requires at least 0.5 s, a margin that absorbs the discretisation of the derivative,
//     which at h / l = 1/8 shifts that estimate by a few percent.
//   - At d >= 5 l the slope is at most s cosh(3) / cosh(8) ~ 0.0068 s. The check requires at most
//     0.1 s, a margin of more than an order of magnitude.
void test_ls_tension_flattens() {
  std::fprintf(stderr, "\n-- LS-TENSION-FLATTENS: the slope is continued, then decays over the length scale --\n");
  const Spacing spacing{1.5, 1.0, 2.0};
  const default_type h = spacing[0];
  const default_type length_scale = 8.0 * h;
  constexpr ssize_t last_data = 15;
  constexpr ssize_t hole_length = 64;
  const MR::Header H = make_header(last_data + 1 + hole_length, 4, 3, spacing);
  check(double(hole_length) * h >= 8.0 * length_scale, "the hole is at least eight length scales long");
  constexpr double s = 0.04; // per mm
  MR::Image<float> map = map_from_log(H, [&](const ssize_t i, const ssize_t, const ssize_t) {
    return i > last_data ? std::numeric_limits<double>::quiet_NaN() : 1.0 + s * double(i) * h;
  });

  MR::Denoise::NoiseFillParameters fill;
  fill.length_scale = length_scale;
  MR::Image<float> out = condition_noise_map(map,
                                             noise_impute_type::NONE,
                                             noise_pad_type::NONE,
                                             0.0,
                                             nullptr,
                                             nullptr,
                                             noise_unfilled_type::THROW,
                                             "LS-TENSION-FLATTENS map",
                                             fill);
  check(all_valid(out), "every voxel holds a valid level");

  const ssize_t n = H.size(0);
  double worst_continued = std::numeric_limits<double>::infinity();
  double worst_flat = 0.0;
  for (ssize_t k = 0; k != H.size(2); ++k) {
    for (ssize_t j = 0; j != H.size(1); ++j) {
      const ssize_t first = last_data + 1;
      const double continued = (log_level(out, first + 1, j, k) - log_level(out, first - 1, j, k)) / (2.0 * h);
      worst_continued = std::min(worst_continued, continued);
      for (ssize_t i = first; i != n; ++i) {
        const double d = double(i - last_data) * h;
        if (d < 5.0 * length_scale)
          continue;
        const double slope = i + 1 < n ? (log_level(out, i + 1, j, k) - log_level(out, i - 1, j, k)) / (2.0 * h)
                                       : (log_level(out, i, j, k) - log_level(out, i - 1, j, k)) / h;
        worst_flat = std::max(worst_flat, std::fabs(slope));
      }
    }
  }
  std::fprintf(stderr,
               "   data slope %.4g /mm; slope at the first hole voxel %.4g /mm (%.1f%%);"
               " largest slope beyond 5 l %.3g /mm (%.2f%%)\n",
               s,
               worst_continued,
               100.0 * worst_continued / s,
               worst_flat,
               100.0 * worst_flat / s);
  check(worst_continued >= 0.5 * s, "the slope of the data is continued into the hole");
  check(worst_flat <= 0.1 * s, "beyond five length scales from the data the fill has flattened");
}

// ---------------------------------------------------------------------------------------------
// LS-DATA-HARD

void test_ls_data_hard() {
  std::fprintf(stderr, "\n-- LS-DATA-HARD: without smoothing, valid voxels are returned unchanged --\n");
  const Spacing spacing{1.0, 2.0, 1.5};
  const MR::Header H = make_header(10, 9, 8, spacing);
  std::mt19937_64 rng(20261010);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  MR::Image<float> map = make_map(H);
  for (ssize_t k = 0; k != H.size(2); ++k)
    for (ssize_t j = 0; j != H.size(1); ++j)
      for (ssize_t i = 0; i != H.size(0); ++i) {
        const bool hole = uniform(rng) < 0.2 || (i < 4 && j == H.size(1) - 1);
        set(map, i, j, k, hole ? NaN : float(1.0 + 5.0 * uniform(rng)));
      }

  for (const default_type length_scale : {0.0, 20.0}) {
    MR::Denoise::NoiseFillParameters fill;
    fill.length_scale = length_scale;
    MR::Image<float> out = condition_noise_map(map,
                                               noise_impute_type::NONE,
                                               noise_pad_type::NONE,
                                               0.0,
                                               nullptr,
                                               nullptr,
                                               noise_unfilled_type::THROW,
                                               "LS-DATA-HARD map",
                                               fill);
    check(all_valid(out), "every voxel holds a valid level (l " + MR::str(length_scale) + " mm)");
    double worst = 0.0;
    size_t compared = 0;
    for (ssize_t k = 0; k != H.size(2); ++k)
      for (ssize_t j = 0; j != H.size(1); ++j)
        for (ssize_t i = 0; i != H.size(0); ++i) {
          const float before = at(map, i, j, k);
          if (!noise_level_is_valid(before))
            continue;
          worst = std::max(worst, std::fabs(double(at(out, i, j, k)) - double(before)) / double(before));
          ++compared;
        }
    std::fprintf(stderr, "   l %g mm: %zu valid voxel(s), worst relative change %.3g\n", length_scale, compared, worst);
    // The valid voxels make the round trip through x = 2 log(sigma) and back, so they are equal to
    //   within the precision of that round trip rather than bit-identical.
    check(worst < 1e-6, "valid voxels are returned unchanged (l " + MR::str(length_scale) + " mm)");
  }
}

// ---------------------------------------------------------------------------------------------
// LS-SMOOTHING-SEPARATED

void test_ls_smoothing_separated() {
  std::fprintf(stderr, "\n-- LS-SMOOTHING-SEPARATED: smoothing acts on valid voxels, the fill on holes --\n");
  const Spacing spacing{1.25, 1.0, 2.0};
  const MR::Header H = make_header(16, 8, 7, spacing);
  constexpr ssize_t first_hole = 11;
  // A ramp along axis 0 with a hole against the face i = 15. At l = 0 the fill is flat towards that
  //   face; at l = 50 mm it continues the ramp. Were the smoothing to fill the holes it can
  //   reach, both runs would return the same hole values.
  MR::Image<float> map = map_from_log(H, [&](const ssize_t i, const ssize_t, const ssize_t) {
    return i >= first_hole ? std::numeric_limits<double>::quiet_NaN() : 0.5 + 0.06 * double(i) * spacing[0];
  });
  const default_type fwhm = 3.0;
  const auto condition = [&](const default_type length_scale) {
    MR::Denoise::NoiseFillParameters fill;
    fill.length_scale = length_scale;
    fill.tolerance = exact_tolerance;
    return condition_noise_map(map,
                               noise_impute_type::NONE,
                               noise_pad_type::NONE,
                               fwhm,
                               nullptr,
                               nullptr,
                               noise_unfilled_type::THROW,
                               "LS-SMOOTHING-SEPARATED map",
                               fill);
  };
  MR::Image<float> membrane = condition(0.0);
  MR::Image<float> tension = condition(50.0);
  check(all_valid(membrane) && all_valid(tension), "every voxel holds a valid level in both runs");

  bool valid_identical = true;
  double hole_difference = 0.0;
  for (ssize_t k = 0; k != H.size(2); ++k)
    for (ssize_t j = 0; j != H.size(1); ++j)
      for (ssize_t i = 0; i != H.size(0); ++i) {
        if (i < first_hole) {
          if (at(membrane, i, j, k) != at(tension, i, j, k))
            valid_identical = false;
        } else {
          hole_difference =
              std::max(hole_difference, std::fabs(log_level(membrane, i, j, k) - log_level(tension, i, j, k)));
        }
      }
  std::fprintf(stderr, "   largest difference in x over the hole between l = 0 and l = 50 mm: %.4g\n", hole_difference);
  check(valid_identical, "every valid voxel is identical whatever the length scale of the fill");
  check(hole_difference > 1e-3, "the hole values depend on the length scale, so the smoothing has not decided them");
}

// ---------------------------------------------------------------------------------------------
// LS-SCALE-INVARIANT

void test_ls_scale_invariant() {
  std::fprintf(stderr, "\n-- LS-SCALE-INVARIANT: scaling spacing and length scale together changes nothing --\n");
  const Spacing spacing{1.0, 1.5, 2.5};
  constexpr default_type factor = 2.5;
  const Spacing scaled{factor * spacing[0], factor * spacing[1], factor * spacing[2]};
  const MR::Header H = make_header(11, 9, 8, spacing);
  const MR::Header H_scaled = make_header(11, 9, 8, scaled);
  std::mt19937_64 rng(20261011);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  // The energy is a sum of squared differences divided by spacings; scaling every h_a and l by the
  //   same factor divides every term by the square of that factor, so the minimiser is unchanged.
  std::vector<double> values;
  for (ssize_t k = 0; k != H.size(2); ++k)
    for (ssize_t j = 0; j != H.size(1); ++j)
      for (ssize_t i = 0; i != H.size(0); ++i) {
        const bool hole = (i >= 3 && i <= 6 && j >= 3 && j <= 5 && k >= 2 && k <= 5) || i >= 9 || uniform(rng) < 0.1;
        values.push_back(hole ? std::numeric_limits<double>::quiet_NaN()
                              : 0.8 + 0.3 * std::sin(0.7 * double(i) + 0.4 * double(j)) - 0.05 * double(k) +
                                    0.1 * uniform(rng));
      }
  const auto from_values = [&](const MR::Header &header) {
    size_t index = 0;
    return map_from_log(header, [&](const ssize_t, const ssize_t, const ssize_t) { return values[index++]; });
  };
  MR::Image<float> map = from_values(H);
  MR::Image<float> map_scaled = from_values(H_scaled);

  const auto condition = [](MR::Image<float> &in, const default_type length_scale) {
    MR::Denoise::NoiseFillParameters fill;
    fill.length_scale = length_scale;
    fill.tolerance = exact_tolerance;
    return condition_noise_map(in,
                               noise_impute_type::NONE,
                               noise_pad_type::NONE,
                               0.0,
                               nullptr,
                               nullptr,
                               noise_unfilled_type::THROW,
                               "LS-SCALE-INVARIANT map",
                               fill);
  };
  constexpr default_type length_scale = 6.0;
  MR::Image<float> a = condition(map, length_scale);
  MR::Image<float> b = condition(map_scaled, factor * length_scale);
  double worst = 0.0;
  for (ssize_t k = 0; k != H.size(2); ++k)
    for (ssize_t j = 0; j != H.size(1); ++j)
      for (ssize_t i = 0; i != H.size(0); ++i)
        worst = std::max(worst, std::fabs(log_level(a, i, j, k) - log_level(b, i, j, k)));
  std::fprintf(stderr, "   worst |x_h - x_sh| %.3g\n", worst);
  check(all_valid(a) && all_valid(b), "every voxel holds a valid level on both grids");
  check(worst <= log_tolerance, "the fill on spacing s h at length s l is the fill on spacing h at length l");
}

// ---------------------------------------------------------------------------------------------
// LS-AXIS-ORDER

void test_ls_axis_order() {
  std::fprintf(stderr, "\n-- LS-AXIS-ORDER: permuting the axes permutes the result --\n");
  const Spacing spacing{1.0, 1.5, 2.5};
  const ssize_t nx = 9, ny = 8, nz = 7;
  const MR::Header H = make_header(nx, ny, nz, spacing);
  // The grid relabelled so that voxel (i, j, k) of the original is voxel (k, i, j) here, each axis
  //   carrying its spacing with it: a different description of the same geometry.
  const MR::Header H_permuted = make_header(nz, nx, ny, Spacing{spacing[2], spacing[0], spacing[1]});
  // The relabelled grid again, with its axes in the opposite memory order.
  MR::Header H_restrided = H_permuted;
  H_restrided.stride(0) = 3;
  H_restrided.stride(1) = 2;
  H_restrided.stride(2) = 1;

  std::mt19937_64 rng(20261012);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  MR::Image<float> map = make_map(H);
  MR::Image<float> permuted = make_map(H_permuted);
  MR::Image<float> restrided = make_map(H_restrided);
  for (ssize_t k = 0; k != nz; ++k)
    for (ssize_t j = 0; j != ny; ++j)
      for (ssize_t i = 0; i != nx; ++i) {
        // A slab through the grid, a block against two faces, and a scattering of single voxels.
        const bool hole = (i >= 3 && i <= 5 && j >= 2 && j <= 6) || (j >= 5 && k >= 4) || uniform(rng) < 0.05;
        const float value =
            hole ? NaN
                 : float(std::exp(0.5 * (0.6 + 0.04 * double(i) * spacing[0] - 0.03 * double(j) * spacing[1] +
                                         0.02 * double(k * k) * spacing[2] / double(nz))));
        set(map, i, j, k, value);
        set(permuted, k, i, j, value);
        set(restrided, k, i, j, value);
      }

  const auto condition = [](MR::Image<float> &in, const default_type fwhm) {
    MR::Denoise::NoiseFillParameters fill;
    fill.length_scale = 10.0;
    fill.tolerance = exact_tolerance;
    return condition_noise_map(in,
                               noise_impute_type::NONE,
                               noise_pad_type::NONE,
                               fwhm,
                               nullptr,
                               nullptr,
                               noise_unfilled_type::THROW,
                               "LS-AXIS-ORDER map",
                               fill);
  };
  for (const default_type fwhm : {0.0, 2.5}) {
    MR::Image<float> a = condition(map, fwhm);
    MR::Image<float> b = condition(permuted, fwhm);
    MR::Image<float> c = condition(restrided, fwhm);
    double worst_permuted = 0.0;
    double worst_restrided = 0.0;
    for (ssize_t k = 0; k != nz; ++k)
      for (ssize_t j = 0; j != ny; ++j)
        for (ssize_t i = 0; i != nx; ++i) {
          const double reference = log_level(a, i, j, k);
          worst_permuted = std::max(worst_permuted, std::fabs(log_level(b, k, i, j) - reference));
          worst_restrided = std::max(worst_restrided, std::fabs(log_level(c, k, i, j) - reference));
        }
    std::fprintf(stderr,
                 "   fwhm %g mm: worst |dx| across the axis permutation %.3g, with the strides reversed too %.3g\n",
                 fwhm,
                 worst_permuted,
                 worst_restrided);
    const std::string label = " (fwhm " + MR::str(fwhm) + " mm)";
    check(all_valid(a) && all_valid(b) && all_valid(c), "every voxel holds a valid level on every grid" + label);
    check(worst_permuted <= log_tolerance, "relabelling the axes with their spacings relabels the result" + label);
    check(worst_restrided <= log_tolerance, "and the memory order of the axes does not matter either" + label);
  }
}

// ---------------------------------------------------------------------------------------------
// LS-ALL-INVALID

void test_ls_all_invalid() {
  std::fprintf(stderr, "\n-- LS-ALL-INVALID: a map with no valid voxel at all --\n");
  const Spacing spacing{1.0, 1.5, 2.0};
  const MR::Header H = make_header(6, 6, 6, spacing);
  MR::Image<float> map = make_map(H);
  for (auto l = MR::Loop(map)(map); l; ++l)
    map.value() = NaN;

  MR::Denoise::NoiseFillParameters fill;
  fill.length_scale = 20.0;

  bool threw = false;
  try {
    MR::Image<float> out = condition_noise_map(map,
                                               noise_impute_type::NONE,
                                               noise_pad_type::NONE,
                                               0.0,
                                               nullptr,
                                               nullptr,
                                               noise_unfilled_type::THROW,
                                               "LS-ALL-INVALID map",
                                               fill);
  } catch (MR::Exception &) {
    threw = true;
  }
  check(threw, "without a bound, a wholly invalid map throws where it would seed a further iteration");

  bool threw_retain = false;
  MR::Image<float> exported;
  try {
    exported = condition_noise_map(map,
                                   noise_impute_type::NONE,
                                   noise_pad_type::NONE,
                                   0.0,
                                   nullptr,
                                   nullptr,
                                   noise_unfilled_type::RETAIN,
                                   "LS-ALL-INVALID map",
                                   fill);
  } catch (MR::Exception &) {
    threw_retain = true;
  }
  check(!threw_retain, "without a bound, a wholly invalid map does not throw where it is only exported");
  if (!threw_retain) {
    bool all_nan = true;
    for (auto l = MR::Loop(exported)(exported); l; ++l)
      if (!std::isnan(exported.value()))
        all_nan = false;
    check(all_nan, "and it is returned NaN at every voxel");
  }

  // A bound valid at three voxels only. Those voxels become the data of the fill, carrying the
  //   bound's level, and every other voxel is solved for from them.
  MR::Image<float> bound = make_map(H, "patch-derived bound");
  for (auto l = MR::Loop(bound)(bound); l; ++l)
    bound.value() = NaN;
  const std::vector<std::array<ssize_t, 3>> sites{{1, 1, 1}, {4, 2, 3}, {2, 5, 0}};
  const std::vector<float> levels{2.0F, 3.0F, 4.5F};
  for (size_t n = 0; n != sites.size(); ++n)
    set(bound, sites[n][0], sites[n][1], sites[n][2], levels[n]);

  for (const default_type length_scale : {0.0, 20.0}) {
    MR::Denoise::NoiseFillParameters bound_fill;
    bound_fill.length_scale = length_scale;
    bound_fill.tolerance = exact_tolerance;
    const std::string label = " (l " + MR::str(length_scale) + " mm)";
    for (const noise_unfilled_type unfilled : {noise_unfilled_type::THROW, noise_unfilled_type::RETAIN}) {
      MR::Image<float> filled;
      try {
        filled = condition_noise_map(map,
                                     noise_impute_type::NONE,
                                     noise_pad_type::NONE,
                                     0.0,
                                     nullptr,
                                     &bound,
                                     unfilled,
                                     "LS-ALL-INVALID map",
                                     bound_fill);
      } catch (MR::Exception &) {
      }
      check(filled.valid(),
            "with a bound valid somewhere, a wholly invalid map is filled rather than rejected" + label);
      if (!filled.valid())
        continue;
      check(all_valid(filled), "with a bound, every voxel is finite and positive" + label);
      for (size_t n = 0; n != sites.size(); ++n)
        check_relative(at(filled, sites[n][0], sites[n][1], sites[n][2]),
                       levels[n],
                       1e-6,
                       "a voxel at which the bound is valid carries the bound's level" + label);
      if (length_scale == 0.0) {
        // The membrane fill is discrete-harmonic away from the three data voxels, so it obeys the
        //   maximum principle with respect to them.
        bool within = true;
        for (auto l = MR::Loop(filled)(filled); l; ++l)
          if (!(filled.value() >= 2.0F * (1.0F - 1e-5F) && filled.value() <= 4.5F * (1.0F + 1e-5F)))
            within = false;
        check(within, "at l = 0 every value filled from the bound lies within the range of the bound's levels");
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// LS-SINGLE-PLANE

void test_ls_single_plane() {
  std::fprintf(stderr, "\n-- LS-SINGLE-PLANE: data confined to one plane --\n");
  const Spacing spacing{1.5, 1.0, 2.0};
  const MR::Header H = make_header(7, 6, 8, spacing);
  // The thin-plate term alone annihilates every field that is affine along axis 2 and zero on the
  //   plane, so it is singular here; the membrane term is what makes the system positive definite.
  //   The plane is tried both on a face and in the interior.
  for (const ssize_t plane : {ssize_t(0), ssize_t(4)}) {
    MR::Image<float> map = map_from_log(H, [&](const ssize_t i, const ssize_t j, const ssize_t k) {
      return k == plane ? 0.3 + 0.1 * std::sin(double(i)) + 0.05 * double(j) : std::numeric_limits<double>::quiet_NaN();
    });
    for (const default_type length_scale : {0.0, 20.0}) {
      MR::Denoise::NoiseFillParameters fill;
      fill.length_scale = length_scale;
      MR::Image<float> out = condition_noise_map(map,
                                                 noise_impute_type::NONE,
                                                 noise_pad_type::NONE,
                                                 0.0,
                                                 nullptr,
                                                 nullptr,
                                                 noise_unfilled_type::THROW,
                                                 "LS-SINGLE-PLANE map",
                                                 fill);
      const std::string label = " (plane k = " + MR::str(plane) + ", l " + MR::str(length_scale) + " mm)";
      check(all_valid(out), "every voxel is finite and positive" + label);
      double worst = 0.0;
      for (ssize_t j = 0; j != H.size(1); ++j)
        for (ssize_t i = 0; i != H.size(0); ++i)
          worst = std::max(worst,
                           std::fabs(double(at(out, i, j, plane)) - double(at(map, i, j, plane))) /
                               double(at(map, i, j, plane)));
      check(worst < 1e-6, "the valid plane is returned unchanged" + label);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// LS-POSTCONDITION

void test_ls_postcondition() {
  std::fprintf(stderr, "\n-- LS-POSTCONDITION: finite and positive everywhere, padding included --\n");
  const Spacing spacing{1.0, 1.5, 2.0};
  const MR::Header H = make_header(10, 9, 8, spacing);
  std::mt19937_64 rng(20261013);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  MR::Image<float> map = make_map(H);
  size_t holes = 0;
  for (auto l = MR::Loop(map)(map); l; ++l) {
    const bool hole = uniform(rng) < 0.3;
    map.value() = hole ? NaN : float(0.5 + 4.0 * uniform(rng));
    holes += hole ? 1 : 0;
  }
  check(holes > 0, "the test does contain holes");

  for (const default_type length_scale : {0.0, 20.0}) {
    for (const default_type fwhm : {0.0, 2.0}) {
      MR::Denoise::NoiseFillParameters fill;
      fill.length_scale = length_scale;
      MR::Image<float> out = condition_noise_map(map,
                                                 noise_impute_type::NONE,
                                                 noise_pad_type::PAD,
                                                 fwhm,
                                                 nullptr,
                                                 nullptr,
                                                 noise_unfilled_type::THROW,
                                                 "LS-POSTCONDITION map",
                                                 fill);
      const std::string label = " (l " + MR::str(length_scale) + " mm, fwhm " + MR::str(fwhm) + " mm)";
      check(out.size(0) > H.size(0) && out.size(1) > H.size(1) && out.size(2) > H.size(2),
            "the returned map is padded" + label);
      check(all_valid(out), "the returned map is finite and strictly positive at every voxel" + label);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// LS-LARGE-HOLE

void test_ls_large_hole() {
  std::fprintf(stderr, "\n-- LS-LARGE-HOLE: a head inside a zero-filled field of view --\n");
  const Spacing spacing{2.0, 2.0, 2.5};
  const ssize_t nx = 64, ny = 64, nz = 40;
  const MR::Header H = make_header(nx, ny, nz, spacing);
  const double ci = 0.5 * double(nx - 1), cj = 0.5 * double(ny - 1), ck = 0.5 * double(nz - 1);
  const auto inside = [&](const ssize_t i, const ssize_t j, const ssize_t k) {
    return std::pow((double(i) - ci) / 23.0, 2) + std::pow((double(j) - cj) / 26.0, 2) +
               std::pow((double(k) - ck) / 15.0, 2) <=
           1.0;
  };
  // A smooth field with a coil-like rise towards the periphery and a little texture, so that the
  //   data are neither affine nor noise-free.
  const auto field = [&](const ssize_t i, const ssize_t j, const ssize_t k) {
    const double X = (double(i) - ci) * spacing[0], Y = (double(j) - cj) * spacing[1],
                 Z = (double(k) - ck) * spacing[2];
    return 2.0 + 0.02 * X - 0.015 * Y + 0.01 * Z + 0.5 * (X * X + Y * Y) / (46.0 * 52.0) +
           0.05 * std::sin(1.7 * double(i) + 0.9 * double(j) + 2.3 * double(k));
  };
  double lo = std::numeric_limits<double>::infinity();
  double hi = -std::numeric_limits<double>::infinity();
  size_t valid_count = 0;
  MR::Image<float> map = map_from_log(H, [&](const ssize_t i, const ssize_t j, const ssize_t k) {
    if (!inside(i, j, k))
      return std::numeric_limits<double>::quiet_NaN();
    const double x = field(i, j, k);
    lo = std::min(lo, x);
    hi = std::max(hi, x);
    ++valid_count;
    return x;
  });
  const double range = hi - lo;
  std::fprintf(
      stderr, "   %zu of %zd voxel(s) valid; data range of x %.4f\n", valid_count, ssize_t(nx * ny * nz), range);

  MR::Denoise::NoiseFillParameters provisional_default;
  MR::Denoise::NoiseFillParameters twenty;
  twenty.length_scale = 20.0;
  for (const MR::Denoise::NoiseFillParameters &fill : {provisional_default, twenty}) {
    const std::string label = " (l " + MR::str(fill.length_scale) + " mm)";
    MR::Image<float> out = condition_noise_map(map,
                                               noise_impute_type::NONE,
                                               noise_pad_type::NONE,
                                               0.0,
                                               nullptr,
                                               nullptr,
                                               noise_unfilled_type::THROW,
                                               "LS-LARGE-HOLE map",
                                               fill);
    check(all_valid(out), "the map is finite and positive at every voxel" + label);

    // The first ring of filled voxels: every hole voxel with a valid face neighbour, compared with
    //   each such neighbour.
    double worst = 0.0;
    size_t ring = 0;
    for (ssize_t k = 0; k != nz; ++k)
      for (ssize_t j = 0; j != ny; ++j)
        for (ssize_t i = 0; i != nx; ++i) {
          if (inside(i, j, k))
            continue;
          bool on_ring = false;
          const double x = log_level(out, i, j, k);
          for (ssize_t axis = 0; axis != 3; ++axis) {
            for (const ssize_t step : {ssize_t(-1), ssize_t(1)}) {
              std::array<ssize_t, 3> p{i, j, k};
              p[axis] += step;
              if (p[axis] < 0 || p[axis] >= H.size(axis) || !inside(p[0], p[1], p[2]))
                continue;
              on_ring = true;
              worst = std::max(worst, std::fabs(x - log_level(out, p[0], p[1], p[2])));
            }
          }
          ring += on_ring ? 1 : 0;
        }
    std::fprintf(stderr,
                 "  %s: %zu voxel(s) in the first ring; worst |x_fill - x_data| %.4g (%.2f%% of the data range)\n",
                 label.c_str(),
                 ring,
                 worst,
                 100.0 * worst / range);
    check(ring > 0, "the first ring of filled voxels is not empty" + label);
    check(worst < 0.1 * range, "the first ring of filled voxels is continuous with the adjacent data" + label);
  }
}

// ---------------------------------------------------------------------------------------------
// LS-PARAM-REJECT

void test_ls_param_reject() {
  std::fprintf(stderr, "\n-- LS-PARAM-REJECT: an unusable length scale is an error, not an assertion --\n");
  const Spacing spacing{1.0, 1.0, 1.0};
  const MR::Header H = make_header(6, 6, 6, spacing);
  MR::Image<float> map = map_from_log(H, [](const ssize_t i, const ssize_t, const ssize_t) {
    return i == 2 ? std::numeric_limits<double>::quiet_NaN() : 1.0;
  });
  for (const default_type length_scale : {-1.0,
                                          -std::numeric_limits<default_type>::min(),
                                          std::numeric_limits<default_type>::quiet_NaN(),
                                          std::numeric_limits<default_type>::infinity()}) {
    MR::Denoise::NoiseFillParameters fill;
    fill.length_scale = length_scale;
    bool threw = false;
    try {
      MR::Image<float> out = condition_noise_map(map,
                                                 noise_impute_type::NONE,
                                                 noise_pad_type::NONE,
                                                 0.0,
                                                 nullptr,
                                                 nullptr,
                                                 noise_unfilled_type::THROW,
                                                 "LS-PARAM-REJECT map",
                                                 fill);
    } catch (MR::Exception &) {
      threw = true;
    }
    check(threw, "a length scale of " + MR::str(length_scale) + " mm throws an Exception");
  }
}

// ---------------------------------------------------------------------------------------------
// LS-HOLE-FREE

void test_ls_hole_free() {
  std::fprintf(stderr, "\n-- LS-HOLE-FREE: a map without holes does not depend on the fill parameters --\n");
  const Spacing spacing{1.0, 1.5, 2.5};
  const MR::Header H = make_header(9, 8, 7, spacing);
  std::mt19937_64 rng(20261014);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  MR::Image<float> map = make_map(H);
  for (auto l = MR::Loop(map)(map); l; ++l)
    map.value() = float(1.0 + 3.0 * uniform(rng));

  for (const noise_pad_type pad : {noise_pad_type::NONE, noise_pad_type::PAD}) {
    for (const default_type fwhm : {0.0, 3.0}) {
      MR::Image<float> reference = condition_noise_map(map, noise_impute_type::NONE, pad, fwhm);
      bool identical = true;
      for (const default_type length_scale : {0.0, 50.0}) {
        MR::Denoise::NoiseFillParameters fill;
        fill.length_scale = length_scale;
        MR::Image<float> out = condition_noise_map(map,
                                                   noise_impute_type::NONE,
                                                   pad,
                                                   fwhm,
                                                   nullptr,
                                                   nullptr,
                                                   noise_unfilled_type::THROW,
                                                   "the estimated noise level map",
                                                   fill);
        for (auto l = MR::Loop(out)(out, reference); l; ++l)
          if (out.value() != reference.value())
            identical = false;
      }
      check(identical,
            std::string("a hole-free map is bit-identical whatever the fill parameters (") +
                (pad == noise_pad_type::PAD ? "padded" : "unpadded") + ", fwhm " + MR::str(fwhm) + " mm)");
    }
  }
}

} // namespace

int main() {
  test_ls_const();
  test_ls_affine_interior();
  test_ls_affine_edge_monotone();
  test_ls_membrane_maxprinciple();
  test_ls_tension_flattens();
  test_ls_data_hard();
  test_ls_smoothing_separated();
  test_ls_scale_invariant();
  test_ls_axis_order();
  test_ls_all_invalid();
  test_ls_single_plane();
  test_ls_postcondition();
  test_ls_large_hole();
  test_ls_param_reject();
  test_ls_hole_free();

  if (failures == 0)
    std::fprintf(stderr, "\nnoise_fill_ls: all checks passed\n");
  else
    std::fprintf(stderr, "\nnoise_fill_ls: %d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
