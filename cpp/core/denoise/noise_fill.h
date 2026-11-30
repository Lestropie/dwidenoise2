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

#pragma once

#include <array>
#include <vector>

#include <Eigen/Sparse>

#include "denoise/denoise.h"
#include "image.h"
#include "types.h"

// Penalised least-squares fill of the voxels of a log-domain noise level map that hold no value.
//
// The values u_H at the hole voxels H minimise, with every other voxel held fixed at its value,
//
//   E(u) = sum_membrane ((u_{i+e_a} - u_i) / h_a)^2
//        + l^2 [ sum_pure ((u_{i-e_a} - 2 u_i + u_{i+e_a}) / h_a^2)^2
//              + 2 sum_mixed ((u_{i+e_a+e_b} - u_{i+e_a} - u_{i+e_b} + u_i) / (h_a h_b))^2 ]
//
//   over every face-adjacent pair (membrane), every collinear triple (pure) and every 2x2 cell in
//   every pair of axes a < b (mixed) whose voxels all lie within the grid; h_a is the spacing of
//   axis a and l the length scale, both in millimetres. See the commentary above
//   Denoise::condition_noise_map for why the energy takes this form.
//
// Every array here is a dense 3D field in canonical order -- index i + n_0 (j + n_1 k) -- so that
//   the system assembled from it is independent of the memory layout of any image it was read from.
namespace MR::Denoise::NoiseFill {

using grid_size_type = std::array<ssize_t, 3>;
using grid_spacing_type = std::array<default_type, 3>;

// The reduced normal equations A u_H = b of E, in double precision.
// - "unknowns" holds the canonical index of the voxel of each unknown, in increasing order; unknown n
//   is row and column n of A.
// - A is stored in full (both triangles), and is symmetric bit for bit: every product that enters
//   entry (r, s) enters (s, r) in the same order. It is positive definite whenever at least one voxel
//   is not a hole, the membrane term alone connecting every hole to the data.
// - E(u_H) = u_H^T A u_H - 2 b^T u_H + const.
struct System {
  Eigen::SparseMatrix<double> A;
  Eigen::VectorXd b;
  std::vector<size_t> unknowns;
};

// Assemble the reduced system of the non-finite voxels of "x" (the holes); every finite voxel is
//   data. The length scale must be finite and non-negative; and, for A to be positive definite in
//   double precision and not only in exact arithmetic, within the bounds stated with
//   max_noise_fill_length_scale_ratio for this grid: l <= h * min(max_noise_fill_length_scale_ratio,
//   max_noise_fill_scale_extent_product * h / E), with h the finest of the spacings and E the
//   largest of size[a] * spacing[a]. condition_noise_map() enforces this. Every entry of A and b is
//   finite.
System assemble(const std::vector<double> &x,
                const grid_size_type &size,
                const grid_spacing_type &spacing,
                const default_type length_scale);

struct Report {
  size_t unknowns = 0;
  // Conjugate-gradient iterations performed, and the relative residual |b - A u| / |b| attained.
  ssize_t iterations = 0;
  default_type error = 0.0;
  bool converged = true;
  // False if the multigrid preconditioner could not be constructed and a diagonal one was used;
  //   otherwise the number of grid levels of its hierarchy.
  bool multigrid = true;
  size_t levels = 0;
};

// Replace every non-finite voxel of "x" by the minimiser of E, solved by multigrid-preconditioned
//   conjugate gradients at the tolerance and iteration limit of "parameters". At least one voxel of "x" must
//   be finite. An iterate that fails to converge is accepted if finite, and reported as such;
//   a non-finite one throws.
Report solve(std::vector<double> &x,
             const grid_size_type &size,
             const grid_spacing_type &spacing,
             const NoiseFillParameters &parameters);

// solve() applied to a 3D image of x = log(sigma^2), NaN at its holes, whose own voxel spacings
//   are the h_a of the energy. Only the holes are written.
Report fill(Image<float> &log_map, const NoiseFillParameters &parameters);

} // namespace MR::Denoise::NoiseFill
