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

#include "denoise/noise_fill.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>

#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SparseCholesky>

#include "exception.h"
#include "mrtrix.h"

namespace MR::Denoise::NoiseFill {

namespace {

using offset_type = std::array<ssize_t, 3>;

// Every displacement between two voxels of one term: 0, +-e_a and +-2 e_a along each axis, and
//   +-e_a +-e_b across each pair of axes. Each unknown's row of A therefore has at most these 25
//   entries, so they are accumulated into a fixed table of 25 slots per unknown rather than as one
//   triplet per product, which for a large map would need several times the memory of A itself.
constexpr size_t num_slots = 25;

class Stencil {
public:
  explicit Stencil(const grid_size_type &size) {
    for (auto &entry : lookup)
      entry = -1;
    std::vector<offset_type> all{{0, 0, 0}};
    for (ssize_t a = 0; a != 3; ++a) {
      for (const ssize_t step : {ssize_t(-2), ssize_t(-1), ssize_t(1), ssize_t(2)}) {
        offset_type d{0, 0, 0};
        d[a] = step;
        all.push_back(d);
      }
      for (ssize_t b = a + 1; b != 3; ++b) {
        for (const ssize_t sa : {ssize_t(-1), ssize_t(1)}) {
          for (const ssize_t sb : {ssize_t(-1), ssize_t(1)}) {
            offset_type d{0, 0, 0};
            d[a] = sa;
            d[b] = sb;
            all.push_back(d);
          }
        }
      }
    }
    assert(all.size() == num_slots);
    // Ordered by the displacement of canonical index each offset produces. The canonical index is
    //   increasing in that displacement, and so are the unknown indices, so visiting the slots of a
    //   column in this order visits its rows in increasing order, as sparse insertion wants. (Two
    //   offsets may share a displacement on a grid only one or two voxels wide, but then at most one
    //   of the two neighbours exists.)
    std::stable_sort(all.begin(), all.end(), [&](const offset_type &p, const offset_type &q) {
      return linear(p, size) < linear(q, size);
    });
    for (size_t slot = 0; slot != num_slots; ++slot) {
      offsets[slot] = all[slot];
      displacement[slot] = linear(all[slot], size);
      lookup[code(all[slot])] = ssize_t(slot);
    }
  }
  size_t slot(const offset_type &d) const {
    const ssize_t result = lookup[code(d)];
    assert(result >= 0);
    return size_t(result);
  }
  std::array<offset_type, num_slots> offsets;
  std::array<ssize_t, num_slots> displacement;

  static ssize_t linear(const offset_type &d, const grid_size_type &size) {
    return d[0] + size[0] * (d[1] + size[1] * d[2]);
  }

private:
  static size_t code(const offset_type &d) {
    assert(std::abs(d[0]) <= 2 && std::abs(d[1]) <= 2 && std::abs(d[2]) <= 2);
    return size_t((d[0] + 2) + 5 * ((d[1] + 2) + 5 * (d[2] + 2)));
  }
  std::array<ssize_t, 125> lookup;
};

// One voxel of a term: its offset from the term's anchor voxel and its coefficient.
struct Tap {
  offset_type offset;
  default_type coefficient;
};

} // namespace

System assemble(const std::vector<double> &x,
                const grid_size_type &size,
                const grid_spacing_type &spacing,
                const default_type length_scale) {
  assert(std::isfinite(length_scale) && length_scale >= 0.0);
  const size_t num_voxels = size_t(size[0] * size[1] * size[2]);
  assert(x.size() == num_voxels);

  System system;
  std::vector<ssize_t> unknown_of(num_voxels, -1);
  for (size_t v = 0; v != num_voxels; ++v) {
    if (!std::isfinite(x[v])) {
      unknown_of[v] = ssize_t(system.unknowns.size());
      system.unknowns.push_back(v);
    }
  }
  const size_t num_unknowns = system.unknowns.size();
  system.b = Eigen::VectorXd::Zero(Eigen::Index(num_unknowns));
  system.A.resize(Eigen::Index(num_unknowns), Eigen::Index(num_unknowns));
  if (num_unknowns == 0)
    return system;

  const Stencil stencil(size);
  std::vector<double> accumulator(num_unknowns * num_slots, 0.0);

  // Every term is a squared linear form w (sum_t c_t u_t)^2. Splitting its taps into unknowns and
  //   data, w (a . u_H + d)^2 contributes w a a^T to A and -w a d to b.
  const auto accumulate =
      [&](const offset_type &anchor, const Tap *taps, const size_t num_taps, const default_type weight) {
        std::array<ssize_t, 4> rows{-1, -1, -1, -1};
        default_type data = 0.0;
        bool any_unknown = false;
        for (size_t t = 0; t != num_taps; ++t) {
          const size_t v = size_t(Stencil::linear(
              {anchor[0] + taps[t].offset[0], anchor[1] + taps[t].offset[1], anchor[2] + taps[t].offset[2]}, size));
          rows[t] = unknown_of[v];
          if (rows[t] < 0)
            data += taps[t].coefficient * x[v];
          else
            any_unknown = true;
        }
        // A term over data alone is a constant of the energy.
        if (!any_unknown)
          return;
        for (size_t r = 0; r != num_taps; ++r) {
          if (rows[r] < 0)
            continue;
          system.b[rows[r]] -= weight * taps[r].coefficient * data;
          for (size_t s = 0; s != num_taps; ++s) {
            if (rows[s] < 0)
              continue;
            const offset_type d{taps[s].offset[0] - taps[r].offset[0],
                                taps[s].offset[1] - taps[r].offset[1],
                                taps[s].offset[2] - taps[r].offset[2]};
            // The coefficient product is formed before the weight is applied, so that the value added at
            //   (r, s) and at (s, r) is the same floating-point number.
            accumulator[size_t(rows[r]) * num_slots + stencil.slot(d)] +=
                weight * (taps[r].coefficient * taps[s].coefficient);
          }
        }
      };

  const default_type l2 = length_scale * length_scale;
  offset_type p{0, 0, 0};
  for (p[2] = 0; p[2] != size[2]; ++p[2]) {
    for (p[1] = 0; p[1] != size[1]; ++p[1]) {
      for (p[0] = 0; p[0] != size[0]; ++p[0]) {
        for (size_t a = 0; a != 3; ++a) {
          offset_type ea{0, 0, 0};
          ea[a] = 1;
          // Membrane: (u_{p+e_a} - u_p) / h_a, unit weight.
          if (p[a] + 1 < size[a]) {
            const Tap taps[2]{{{0, 0, 0}, -1.0 / spacing[a]}, {ea, 1.0 / spacing[a]}};
            accumulate(p, taps, 2, 1.0);
          }
          if (l2 == 0.0)
            continue;
          // Pure second difference centred on p + e_a, weight l^2.
          if (p[a] + 2 < size[a]) {
            const default_type c = 1.0 / (spacing[a] * spacing[a]);
            offset_type e2a{0, 0, 0};
            e2a[a] = 2;
            const Tap taps[3]{{{0, 0, 0}, c}, {ea, -2.0 * c}, {e2a, c}};
            accumulate(p, taps, 3, l2);
          }
          // Mixed second difference over the cell spanned by e_a and e_b, weight 2 l^2.
          for (size_t b = a + 1; b != 3; ++b) {
            if (p[a] + 1 >= size[a] || p[b] + 1 >= size[b])
              continue;
            offset_type eb{0, 0, 0};
            eb[b] = 1;
            offset_type eab = ea;
            eab[b] = 1;
            const default_type c = 1.0 / (spacing[a] * spacing[b]);
            const Tap taps[4]{{{0, 0, 0}, c}, {ea, -c}, {eb, -c}, {eab, c}};
            accumulate(p, taps, 4, 2.0 * l2);
          }
        }
      }
    }
  }

  // The accumulator holds entry (r, s) at slot (offset of s from r) of row r; both it and the
  //   pattern are symmetric, so the table read row by row is equally A read column by column.
  Eigen::VectorXi nonzeros(static_cast<Eigen::Index>(num_unknowns));
  for (size_t n = 0; n != num_unknowns; ++n)
    nonzeros[Eigen::Index(n)] =
        int(std::count_if(&accumulator[n * num_slots], &accumulator[n * num_slots] + num_slots, [](const double value) {
          return value != 0.0;
        }));
  system.A.reserve(nonzeros);
  for (size_t column = 0; column != num_unknowns; ++column) {
    const ssize_t v = ssize_t(system.unknowns[column]);
    for (size_t slot = 0; slot != num_slots; ++slot) {
      const double value = accumulator[column * num_slots + slot];
      if (value == 0.0)
        continue;
      const ssize_t row = unknown_of[size_t(v + stencil.displacement[slot])];
      assert(row >= 0);
      system.A.insert(Eigen::Index(row), Eigen::Index(column)) = value;
    }
  }
  system.A.makeCompressed();
  assert(Eigen::Map<const Eigen::VectorXd>(system.A.valuePtr(), system.A.nonZeros()).allFinite() &&
         system.b.allFinite());
  return system;
}

namespace {

// Multigrid V-cycle used as the preconditioner of the conjugate-gradient solve.
//
// A single-level preconditioner such as incomplete Cholesky is not adequate for this system. Its
//   condition number grows with the fourth power of the extent of the hole in voxels wherever the
//   thin-plate term dominates, and the iteration count of such a preconditioner with its square
//   root: for a head occupying a quarter of a 128x128x64 field of view, incomplete Cholesky needs
//   thousands of iterations, and this preconditioner tens. A multigrid cycle removes the smooth error
//   components that cause the growth on coarser grids, where they are no longer smooth.
//
// - Coarsening is geometric, by a factor of two along every axis that is longer than two voxels:
//   coarse node c sits at fine voxel 2c, and is an unknown of the coarse level only if that fine
//   voxel is an unknown of the fine level. Each column of the interpolation P therefore holds a 1 at
//   a fine unknown that no other column touches, so P has full column rank and every coarse
//   operator is positive definite.
// - Interpolation is trilinear. A fine voxel between a coarse unknown and a node that is not one
//   (data, or beyond the last fine voxel) takes the weight of the unknown alone if the missing node
//   lies beyond the grid, so that constants are reproduced up to the faces, where the natural
//   boundary conditions leave the near-constant error modes free; next to data the missing weight
//   is simply dropped, the correction being zero there.
// - Coarse operators are the Galerkin products A_c = P^T A P, so the hierarchy needs no
//   re-discretisation of the energy, and are symmetrised against rounding.
// - Smoothing is one forward Gauss-Seidel sweep before the coarse correction and one backward sweep
//   after it, which makes the cycle a symmetric positive definite operator, as conjugate gradients
//   requires of a preconditioner. The coarsest level is solved exactly by sparse Cholesky.
//
// Presents the interface Eigen's iterative solvers expect of a preconditioner. The geometry of the
//   unknowns must be supplied through setup() before the solver is given the matrix.
class MultigridPreconditioner {
public:
  using Scalar = double;
  using StorageIndex = int;
  using MatrixType = Eigen::SparseMatrix<double>;

  void setup(const MatrixType &A, const std::vector<size_t> &unknowns, const grid_size_type &size) {
    levels.clear();
    levels.emplace_back();
    Level &top = levels.back();
    top.A_storage = nullptr;
    top.A = &A;
    top.size = size;
    top.positions.reserve(unknowns.size());
    for (const size_t v : unknowns)
      top.positions.push_back(
          {ssize_t(v) % size[0], (ssize_t(v) / size[0]) % size[1], ssize_t(v) / (size[0] * size[1])});
    while (true) {
      Level &fine = levels.back();
      if (fine.positions.size() <= coarsest_size)
        break;
      Level coarse;
      if (!coarsen(fine, coarse))
        break;
      levels.push_back(std::move(coarse));
    }
    for (Level &level : levels)
      level.inverse_diagonal = level.A->diagonal().cwiseInverse();
    coarsest.compute(*levels.back().A);
    status = coarsest.info();
  }

  template <typename MatType> MultigridPreconditioner &analyzePattern(const MatType &) { return *this; }
  template <typename MatType> MultigridPreconditioner &factorize(const MatType &) { return *this; }
  template <typename MatType> MultigridPreconditioner &compute(const MatType &) { return *this; }
  Eigen::ComputationInfo info() const { return status; }
  size_t num_levels() const { return levels.size(); }

  template <typename Rhs> Eigen::VectorXd solve(const Eigen::MatrixBase<Rhs> &b) const {
    return cycle(0, Eigen::VectorXd(b));
  }

private:
  struct Level {
    std::unique_ptr<MatrixType> A_storage;
    const MatrixType *A = nullptr;
    // Interpolation from the next coarser level to this one; empty on the coarsest level.
    MatrixType P;
    Eigen::VectorXd inverse_diagonal;
    grid_size_type size;
    std::vector<std::array<ssize_t, 3>> positions;
  };

  static constexpr size_t coarsest_size = 2048;

  static bool coarsen(Level &fine, Level &coarse) {
    bool shrinks = false;
    for (size_t axis = 0; axis != 3; ++axis) {
      coarse.size[axis] = fine.size[axis] > 2 ? (fine.size[axis] - 1) / 2 + 1 : fine.size[axis];
      shrinks = shrinks || coarse.size[axis] < fine.size[axis];
    }
    if (!shrinks)
      return false;
    bool coarsened[3];
    for (size_t axis = 0; axis != 3; ++axis)
      coarsened[axis] = coarse.size[axis] < fine.size[axis];
    const size_t num_coarse_nodes = size_t(coarse.size[0] * coarse.size[1] * coarse.size[2]);
    std::vector<int> coarse_unknown(num_coarse_nodes, -1);
    const auto coarse_index = [&](const std::array<ssize_t, 3> &c) {
      return size_t(c[0] + coarse.size[0] * (c[1] + coarse.size[1] * c[2]));
    };
    for (const auto &p : fine.positions) {
      bool coincident = true;
      std::array<ssize_t, 3> c;
      for (size_t axis = 0; axis != 3; ++axis) {
        coincident = coincident && (!coarsened[axis] || p[axis] % 2 == 0);
        c[axis] = coarsened[axis] ? p[axis] / 2 : p[axis];
      }
      if (!coincident)
        continue;
      coarse_unknown[coarse_index(c)] = int(coarse.positions.size());
      coarse.positions.push_back(c);
    }
    // A level that removes less than a quarter of the unknowns, or all of them, is not worth adding;
    //   coarsening along a single axis removes about half.
    if (coarse.positions.empty() || 4 * coarse.positions.size() > 3 * fine.positions.size())
      return false;

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(8 * fine.positions.size());
    for (size_t row = 0; row != fine.positions.size(); ++row) {
      const auto &p = fine.positions[row];
      // Per axis, up to two coarse coordinates and their weights.
      std::array<std::array<std::pair<ssize_t, double>, 2>, 3> taps;
      std::array<size_t, 3> num_taps;
      for (size_t axis = 0; axis != 3; ++axis) {
        if (!coarsened[axis] || p[axis] % 2 == 0) {
          taps[axis][0] = {coarsened[axis] ? p[axis] / 2 : p[axis], 1.0};
          num_taps[axis] = 1;
        } else if (p[axis] + 1 < fine.size[axis]) {
          taps[axis][0] = {(p[axis] - 1) / 2, 0.5};
          taps[axis][1] = {(p[axis] + 1) / 2, 0.5};
          num_taps[axis] = 2;
        } else {
          taps[axis][0] = {(p[axis] - 1) / 2, 1.0};
          num_taps[axis] = 1;
        }
      }
      for (size_t a = 0; a != num_taps[0]; ++a) {
        for (size_t b = 0; b != num_taps[1]; ++b) {
          for (size_t c = 0; c != num_taps[2]; ++c) {
            const int column = coarse_unknown[coarse_index({taps[0][a].first, taps[1][b].first, taps[2][c].first})];
            if (column < 0)
              continue;
            triplets.emplace_back(int(row), column, taps[0][a].second * taps[1][b].second * taps[2][c].second);
          }
        }
      }
    }
    MatrixType &P = fine.P;
    P.resize(Eigen::Index(fine.positions.size()), Eigen::Index(coarse.positions.size()));
    P.setFromTriplets(triplets.begin(), triplets.end());
    const MatrixType AP = (*fine.A) * P;
    MatrixType PtAP = P.transpose() * AP;
    const MatrixType PtAP_t = PtAP.transpose();
    coarse.A_storage = std::make_unique<MatrixType>(0.5 * (PtAP + PtAP_t));
    coarse.A_storage->makeCompressed();
    coarse.A = coarse.A_storage.get();
    return true;
  }

  // One Gauss-Seidel sweep, forward or backward, over a matrix stored in full: column j of a
  //   symmetric matrix is its row j.
  static void sweep(const Level &level, const Eigen::VectorXd &b, Eigen::VectorXd &x, const bool forward) {
    const MatrixType &A = *level.A;
    const Eigen::Index n = A.outerSize();
    for (Eigen::Index step = 0; step != n; ++step) {
      const Eigen::Index i = forward ? step : n - 1 - step;
      double sum = b[i];
      for (MatrixType::InnerIterator it(A, i); it; ++it) {
        if (it.row() != i)
          sum -= it.value() * x[it.row()];
      }
      x[i] = sum * level.inverse_diagonal[i];
    }
  }

  Eigen::VectorXd cycle(const size_t index, const Eigen::VectorXd &b) const {
    if (index + 1 == levels.size())
      return coarsest.solve(b);
    const Level &level = levels[index];
    Eigen::VectorXd x = Eigen::VectorXd::Zero(b.size());
    sweep(level, b, x, true);
    const Eigen::VectorXd residual = b - (*level.A) * x;
    x += level.P * cycle(index + 1, level.P.transpose() * residual);
    sweep(level, b, x, false);
    return x;
  }

  std::vector<Level> levels;
  Eigen::SimplicialLDLT<MatrixType> coarsest;
  Eigen::ComputationInfo status = Eigen::InvalidInput;
};

} // namespace

Report solve(std::vector<double> &x,
             const grid_size_type &size,
             const grid_spacing_type &spacing,
             const NoiseFillParameters &parameters) {
  const System system = assemble(x, size, spacing, parameters.length_scale);
  Report report;
  report.unknowns = system.unknowns.size();
  if (report.unknowns == 0)
    return report;
  assert(report.unknowns < x.size());

  // Start from the mean of the data. This governs only how many iterations the solve takes: the
  //   system is positive definite, so its solution does not depend on where the iteration began.
  default_type sum = 0.0;
  size_t count = 0;
  for (const double value : x) {
    if (std::isfinite(value)) {
      sum += value;
      ++count;
    }
  }
  assert(count > 0);
  const Eigen::VectorXd guess = Eigen::VectorXd::Constant(Eigen::Index(report.unknowns), sum / default_type(count));

  Eigen::VectorXd u;
  const auto run = [&](auto &cg) {
    cg.setTolerance(parameters.tolerance);
    if (parameters.max_iterations > 0)
      cg.setMaxIterations(Eigen::Index(parameters.max_iterations));
    cg.compute(system.A);
    u = cg.solveWithGuess(system.b, guess);
    report.iterations = ssize_t(cg.iterations());
    report.converged = cg.info() == Eigen::Success;
  };
  Eigen::ConjugateGradient<Eigen::SparseMatrix<double>, Eigen::Lower | Eigen::Upper, MultigridPreconditioner> cg;
  cg.preconditioner().setup(system.A, system.unknowns, size);
  if (cg.preconditioner().info() == Eigen::Success) {
    report.levels = cg.preconditioner().num_levels();
    run(cg);
  } else {
    report.multigrid = false;
    Eigen::ConjugateGradient<Eigen::SparseMatrix<double>, Eigen::Lower | Eigen::Upper> diagonal_cg;
    run(diagonal_cg);
  }
  if (!u.allFinite())
    throw Exception("Least-squares fill of a noise level map produced a non-finite solution"
                    " after " +
                    str(report.iterations) + " conjugate-gradient iteration(s)");
  // Reported from the solution itself rather than from the solver's own running estimate.
  const default_type b_norm = system.b.norm();
  report.error = b_norm > 0.0 ? (system.A * u - system.b).norm() / b_norm : 0.0;

  for (size_t n = 0; n != report.unknowns; ++n)
    x[system.unknowns[n]] = u[Eigen::Index(n)];
  return report;
}

Report fill(Image<float> &log_map, const NoiseFillParameters &parameters) {
  const grid_size_type size{log_map.size(0), log_map.size(1), log_map.size(2)};
  const grid_spacing_type spacing{log_map.spacing(0), log_map.spacing(1), log_map.spacing(2)};
  std::vector<double> x(size_t(size[0] * size[1] * size[2]));
  // Indexed explicitly rather than by Loop, which follows the image's memory order.
  size_t v = 0;
  for (ssize_t k = 0; k != size[2]; ++k) {
    log_map.index(2) = k;
    for (ssize_t j = 0; j != size[1]; ++j) {
      log_map.index(1) = j;
      for (ssize_t i = 0; i != size[0]; ++i, ++v) {
        log_map.index(0) = i;
        const float value = log_map.value();
        x[v] = std::isfinite(value) ? double(value) : std::numeric_limits<double>::quiet_NaN();
      }
    }
  }
  std::vector<bool> hole(x.size());
  for (size_t n = 0; n != x.size(); ++n)
    hole[n] = !std::isfinite(x[n]);

  const Report report = solve(x, size, spacing, parameters);

  v = 0;
  for (ssize_t k = 0; k != size[2]; ++k) {
    log_map.index(2) = k;
    for (ssize_t j = 0; j != size[1]; ++j) {
      log_map.index(1) = j;
      for (ssize_t i = 0; i != size[0]; ++i, ++v) {
        if (!hole[v])
          continue;
        log_map.index(0) = i;
        log_map.value() = float(x[v]);
      }
    }
  }
  return report;
}

} // namespace MR::Denoise::NoiseFill
