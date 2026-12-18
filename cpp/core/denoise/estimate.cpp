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

#include "denoise/estimate.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>

#include "interp/cubic.h"
#include "math/math.h"

namespace MR::Denoise {

template <typename F>
Estimate<F>::Estimate(const Image<F> &image,
                      std::shared_ptr<SpatialSubsample> subsample,
                      std::shared_ptr<Kernel::Base> kernel,
                      decomp_type decomp,
                      std::shared_ptr<Estimator::Base> estimator,
                      Exports &exports,
                      const ssize_t null_rank,
                      const bool enable_recon,
                      std::shared_ptr<const Partitioning> level_partitioning,
                      std::vector<ssize_t> volume_group,
                      const demean_site_t demean_site,
                      const ssize_t kernel_num_partitions)
    : m(Denoise::num_volumes(image)),
      subsample(subsample),
      kernel(kernel),
      decomp(decomp),
      estimator(estimator),
      null_rank(null_rank),
      enable_recon(enable_recon),
      X(m, kernel->estimated_size()),
      SVD(decomp == decomp_type::BDCSVD ? m : 0,
          decomp == decomp_type::BDCSVD ? kernel->estimated_size() : 0,
          enable_recon ? (Eigen::ComputeThinU | Eigen::ComputeThinV) : Eigen::EigenvaluesOnly),
      XtX(decomp == decomp_type::SELFADJOINT ? std::min(m, kernel->estimated_size()) : 0,
          decomp == decomp_type::SELFADJOINT ? std::min(m, kernel->estimated_size()) : 0),
      eig(decomp == decomp_type::SELFADJOINT ? std::min(m, kernel->estimated_size()) : 0),
      s(std::min(m, kernel->estimated_size())),
      level_partitioning(level_partitioning),
      kernel_num_partitions(kernel_num_partitions),
      active_part(nullptr),
      volume_group(std::move(volume_group)),
      num_demean_groups(this->volume_group.empty()
                            ? 0
                            : (*std::max_element(this->volume_group.begin(), this->volume_group.end()) + 1)),
      demean_site(demean_site),
      exports(exports) {
  // If input image is > 4D, should have been preconditioned into 4D
  assert(image.ndim() == 4);
  // Being told to demean here presupposes the group labels that define the means to subtract;
  //   the converse does not hold (the labels also stratify the partitioning, so they are supplied
  //   whenever partitioning is active, including when the preconditioner did the demeaning).
  assert(demean_site != demean_site_t::ESTIMATOR || !this->volume_group.empty());
  no_data_counter.store(0, std::memory_order_release);
  pca_failure_counter.store(0, std::memory_order_release);
  no_threshold_counter.store(0, std::memory_order_release);
  allocate_partition_storage();
}

template <typename F>
Estimate<F>::Estimate(const Estimate<F> &that)
    : m(that.m),
      subsample(that.subsample),
      kernel(that.kernel),
      decomp(that.decomp),
      estimator(that.estimator),
      null_rank(that.null_rank),
      enable_recon(that.enable_recon),
      X(m, kernel->estimated_size()),
      SVD(decomp == decomp_type::BDCSVD ? m : 0,
          decomp == decomp_type::BDCSVD ? kernel->estimated_size() : 0,
          enable_recon ? (Eigen::ComputeThinU | Eigen::ComputeThinV) : Eigen::EigenvaluesOnly),
      XtX(decomp == decomp_type::SELFADJOINT ? std::min(m, kernel->estimated_size()) : 0,
          decomp == decomp_type::SELFADJOINT ? std::min(m, kernel->estimated_size()) : 0),
      eig(decomp == decomp_type::SELFADJOINT ? std::min(m, kernel->estimated_size()) : 0),
      s(std::min(m, kernel->estimated_size())),
      level_partitioning(that.level_partitioning),
      kernel_num_partitions(that.kernel_num_partitions),
      active_part(nullptr),
      volume_group(that.volume_group),
      num_demean_groups(that.num_demean_groups),
      demean_site(that.demean_site),
      exports(that.exports) {
  allocate_partition_storage();
}

// Choose the partitioning for the patch centred at "voxel": the shared per-level assignment, a
//   freshly drawn per-kernel assignment (seeded deterministically by the voxel so it is identical
//   between the Estimate and Recon evaluations and reproducible across runs/threads), or none.
template <typename F> void Estimate<F>::select_partitioning(const Kernel::Voxel::index_type &voxel) {
  if (level_partitioning && level_partitioning->num_partitions() > 1) {
    active_part = level_partitioning.get();
  } else if (kernel_num_partitions > 1) {
    // Spatial hash of the patch centre (Teschner et al.) → reproducible per-voxel seed.
    const uint32_t seed = uint32_t((uint32_t(voxel[0]) * 73856093u) ^ (uint32_t(voxel[1]) * 19349663u) ^
                                   (uint32_t(voxel[2]) * 83492791u));
    Math::RNG rng(seed);
    patch_partition = partition_volumes(m, volume_group, kernel_num_partitions, rng);
    active_part = (patch_partition.num_partitions() > 1) ? &patch_partition : nullptr;
  } else {
    active_part = nullptr;
  }
}

template <typename F> void Estimate<F>::allocate_partition_storage() {
  if (!partitioning_enabled())
    return;
  const ssize_t P = configured_partitions();
  Xsub_partition.resize(P);
  s_partition.resize(P);
  // Spectrum is not default-constructible (it has no meaning without eigenvalues to describe),
  //   so only the capacity is claimed here; the entries themselves are emplaced per patch.
  spectra.reserve(P);
  // means_partition is used as demean scratch in both the estimation and reconstruction passes
  //   (and read back by Recon to re-add the per-group means), so allocate it unconditionally.
  means_partition.resize(P);
  if (enable_recon) {
    U_partition.resize(P);
    V_partition.resize(P);
    evec_partition.resize(P);
    sv_partition.resize(P);
  }
}

template <typename F> void Estimate<F>::operator()(Image<F> &dwi) {

  // There are two options here for looping in the presence of subsampling:
  // 1. Loop over the input image
  //    Skip voxels that don't lie at the centre of a patch
  //    Have to transform input image voxel indices to subsampled image voxel indices for some optional outputs
  // 2. Loop over the subsampled image
  //    In some use cases there may not be any image created that conforms to this voxel grid
  //    Have to transform the subsampled voxel index into an input image voxel index for the centre of the patch
  // Going to go with 1. for now, as for 2. may not have a suitable image over which to loop
  Kernel::Voxel::index_type voxel({dwi.index(0), dwi.index(1), dwi.index(2)});
  if (!subsample->process(voxel))
    return;

  // Select this patch's partitioning (shared per-level, or a per-kernel assignment drawn from a
  //   voxel-seeded RNG, or none). active_part is then used throughout this evaluation.
  select_partitioning(voxel);

  // Load list of voxels from which to import data
  patch = (*kernel)(voxel);
  const ssize_t n = patch.voxels.size();
  const ssize_t r = std::min(m, n);

  // Expand local storage if necessary
  if (n > X.cols()) {
    DEBUG("Expanding data matrix storage from " + str(m) + "x" + str(X.cols()) + " to " + str(m) + "x" + str(n));
    X.resize(m, n);
  }
  if (decomp == decomp_type::SELFADJOINT && r > XtX.cols()) {
    DEBUG("Expanding decomposition matrix storage from " + str(X.rows()) + " to " + str(r));
    XtX.resize(r, r);
  }
  if (r > s.size()) {
    DEBUG("Expanding eigenvalue storage from " + str(s.size()) + " to " + str(r));
    s.resize(r);
  }

  // Fill matrices with NaN when in debug mode;
  //   make sure results from one voxel are not creeping into another
  //   due to use of block oberations to prevent memory re-allocation
  //   in the presence of variation in kernel sizes
#ifndef NDEBUG
  X.fill(std::numeric_limits<F>::signaling_NaN());
  XtX.fill(std::numeric_limits<F>::signaling_NaN());
  s.fill(std::numeric_limits<default_type>::signaling_NaN());
#endif

  if (n == 0) {
    threshold = Estimator::Result();
    no_data_counter.fetch_add(1, std::memory_order_relaxed);
    write_empty_patch_exports(voxel);
    return;
  }

  load_data(dwi);
  assert(X.leftCols(n).allFinite());

  // Compute the eigendecomposition(s) and estimate the signal/noise threshold.
  bool successful_decomposition = false;
  if (partitioned()) {
    // Split the volumes into partitions, decompose each independently, and estimate a single
    //   noise level (with a per-partition rank) from the pooled spectrum.
    successful_decomposition = compute_partitions(n);
    if (successful_decomposition)
      threshold = (*estimator)(spectra, patch.centre_realspace);
    else {
      threshold = Estimator::Result();
      pca_failure_counter.fetch_add(1, std::memory_order_relaxed);
    }
  } else {
    switch (decomp) {
    case decomp_type::BDCSVD: {
      SVD.compute(X.leftCols(n), enable_recon ? (Eigen::ComputeThinU | Eigen::ComputeThinV) : Eigen::EigenvaluesOnly);
      successful_decomposition = SVD.info() == Eigen::Success;
      if (successful_decomposition) {
        // eigenvalues sorted in increasing order:
        s.head(r) = SVD.singularValues().array().reverse().square().template cast<double>();
      }
    } break;
    case decomp_type::SELFADJOINT: {
      if (m <= n)
        XtX.topLeftCorner(r, r).template triangularView<Eigen::Lower>() = X.leftCols(n) * X.leftCols(n).adjoint();
      else
        XtX.topLeftCorner(r, r).template triangularView<Eigen::Lower>() = X.leftCols(n).adjoint() * X.leftCols(n);
      eig.compute(XtX.topLeftCorner(r, r), enable_recon ? Eigen::ComputeEigenvectors : Eigen::EigenvaluesOnly);
      successful_decomposition = eig.info() == Eigen::Success;
      if (successful_decomposition) {
        // eigenvalues sorted in increasing order,
        //   additionally clamping any negtive values to zero:
        s.head(r) = eig.eigenvalues().template cast<double>().cwiseMax(0.0);
      }
    } break;
    }

    if (successful_decomposition) {
      to_per_channel(s, r);
      // Threshold determination, possibly via Marchenko-Pastur.
      // The whole patch is described as the single partition that it is; "s" is the reusable
      //   eigenvalue buffer, which the Spectrum truncates to this patch's r components.
      threshold = (*estimator)(Spectrum(s, m, n, null_rank), patch.centre_realspace);
    } else {
      s.head(r).fill(std::numeric_limits<double>::signaling_NaN());
      threshold = Estimator::Result();
      pca_failure_counter.fetch_add(1, std::memory_order_relaxed);
    }
  }

  // A decomposition that succeeded but yielded no usable threshold is a different event from one
  //   that failed to converge, and is counted separately (see the two counters in Estimate).
  if (successful_decomposition && !bool(threshold))
    no_threshold_counter.fetch_add(1, std::memory_order_relaxed);

  // Store additional output maps if requested
  auto ss_index = subsample->in2ss(voxel);
  if (exports.noise_out.valid()) {
    // Per-channel noise level, for complex input as much as for magnitude: the eigenvalues from
    //   which sigma2 was derived were rescaled on that basis at to_per_channel() above.
    // This is the ONE place at which Estimator::Result's "no usable threshold" convention
    //   (sigma2 == 0, via operator bool()) is converted into the map-level convention (NaN); see
    //   Denoise::noise_level_is_valid(). Every route to an unusable threshold arrives here alike:
    //   a decomposition that failed to converge, an imposed rank equal to the available rank,
    //   MRM2023's peel-off classifying every component as signal, a degenerate spectrum whose
    //   noise components are identically zero, and an imposed estimator handed a level it could
    //   not use. None of them yields a noise level at this voxel, and the map says so with the one
    //   sentinel.
    assign_pos_of(ss_index).to(exports.noise_out);
    exports.noise_out.value() = bool(threshold)                                //
                                    ? float(std::sqrt(threshold.sigma2))       //
                                    : std::numeric_limits<float>::quiet_NaN(); //
  }
  // The two signal/noise boundaries are exported separately because they are separate quantities
  //   (see Estimator::Result). lambda+ is the boundary the model predicts from the noise level and
  //   the Casorati aspect ratio, and is written on the normalised eigenvalue scale on which the
  //   estimators work; the maximal noise eigenvalue is the boundary the data actually realised, and
  //   is written STANDARDISED (divided by the patch's own Marchenko-Pastur edge), because the
  //   aspect ratio varies between patches wherever the kernel size does, and only the standardised
  //   value is therefore comparable from voxel to voxel -- and directly against the square of the
  //   -noise_out map, which it equals when the cut lands exactly on the edge.
  // Both are NaN, rather than the signalling NaN of a default-constructed Result, where no usable
  //   threshold was found; as for -noise_out.
  // Whether a valid noise level was ESTIMATED here, recorded before any conditioning fills the
  //   voxel in. This is the same test that decides what noise_out receives, evaluated at the same
  //   moment, so the two cannot disagree.
  if (exports.noise_valid.valid()) {
    assign_pos_of(ss_index).to(exports.noise_valid);
    exports.noise_valid.value() = bool(threshold);
  }
  if (exports.lamplus.valid()) {
    assign_pos_of(ss_index).to(exports.lamplus);
    exports.lamplus.value() = bool(threshold)                                //
                                  ? float(threshold.lamplus)                 //
                                  : std::numeric_limits<float>::quiet_NaN(); //
  }
  if (exports.lammax_noise.valid()) {
    assign_pos_of(ss_index).to(exports.lammax_noise);
    exports.lammax_noise.value() = bool(threshold)                                    //
                                       ? float(threshold.lammax_noise_standardized()) //
                                       : std::numeric_limits<float>::quiet_NaN();     //
  }
  if (exports.rank_pcanonzero.valid()) {
    assign_pos_of(ss_index).to(exports.rank_pcanonzero);
    if (partitioned()) {
      // Pooled count of nonzero components across partitions.
      ssize_t total = 0;
      for (const auto &spectrum : spectra)
        total += spectrum.rnz();
      exports.rank_pcanonzero.value() = total;
    } else {
      exports.rank_pcanonzero.value() = rank_nonzero(m, n, null_rank);
    }
  }
  if (exports.rank_input.valid()) {
    assign_pos_of(ss_index).to(exports.rank_input);
    if (!successful_decomposition)
      exports.rank_input.value() = 0;
    else if (partitioned()) {
      // Total *signal* rank across partitions = pooled total rank - pooled noise count. The
      //   regressed group-mean components are deliberately excluded here (mirroring the single-PCA
      //   path, whose per-iteration value is also signal-only): they are added back, as a constant
      //   group count, only to the final exported maps (see the reconciliation in the commands).
      //   Keeping this value mean-free also makes it the correct per-partition signal density once
      //   divided by the partition count when forming rank_per_mm for the next iteration's kernel.
      ssize_t total_r = 0;
      for (const auto &spectrum : spectra)
        total_r += spectrum.r();
      exports.rank_input.value() = bool(threshold) ? (total_r - threshold.cutoff_p) : total_r;
    } else if (bool(threshold))
      exports.rank_input.value() = r - threshold.cutoff_p;
    else
      exports.rank_input.value() = r;
  }
  if (exports.max_dist.valid()) {
    assign_pos_of(ss_index).to(exports.max_dist);
    exports.max_dist.value() = patch.max_distance;
  }
  if (exports.voxelcount.valid()) {
    assign_pos_of(ss_index).to(exports.voxelcount);
    exports.voxelcount.value() = n;
  }
  if (exports.patchcount.valid() || exports.saving_eigenspectra()) {
    std::lock_guard<std::mutex> lock(Estimate<F>::mutex);
    if (exports.patchcount.valid()) {
      for (const auto &v : patch.voxels) {
        assign_pos_of(v.index).to(exports.patchcount);
        exports.patchcount.value() = exports.patchcount.value() + 1;
      }
    }
    if (exports.saving_eigenspectra()) {
      if (partitioned()) {
        // Export the pooled, descending, qnz-normalised spectrum across partitions (raw
        //   per-partition eigenvalues are on incommensurable scales).
        ssize_t total = 0;
        for (const auto &spectrum : spectra)
          total += spectrum.r();
        eigenvalues_type pooled(total);
        ssize_t idx = 0;
        for (const auto &spectrum : spectra) {
          for (ssize_t i = 0; i != spectrum.r(); ++i)
            pooled[idx++] = spectrum.normalized(i);
        }
        std::sort(pooled.data(), pooled.data() + pooled.size(), std::greater<double>());
        exports.add_eigenspectrum(pooled);
      } else {
        exports.add_eigenspectrum(s);
      }
    }
  }
}

// Every per-patch export of the estimation, at processed position "voxel", for a patch with no
//   members (see the explanation accompanying the declaration). -patchcount and the eigenspectra
//   are not written: a patch with no members contributes to neither.
template <typename F> void Estimate<F>::write_empty_patch_exports(const Kernel::Voxel::index_type &voxel) {
  constexpr float NaN = std::numeric_limits<float>::quiet_NaN();
  auto ss_index = subsample->in2ss(voxel);
  // As for any other patch without a usable threshold, -noise_out receives NaN (to be imputed by
  //   the conditioning of the noise level map), and the voxel is absent from -noise_valid.
  for (Image<float> *image : {&exports.noise_out, &exports.lamplus, &exports.lammax_noise, &exports.max_dist}) {
    if (image->valid()) {
      assign_pos_of(ss_index).to(*image);
      image->value() = NaN;
    }
  }
  if (exports.noise_valid.valid()) {
    assign_pos_of(ss_index).to(exports.noise_valid);
    exports.noise_valid.value() = false;
  }
  for (Image<uint16_t> *image : {&exports.rank_pcanonzero, &exports.rank_input, &exports.voxelcount}) {
    if (image->valid()) {
      assign_pos_of(ss_index).to(*image);
      image->value() = 0;
    }
  }
}

template <typename F> void Estimate<F>::report_warnings() const {
  const ssize_t no_data_count = no_data_counter.load(std::memory_order_acquire);
  if (no_data_count > 0) {
    WARN("A total of " + str(no_data_count) + " PCA kernels had no input data");
  }
  const ssize_t pca_failure_count = pca_failure_counter.load(std::memory_order_acquire);
  if (pca_failure_count > 0) {
    WARN("A total of " + str(pca_failure_count) + " PCA kernels failed to converge");
  }
  // An imposed estimator handed an unusable noise level reports here rather than throwing: this
  //   count is accumulated inside a ThreadedLoop functor, from which an exception cannot safely
  //   unwind, and FAIL() writing per voxel from every thread would interleave and flood the
  //   terminal. Reported once, after the loop, at error level: the conditioned map from which the
  //   level is drawn is finite and strictly positive by construction, so a non-zero count says
  //   "this cannot happen and did" while still letting the run complete with those voxels marked
  //   invalid.
  const ssize_t unusable_sigma = estimator ? estimator->unusable_sigma_count() : 0;
  if (unusable_sigma > 0) {
    FAIL("At " + str(unusable_sigma) +
         " patch(es) the imposed noise level was not finite and positive;"
         " those patches were left unprocessed");
  }
  const ssize_t no_threshold = no_threshold_counter.load(std::memory_order_acquire);
  if (no_threshold > 0) {
    // Not a numerical failure: these decompositions succeeded, and the estimator declined to place
    //   a signal/noise boundary within them. Reported at INFO because for some configurations it is
    //   the expected outcome (-fixed_rank set to the available rank produces it at every patch).
    INFO("A total of " + str(no_threshold) +
         " PCA kernels were decomposed successfully but yielded no usable signal/noise threshold");
  }
}

template <typename F> bool Estimate<F>::compute_partitions(const ssize_t n) {
  assert(active_part->num_volumes() == m);
  const ssize_t P = active_part->num_partitions();
  bool all_ok = true;
  spectra.clear();
  for (ssize_t p = 0; p != P; ++p) {
    const std::vector<ssize_t> &rows = active_part->volumes(p);
    const ssize_t m_p = ssize_t(rows.size());

    // Extract this partition's sub-block: its m_p volume rows, all n patch-voxel columns.
    MatrixType &Xp = Xsub_partition[p];
    Xp.resize(m_p, n);
    for (ssize_t li = 0; li != m_p; ++li)
      Xp.row(li) = X.row(rows[li]).head(n);

    // Per-(group) per-column demeaning within the partition, keeping the subtracted mean
    //   orthogonal to this partition's PCA; rp_p counts the demeaning groups present (each
    //   contributes one regressed-out / assumed-zero component). The means are retained for
    //   Recon to re-add to the reconstructed data.
    ssize_t rp_p = 0;
    if (demean_site == demean_site_t::ESTIMATOR) {
      assert(!volume_group.empty());
      MatrixType &means = means_partition[p];
      means.setZero(num_demean_groups, n);
      std::vector<ssize_t> counts(num_demean_groups, 0);
      for (ssize_t li = 0; li != m_p; ++li) {
        const ssize_t g = volume_group[rows[li]];
        means.row(g) += Xp.row(li);
        ++counts[g];
      }
      for (ssize_t g = 0; g != num_demean_groups; ++g) {
        if (counts[g] > 0) {
          // A group represented in this partition by a single volume cannot be demeaned: the
          //   subtraction below would zero that row outright. partition_volumes() guarantees that
          //   every populated (group, partition) cell holds at least two volumes, refusing the
          //   partitioning outright where the group sizes make that unachievable.
          assert(counts[g] >= 2);
          means.row(g) /= F(double(counts[g]));
          ++rp_p;
        }
      }
      for (ssize_t li = 0; li != m_p; ++li)
        Xp.row(li) -= means.row(volume_group[rows[li]]);
    }

    const ssize_t r_p = std::min(m_p, n);
    if (s_partition[p].size() < r_p)
      s_partition[p].resize(r_p);
    // Bind this partition's eigenvalue storage to the dimensions of the decomposition about to
    //   fill it. Deferred until after any resize of that storage, which would otherwise leave the
    //   Spectrum's view of it dangling.
    spectra.emplace_back(s_partition[p], m_p, n, rp_p);

    bool ok = false;
    switch (decomp) {
    case decomp_type::BDCSVD: {
      SVD.compute(Xp, enable_recon ? (Eigen::ComputeThinU | Eigen::ComputeThinV) : Eigen::EigenvaluesOnly);
      ok = SVD.info() == Eigen::Success;
      if (ok) {
        s_partition[p].head(r_p) = SVD.singularValues().array().reverse().square().template cast<double>();
        if (enable_recon) {
          U_partition[p] = SVD.matrixU();
          V_partition[p] = SVD.matrixV();
          sv_partition[p] = SVD.singularValues();
        }
      }
    } break;
    case decomp_type::SELFADJOINT: {
      if (r_p > XtX.cols())
        XtX.resize(r_p, r_p);
      if (m_p <= n)
        XtX.topLeftCorner(r_p, r_p).template triangularView<Eigen::Lower>() = Xp * Xp.adjoint();
      else
        XtX.topLeftCorner(r_p, r_p).template triangularView<Eigen::Lower>() = Xp.adjoint() * Xp;
      eig.compute(XtX.topLeftCorner(r_p, r_p), enable_recon ? Eigen::ComputeEigenvectors : Eigen::EigenvaluesOnly);
      ok = eig.info() == Eigen::Success;
      if (ok) {
        s_partition[p].head(r_p) = eig.eigenvalues().template cast<double>().cwiseMax(0.0);
        if (enable_recon)
          evec_partition[p] = eig.eigenvectors();
      }
    } break;
    }
    if (ok) {
      to_per_channel(s_partition[p], r_p);
    } else {
      all_ok = false;
      s_partition[p].head(r_p).fill(std::numeric_limits<double>::signaling_NaN());
    }
  }
  return all_ok;
}

template <typename F> void Estimate<F>::to_per_channel(eigenvalues_type &s, const ssize_t count) {
  // Exactly 1.0 for real-valued input and exactly 0.5 for complex. Both are binary powers, so this
  //   is an exact scaling of every eigenvalue in either case: real-valued data are left
  //   bit-identical, and the complex rescaling introduces no rounding of its own.
  // Applied unconditionally rather than under "if constexpr": one pass over min(m, n) doubles is
  //   negligible beside the decomposition that produced them, and a branch here would only invite
  //   the two data types' handling to drift apart.
  constexpr double scale = 1.0 / casorati_entry_channels<F>();
  s.head(count) *= scale;
}

template <typename F>
bool Estimate<F>::project_patch(
    const SpectrumFilter &filter, const bool centre_only, MatrixType &Xr, vector_type &w, Moments &moments) {
  assert(enable_recon);
  const ssize_t n = patch.voxels.size();
  const ssize_t ncols = centre_only ? 1 : n;
  const ssize_t centre = patch.centre_index;
  assert(!centre_only || centre >= 0);
  if (Xr.rows() != m || Xr.cols() < ncols)
    Xr.resize(m, ncols);
#ifndef NDEBUG
  // Fill matrices with NaN when in debug mode;
  //   make sure results from one voxel are not creeping into another
  //   due to use of block operations to prevent memory re-allocation
  //   in the presence of variation in kernel sizes
  Xr.fill(std::numeric_limits<default_type>::signaling_NaN());
  w.fill(std::numeric_limits<default_type>::signaling_NaN());
#endif
  moments = Moments();

  if (!partitioned()) {
    // The whole patch is described as the single partition that it is; "s" is the reusable
    //   eigenvalue buffer, which the Spectrum truncates to this patch's r components.
    if (!filter.weights(Spectrum(s, m, n, null_rank), threshold, -1, w, moments)) {
      if (centre_only)
        Xr.leftCols(1).noalias() = X.col(centre);
      else
        Xr.leftCols(n).noalias() = X.leftCols(n);
      return false;
    }
    const ssize_t r = std::min(m, n);
    switch (decomp) {
    case decomp_type::BDCSVD: {
      assert(SVD.matrixU().allFinite());
      assert(SVD.matrixV().allFinite());
      assert(SVD.singularValues().allFinite());
      // TODO Re-try reconstruction without use of V:
      //   https://github.com/MRtrix3/mrtrix3/pull/2906/commits/eb34f3c57dd460d2b3bd86b9653066be15e916c6
      // It might be that in the case of anything other than EXCLUSIVE,
      //   computing V is no more expensive than doing the full patch reconstruction in its absence,
      //   whereas for EXCLUSIVE since only a small portion of V is used it's worthwhile
      if (centre_only)
        Xr.leftCols(1).noalias() =                            //
            SVD.matrixU() *                                   //
            (w.head(r).reverse().template cast<F>().array() * //
             SVD.singularValues().array())
                .matrix()
                .asDiagonal() *                  //
            SVD.matrixV().row(centre).adjoint(); //
      else
        Xr.leftCols(n).noalias() =                            //
            SVD.matrixU() *                                   //
            (w.head(r).reverse().template cast<F>().array() * //
             SVD.singularValues().array())
                .matrix()
                .asDiagonal() *      //
            SVD.matrixV().adjoint(); //
    } break;
    case decomp_type::SELFADJOINT: {
      if (m <= n) {
        if (centre_only)
          Xr.leftCols(1).noalias() =                                //
              eig.eigenvectors() *                                  //
              (w.head(r).template cast<F>().matrix().asDiagonal() * //
               (eig.eigenvectors().adjoint() * X.col(centre)));     //
        else
          Xr.leftCols(n).noalias() =                                //
              eig.eigenvectors() *                                  //
              (w.head(r).template cast<F>().matrix().asDiagonal() * //
               (eig.eigenvectors().adjoint() * X.leftCols(n)));     //
      } else {
        if (centre_only)
          Xr.leftCols(1).noalias() =                                 //
              X.leftCols(n) *                                        //
              (eig.eigenvectors() *                                  //
               (w.head(r).template cast<F>().matrix().asDiagonal() * //
                eig.eigenvectors().adjoint().col(centre)));          //
        else
          Xr.leftCols(n).noalias() =                                 //
              X.leftCols(n) *                                        //
              (eig.eigenvectors() *                                  //
               (w.head(r).template cast<F>().matrix().asDiagonal() * //
                eig.eigenvectors().adjoint()));                      //
      }
    } break;
    }
    assert(Xr.leftCols(ncols).allFinite());
    return true;
  }

  // Volume partitioning: each partition is filtered with its own spectrum (and, for truncation,
  //   its own noise-component count) but the single pooled noise level, forward-projected
  //   independently, and its rows scattered back into the full set of volumes.
  const ssize_t P = active_partitioning().num_partitions();
  for (ssize_t p = 0; p != P; ++p) {
    const std::vector<ssize_t> &rows = active_partitioning().volumes(p);
    // Every dimension of this partition's decomposition, in correspondence with its eigenvalues,
    //   as resolved once when the decomposition was performed.
    const Spectrum &spectrum = spectra[p];
    const ssize_t m_p = spectrum.m();
    const ssize_t r_p = spectrum.r();

    Moments moments_p;
    const bool filtered = filter.weights(spectrum, threshold, p, w, moments_p);
    moments += moments_p;

    // Threshold invalid for this patch: copy the (un-denoised) input rows through unchanged.
    if (!filtered) {
      for (ssize_t li = 0; li != m_p; ++li) {
        if (centre_only)
          Xr(rows[li], 0) = X(rows[li], centre);
        else
          Xr.row(rows[li]).head(n) = X.row(rows[li]).head(n);
      }
      continue;
    }

    // Forward-project this partition's filtered spectrum (in the demeaned domain). The diagonal
    //   weight expressions are written inline (not stored) to avoid dangling references to the
    //   temporary coefficient-wise array.
    Xr_partition.resize(m_p, ncols);
    switch (decomp) {
    case decomp_type::BDCSVD: {
      const MatrixType &U = U_partition[p];
      const MatrixType &V = V_partition[p];
      if (centre_only)
        Xr_partition.noalias() =
            U * (w.head(r_p).reverse().template cast<F>().array() * sv_partition[p].array()).matrix().asDiagonal() *
            V.row(centre).adjoint();
      else
        Xr_partition.noalias() =
            U * (w.head(r_p).reverse().template cast<F>().array() * sv_partition[p].array()).matrix().asDiagonal() *
            V.adjoint();
    } break;
    case decomp_type::SELFADJOINT: {
      const MatrixType &evec = evec_partition[p];
      const MatrixType &Xp = Xsub_partition[p];
      if (m_p <= n) {
        if (centre_only)
          Xr_partition.noalias() =
              evec * (w.head(r_p).template cast<F>().matrix().asDiagonal() * (evec.adjoint() * Xp.col(centre)));
        else
          Xr_partition.noalias() =
              evec * (w.head(r_p).template cast<F>().matrix().asDiagonal() * (evec.adjoint() * Xp));
      } else {
        if (centre_only)
          Xr_partition.noalias() =
              Xp * (evec * (w.head(r_p).template cast<F>().matrix().asDiagonal() * evec.adjoint().col(centre)));
        else
          Xr_partition.noalias() =
              Xp * (evec * (w.head(r_p).template cast<F>().matrix().asDiagonal() * evec.adjoint()));
      }
    } break;
    }

    // Re-add the per-(group) stabilised-domain means subtracted prior to decomposition.
    if (demean_site == demean_site_t::ESTIMATOR) {
      assert(!volume_group.empty());
      const MatrixType &means = means_partition[p];
      for (ssize_t li = 0; li != m_p; ++li) {
        const ssize_t g = volume_group[rows[li]];
        if (centre_only)
          Xr_partition(li, 0) += means(g, centre);
        else
          Xr_partition.row(li).head(n) += means.row(g);
      }
    }

    // Scatter this partition's reconstructed rows into the full set of volumes.
    for (ssize_t li = 0; li != m_p; ++li) {
      if (centre_only)
        Xr(rows[li], 0) = Xr_partition(li, 0);
      else
        Xr.row(rows[li]).head(n) = Xr_partition.row(li).head(n);
    }
  }
  return bool(threshold);
}

template <typename F> void Estimate<F>::load_data(Image<F> &image) {
  const Kernel::Voxel::index_type pos({image.index(0), image.index(1), image.index(2)});
  for (ssize_t i = 0; i != patch.voxels.size(); ++i) {
    assign_pos_of(patch.voxels[i].index, 0, 3).to(image);
    X.col(i) = image.row(3);
  }
  assign_pos_of(pos, 0, 3).to(image);
}

template class Estimate<float>;
template class Estimate<cfloat>;
template class Estimate<double>;
template class Estimate<cdouble>;

} // namespace MR::Denoise
