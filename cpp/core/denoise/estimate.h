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

// Need to import this first to get relevant precompiler definitions
#include "denoise/denoise.h"

#include <memory>
#include <mutex>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <Eigen/Eigenvalues>

#include "denoise/denoise.h"
#include "denoise/estimator/base.h"
#include "denoise/estimator/result.h"
#include "denoise/exports.h"
#include "denoise/kernel/base.h"
#include "denoise/kernel/data.h"
#include "denoise/kernel/voxel.h"
#include "denoise/partition.h"
#include "denoise/spatial_subsample.h"
#include "denoise/spectrum.h"
#include "denoise/spectrum_filter.h"
#include "header.h"
#include "image.h"
#include "transform.h"

namespace MR::Denoise {

template <typename F> class Estimate {

public:
  using MatrixType = Eigen::Matrix<F, Eigen::Dynamic, Eigen::Dynamic>;

  Estimate(const Image<F> &image,
           std::shared_ptr<SpatialSubsample> subsample,
           std::shared_ptr<Kernel::Base> kernel,
           decomp_type decomp,
           std::shared_ptr<Estimator::Base> estimator,
           Exports &exports,
           const ssize_t null_rank = 0,
           const bool enable_recon = false,
           std::shared_ptr<const Partitioning> level_partitioning = nullptr,
           std::vector<ssize_t> volume_group = {},
           const demean_site_t demean_site = demean_site_t::NONE,
           const ssize_t kernel_num_partitions = 1);

  Estimate(const Estimate &);

  void operator()(Image<F> &dwi);

  void report_warnings() const;

protected:
  const ssize_t m;

  // Denoising configuration
  std::shared_ptr<SpatialSubsample> subsample;
  std::shared_ptr<Kernel::Base> kernel;
  decomp_type decomp;
  std::shared_ptr<Estimator::Base> estimator;
  ssize_t null_rank;
  bool enable_recon;

  // Reusable memory
  Kernel::Data patch;
  MatrixType X;

  // TODO For both BDCSVD and SelfAdjointEigenSolver,
  //   the template type is MatrixType,
  //   and it doesn't seem to be possible to define an Eigen::Block as this template type;
  //   as such, most likely in both circumstances it is actually constructing a MatrixType from Eigen::Block
  //   in order to construct the decomposition
  // What could conceivably be done instead,
  //   given that these matrices are relatively small
  //   and the number of unique patch sizes is small (though not necessarily one),
  //   would be to construct a std::map<> from patch size to PCA memory;
  //   each processing thread would allocate new memory for new patch sizes not yet encountered by it,
  //   but the total memory consumption should still be relatively small;
  //   note that "X" would be subsumed within such a mechanism also
  Eigen::BDCSVD<MatrixType> SVD;
  MatrixType XtX;
  Eigen::SelfAdjointEigenSolver<MatrixType> eig;

  eigenvalues_type s;
  Estimator::Result threshold;

  // Volume partitioning (large-series acceleration). When partitioning is in effect, each
  //   patch's volumes (rows of X) are split into P partitions and decomposed independently; the
  //   pooled spectrum is passed to the partition-aware estimator and the per-partition results
  //   are retained for reconstruction. Two modes:
  //   - per-level: a single shared assignment (level_partitioning, P>1) is reused for every
  //       patch in the iteration;
  //   - per-kernel: each patch draws its own balanced assignment of the m' volumes into
  //       kernel_num_partitions partitions, from an RNG seeded deterministically by the patch
  //       centre (so the assignment is reproducible and identical between the Estimate and Recon
  //       evaluations of the same patch). This averages each output voxel over many partitionings.
  //   A null shared assignment with kernel_num_partitions <= 1 selects the single-PCA path.
  std::shared_ptr<const Partitioning> level_partitioning;
  ssize_t kernel_num_partitions;        // P for per-kernel mode (1 ⇒ not per-kernel)
  Partitioning patch_partition;         // per-kernel scratch, rebuilt per patch
  const Partitioning *active_part;      // partitioning in force for the current patch (or nullptr)
  // Per-(output) volume demeaning-group label (length m'), as reported by
  //   Precondition::Preconditioner::output_volume_to_group(). Also stratifies the per-kernel volume partitioning
  //   so each group is balanced across partitions, so it may be populated whether or not this class
  //   is the one that demeans; demean_site, not this vector, decides that.
  std::vector<ssize_t> volume_group;
  ssize_t num_demean_groups; // max(volume_group)+1, or 0 when volume_group is empty
  // Where the group-mean demeaning is applied, as resolved for this iteration by
  //   Precondition::resolve_demean_site() and imposed identically on the preconditioner. This class performs
  //   the per-partition per-group mean subtraction (kept orthogonal to each partition's PCA), and
  //   accounts for the rank rp_p it regresses, if and only if this is ESTIMATOR; otherwise the
  //   preconditioner has already subtracted the means over the whole series, or there are none.
  //   ESTIMATOR requires the group labels it names, which the constructor asserts.
  demean_site_t demean_site;

  using RealVectorType = Eigen::Matrix<typename Eigen::NumTraits<F>::Real, Eigen::Dynamic, 1>;
  // Reusable per-partition decomposition storage (sized to P; filled by compute_partitions()).
  std::vector<MatrixType> Xsub_partition;    // demeaned sub-block (m_p x n) per partition
  std::vector<eigenvalues_type> s_partition; // ascending eigenvalues (length >= r_p) per partition
  // One Spectrum per partition of the current patch: the eigenvalues of s_partition[p] (truncated
  //   to that partition's r_p) bound to the dimensions (m_p, n, rp_p) of the decomposition that
  //   produced them, and to everything derived from those dimensions. Rebuilt by
  //   compute_partitions(), it is both what is handed to the estimator and what Recon and the
  //   export code read their per-partition dimensions from, so those consumers cannot fall out of
  //   correspondence with the spectra themselves. Note that its elements hold views into
  //   s_partition, which must therefore not be resized while they are live.
  std::vector<Spectrum> spectra;
  // Populated only when enable_recon (used by Recon to forward-project each partition):
  std::vector<MatrixType> U_partition, V_partition, evec_partition;
  std::vector<RealVectorType> sv_partition;
  std::vector<MatrixType> means_partition; // (num_demean_groups x n) per-column group means
  // Scratch for the forward projection of one partition (m_p x columns), reassembled into the
  //   full set of volumes by project_patch().
  MatrixType Xr_partition;

  // Forward-project the current patch's filtered decomposition into "Xr", handling the
  //   single-decomposition and partitioned cases identically, and report the spectral moments of
  //   the composite filter. Requires enable_recon; does not touch any output image.
  // - "centre_only" projects the patch's centre column alone (m x 1), as -aggregator exclusive
  //     requires; otherwise every column of the patch is projected (m x n).
  // - "Xr" and "w" are caller-owned reusable buffers, grown here as required. Only the leading
  //     columns of Xr are written (it may be wider, having been sized to an earlier, larger patch).
  // - Where the group means were subtracted here rather than by the preconditioner
  //     (demean_site_t::ESTIMATOR), they are re-added, so Xr is always returned on the same scale
  //     as the data that were loaded.
  // Returns false where the patch's threshold was unusable, in which case Xr holds the input data
  //   passed through unchanged (see SpectrumFilter::weights).
  bool
  project_patch(const SpectrumFilter &filter, const bool centre_only, MatrixType &Xr, vector_type &w, Moments &moments);

  // Whether partitioning is configured at all (known at construction; either mode).
  bool partitioning_enabled() const {
    return (level_partitioning && level_partitioning->num_partitions() > 1) || kernel_num_partitions > 1;
  }
  // The (maximum) number of partitions, for sizing the reusable per-partition storage.
  ssize_t configured_partitions() const {
    return level_partitioning ? level_partitioning->num_partitions() : kernel_num_partitions;
  }
  // Whether the current patch is being partitioned (active_part selected for it).
  bool partitioned() const { return active_part != nullptr; }
  const Partitioning &active_partitioning() const { return *active_part; }
  // Select the partitioning in force for the patch centred at "voxel": the shared per-level
  //   assignment, or a freshly drawn per-kernel one (seeded by the voxel), or none.
  void select_partitioning(const Kernel::Voxel::index_type &voxel);
  // Size the per-partition storage vectors to P (called from the constructors).
  void allocate_partition_storage();
  // Split X (already filled by load_data) into the partition sub-blocks, demean each per group,
  //   and decompose each; fills s_partition / spectra (and the recon outputs when enable_recon).
  //   Returns false if any partition's decomposition failed to converge.
  bool compute_partitions(const ssize_t n);

  // Bring the leading "count" entries of a freshly-computed eigenvalue block onto the per-channel
  //   scale, dividing by the number of real noise components each Casorati matrix entry carries
  //   (casorati_entry_channels<F>(): one for real input, two for complex).
  // This is the single point in the software at which the aggregate / per-channel distinction is
  //   resolved. Everything downstream of it -- the estimators, the eigenspectrum filter, the
  //   exported noise level and eigenspectra, the variance-stabilising transform it parameterises,
  //   and adaptive phase correction -- is per-channel by construction, so no consumer needs to know
  //   whether the data were complex. Both decomposition paths reach it, which is why it is called
  //   after the decomp_type switch rather than within either branch.
  static void to_per_channel(eigenvalues_type &s, const ssize_t count);

  // Export images
  // Note: One instance created per thread,
  //   so that when possible output image data can be written without mutex-locking
  Exports exports;

  // Some data can only be written in a thread-safe manner
  static std::mutex mutex;

  // Two distinct populations of patch yield no usable noise level, and they are counted
  //   separately because they are not the same fault. pca_failure_counter counts genuine
  //   decomposition failures (the eigensolver did not converge). no_threshold_counter counts
  //   patches whose decomposition SUCCEEDED but for which the estimator located no signal/noise
  //   boundary: the imposed rank equals the available rank, MRM2023's peel-off classified every
  //   component as signal, or the noise part of a valid spectrum is identically zero. Both
  //   populations become NaN in the noise level map and are imputed there, but conflating them in
  //   the reporting would attribute a property of the data to a numerical failure.
  // A third population, counted by no_data_counter, never reaches decomposition at all: patches
  //   with no members, every voxel within their reach having been excluded by the mask of valid
  //   data (see write_empty_patch_exports()).
  static std::atomic<ssize_t> no_data_counter;
  static std::atomic<ssize_t> pca_failure_counter;
  static std::atomic<ssize_t> no_threshold_counter;

  void load_data(Image<F> &image);

  // Optional exports that have no value at a given position are written as quiet NaN, which is
  //   also what -noise_out and -lamplus already receive where a decomposition fails or no
  //   threshold can be found. Exports of integer type cannot hold NaN; they receive 0, which for
  //   each of them (a rank or a voxel count) is the truthful value where no patch was decomposed.
  //   Such values arise in the following circumstances, which are NOT limited to exclusive
  //   aggregation with a centre voxel absent from the mask of valid data:
  //   - A patch with no members (every voxel within its reach excluded by the mask), under any
  //       aggregator: nothing was decomposed, so every per-patch export is without value.
  //       This occurs wherever a patch is centred within an excluded region larger than the
  //       kernel, eg. zero-filled background, and under spatial sub-sampling a patch need not be
  //       centred on any voxel at all. See write_empty_patch_exports().
  //   - Under exclusive aggregation, a voxel excluded by the mask, whether or not its patch has
  //       other members: the patch may still be decomposed, and the exports of that estimation
  //       (noise level etc.) remain valid, but no reconstruction takes place, so the per-patch
  //       exports of reconstruction (-trace_patch, -variance_removed) and the per-voxel filter
  //       moments (-trace_output, -dof_output) are without value.
  //       See Recon<F>::write_unreconstructed_exports().
  //   - Under any other aggregator, a voxel to which no patch contributed (zero accumulated
  //       aggregation weight), which includes every voxel excluded by the mask: its filter moments
  //       are without value. See MomentAggregationFunctor and DofOutputFunctor in dwidenoise2.
  //   -sum_aggregation is the one per-voxel export that is not written as NaN for these voxels:
  //   it is a sum of aggregation weights, and where no patch contributed that sum is 0.
  //   The output image itself, at every voxel excluded by the mask, receives the input data
  //   unmodified (see inject_excluded()).
  void write_empty_patch_exports(const Kernel::Voxel::index_type &voxel);
};

template <typename F> std::mutex Estimate<F>::mutex;
template <typename F> std::atomic<ssize_t> Estimate<F>::no_data_counter;
template <typename F> std::atomic<ssize_t> Estimate<F>::pca_failure_counter;
template <typename F> std::atomic<ssize_t> Estimate<F>::no_threshold_counter;

} // namespace MR::Denoise
