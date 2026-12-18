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

#include "denoise/kernel/cuboid.h"

namespace MR::Denoise::Kernel {

Cuboid::Cuboid(const Header &header,
               const std::array<ssize_t, 3> &subsample_factors,
               const std::array<ssize_t, 3> &extent)
    : Base(header, subsample_factors),
      size(extent[0] * extent[1] * extent[2]),
      // Only sensible if no subsampling is performed,
      //   and every single DWI voxel is reconstructed from a patch centred at that voxel,
      //   with no overcomplete local PCA (aggregator == EXCLUSIVE)
      centred(subsample_factors == std::array<ssize_t, 3>({1, 1, 1})) {
  for (ssize_t axis = 0; axis != 3; ++axis) {
    // shape_description promises that the entire volume of a cuboid kernel resides within the
    //   image FoV; an extent larger than the image cannot satisfy that for any offset, and
    //   wrapindex() below would reflect out of the image and trip its own assertion. Validate
    //   here so that the invariant holds for every caller, not only the explicit-extent branch
    //   of the kernel factory.
    if (extent[axis] > header.size(axis))
      throw Exception("Cuboid kernel extent along axis " + str(axis) + " (" + str(extent[axis]) +
                      " voxels) exceeds the image dimension (" + str(header.size(axis)) +
                      " voxels); the entire kernel must reside within the image field of view");
    if (subsample_factors[axis] % 2) {
      if (!(extent[axis] % 2))
        throw Exception("For no subsampling / subsampling by an odd number, "
                        "size of cubic kernel must be an odd integer");
      bounding_box(axis, 0) = -extent[axis] / 2;
      bounding_box(axis, 1) = extent[axis] / 2;
    } else {
      if (extent[axis] % 2)
        throw Exception("For subsampling by an even number, "
                        "size of cubic kernel must be an even integer");
      bounding_box(axis, 0) = 1 - extent[axis] / 2;
      bounding_box(axis, 1) = extent[axis] / 2;
    }
  }
}

namespace {
// patch handling at image edges
inline ssize_t wrapindex(int p, int r, int bbminus, int bbplus, int max) {
  int rr = p + r;
  if (rr < 0)
    rr = bbplus - r;
  if (rr >= max)
    rr = (max - 1) + bbminus - r;
  return rr;
}
} // namespace

Data Cuboid::operator()(const Voxel::index_type &pos) const {
  assert(mask_image.valid());
  // For thread-safety
  Image<bool> mask(mask_image);
  // The centre index is determined during traversal rather than assumed to be size/2: voxels
  //   excluded by the mask are omitted from the patch, so the position of the centre voxel within
  //   the list depends on how many of the voxels preceding it were admitted; and if the centre
  //   voxel is itself excluded, it is absent from the patch altogether (centre_index remains -1).
  Data result(voxel2real(pos), -1);
  Voxel::index_type voxel;
  Offset::index_type offset;
  for (offset[2] = bounding_box(2, 0); offset[2] <= bounding_box(2, 1); ++offset[2]) {
    voxel[2] = wrapindex(pos[2], offset[2], bounding_box(2, 0), bounding_box(2, 1), H.size(2));
    for (offset[1] = bounding_box(1, 0); offset[1] <= bounding_box(1, 1); ++offset[1]) {
      voxel[1] = wrapindex(pos[1], offset[1], bounding_box(1, 0), bounding_box(1, 1), H.size(1));
      for (offset[0] = bounding_box(0, 0); offset[0] <= bounding_box(0, 1); ++offset[0]) {
        voxel[0] = wrapindex(pos[0], offset[0], bounding_box(0, 0), bounding_box(0, 1), H.size(0));
        assert(!is_out_of_bounds(H, voxel, 0, 3));
        assign_pos_of(voxel).to(mask);
        if (mask.value()) {
          if (centred && offset[0] == 0 && offset[1] == 0 && offset[2] == 0)
            result.centre_index = ssize_t(result.voxels.size());
          const default_type sq_distance = Math::pow2((pos[0] + halfvoxel_offsets[0] - voxel[0]) * H.spacing(0)) + //
                                           Math::pow2((pos[1] + halfvoxel_offsets[1] - voxel[1]) * H.spacing(1)) + //
                                           Math::pow2((pos[2] + halfvoxel_offsets[2] - voxel[2]) * H.spacing(2));  //
          result.voxels.push_back(Voxel(voxel, sq_distance));
          result.max_distance = std::max(result.max_distance, sq_distance);
        }
      }
    }
  }
  result.max_distance = std::sqrt(result.max_distance);
  return result;
}

} // namespace MR::Denoise::Kernel
