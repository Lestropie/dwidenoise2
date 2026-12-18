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

// Geometry of the patches returned by the sliding-window kernels: the physical distances recorded
//   for each member voxel, and the index of the patch's centre voxel in the presence of a mask.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>

#include "algo/loop.h"
#include "datatype.h"
#include "denoise/kernel/cuboid.h"
#include "denoise/kernel/data.h"
#include "denoise/kernel/sphere_radius.h"
#include "denoise/kernel/voxel.h"
#include "header.h"
#include "image.h"
#include "math/math.h"
#include "mrtrix.h"
#include "types.h"

using MR::default_type;
using MR::Denoise::Kernel::Cuboid;
using MR::Denoise::Kernel::Data;
using MR::Denoise::Kernel::SphereFixedRadius;
using MR::Denoise::Kernel::Voxel;

namespace {

int failures = 0;

void check(const bool condition, const std::string &message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    ++failures;
  }
}

void check_close(const double value, const double target, const double tol, const std::string &message) {
  if (!(std::fabs(value - target) <= tol)) {
    std::fprintf(stderr, "FAIL: %s (got %.10g, expected %.10g)\n", message.c_str(), value, target);
    ++failures;
  }
}

const std::array<ssize_t, 3> no_subsampling{1, 1, 1};

// A 7x7x7 grid with a different voxel spacing along each axis, identity orientation.
MR::Header make_header() {
  MR::Header H;
  H.ndim() = 3;
  const std::array<default_type, 3> spacing{1.5, 2.0, 3.0};
  for (size_t axis = 0; axis != 3; ++axis) {
    H.size(axis) = 7;
    H.spacing(axis) = spacing[axis];
    H.stride(axis) = ssize_t(axis) + 1;
  }
  H.transform().setIdentity();
  H.datatype() = MR::DataType::Bit;
  return H;
}

MR::Image<bool> make_mask(const MR::Header &H) {
  MR::Image<bool> mask = MR::Image<bool>::scratch(H, "kernel geometry test mask");
  for (auto l = MR::Loop(mask)(mask); l; ++l)
    mask.value() = true;
  return mask;
}

void exclude(MR::Image<bool> &mask, const Voxel::index_type &voxel) {
  MR::assign_pos_of(voxel).to(mask);
  mask.value() = false;
}

// Whether the patch reports as its centre the member voxel located at "pos"
bool centre_is(const Data &patch, const Voxel::index_type &pos) {
  return patch.centre_index >= 0                              //
         && patch.centre_index < ssize_t(patch.voxels.size()) //
         && (patch.voxels[patch.centre_index].index == pos).all();
}

const Voxel::index_type centre_pos(3, 3, 3);

// Every member of a cuboid patch records its squared distance from the patch centre in mm^2, on a
//   grid whose spacing differs per axis; the patch radius is the distance to its corner.
void test_cuboid_distances() {
  const MR::Header H = make_header();
  MR::Image<bool> mask = make_mask(H);
  Cuboid kernel(H, no_subsampling, {3, 3, 3});
  kernel.set_mask(mask);
  const Data patch = kernel(centre_pos);
  check(patch.voxels.size() == 27, "a 3x3x3 cuboid with nothing masked holds 27 voxels");
  default_type worst = 0.0;
  for (const auto &v : patch.voxels) {
    default_type expected = 0.0;
    for (size_t axis = 0; axis != 3; ++axis)
      expected += MR::Math::pow2(default_type(v.index[axis] - centre_pos[axis]) * H.spacing(axis));
    worst = std::max(worst, std::fabs(v.sq_distance - expected));
  }
  check_close(worst, 0.0, 1e-9, "each cuboid member records its squared distance in mm^2");
  check_close(patch.max_distance,
              std::sqrt(MR::Math::pow2(1.5) + MR::Math::pow2(2.0) + MR::Math::pow2(3.0)),
              1e-9,
              "the cuboid patch radius is the distance to its corner in mm");
}

// A cuboid patch is traversed with the offset along axis 0 varying fastest, so for a 3x3x3 patch
//   with nothing excluded the centre voxel is member 13 of 27. Voxels excluded by the mask are
//   omitted from the patch, so wherever any voxel preceding the centre in that traversal is excluded
//   the centre voxel is found at a lower index; and if the centre voxel is itself excluded it is
//   absent from the patch altogether.
void test_cuboid_centre_index() {
  const MR::Header H = make_header();
  {
    MR::Image<bool> mask = make_mask(H);
    Cuboid kernel(H, no_subsampling, {3, 3, 3});
    kernel.set_mask(mask);
    const Data patch = kernel(centre_pos);
    check(patch.centre_index == 13, "unmasked 3x3x3 cuboid: the centre voxel is member 13");
    check(centre_is(patch, centre_pos), "unmasked cuboid: centre index locates the centre voxel");
  }
  {
    // Offsets (-1,-1,-1) and (0,-1,0) both precede the centre in the traversal
    MR::Image<bool> mask = make_mask(H);
    exclude(mask, Voxel::index_type(2, 2, 2));
    exclude(mask, Voxel::index_type(3, 2, 3));
    Cuboid kernel(H, no_subsampling, {3, 3, 3});
    kernel.set_mask(mask);
    const Data patch = kernel(centre_pos);
    check(patch.voxels.size() == 25, "two excluded voxels are absent from the cuboid patch");
    check(centre_is(patch, centre_pos), "centre index locates the centre voxel when voxels preceding it are excluded");
    check(!(patch.voxels[13].index == centre_pos).all(),
          "with voxels preceding it excluded, the centre voxel is no longer member 13");
  }
  {
    // Exclude the 13 voxels that precede the centre, and one that follows it: the patch then holds
    //   13 members, so index 13 would lie beyond its end
    MR::Image<bool> mask = make_mask(H);
    for (ssize_t y = 2; y <= 4; ++y)
      for (ssize_t x = 2; x <= 4; ++x)
        exclude(mask, Voxel::index_type(x, y, 2));
    for (ssize_t x = 2; x <= 4; ++x)
      exclude(mask, Voxel::index_type(x, 2, 3));
    exclude(mask, Voxel::index_type(2, 3, 3));
    exclude(mask, Voxel::index_type(4, 3, 3));
    Cuboid kernel(H, no_subsampling, {3, 3, 3});
    kernel.set_mask(mask);
    const Data patch = kernel(centre_pos);
    check(patch.voxels.size() == 13, "fourteen excluded voxels are absent from the cuboid patch");
    check(centre_is(patch, centre_pos),
          "centre index locates the centre voxel when more than half of the cuboid is excluded");
    check(patch.centre_index == 0, "the centre voxel is the first member when every voxel preceding it is excluded");
  }
  {
    MR::Image<bool> mask = make_mask(H);
    exclude(mask, centre_pos);
    Cuboid kernel(H, no_subsampling, {3, 3, 3});
    kernel.set_mask(mask);
    const Data patch = kernel(centre_pos);
    check(patch.voxels.size() == 26, "an excluded centre voxel is absent from the cuboid patch");
    check(patch.centre_index == -1, "an excluded centre voxel is reported as absent from the cuboid patch");
  }
  {
    // At the image corner the cuboid is reflected inward rather than truncated: offset -1 along an
    //   axis is mapped to index 2 rather than -1. Such a reflected voxel nevertheless retains its
    //   position in the traversal, preceding the centre, so excluding it must still shift the centre
    //   index. Both (2,0,0) (offset (-1,0,0)) and (0,0,2) (offset (0,0,-1)) are reflected voxels
    //   preceding the centre.
    MR::Image<bool> mask = make_mask(H);
    exclude(mask, Voxel::index_type(2, 0, 0));
    exclude(mask, Voxel::index_type(0, 0, 2));
    Cuboid kernel(H, no_subsampling, {3, 3, 3});
    kernel.set_mask(mask);
    const Voxel::index_type corner(0, 0, 0);
    const Data patch = kernel(corner);
    check(patch.voxels.size() == 25,
          "two excluded reflected voxels are absent from the cuboid patch at the image corner");
    check(patch.centre_index == 11, "excluding reflected voxels that precede the centre shifts the centre index");
    check(centre_is(patch, corner), "centre index locates the centre voxel of a patch at the image corner");
  }
}

// The search table of a spherical kernel is sorted by distance, so the centre voxel is the first
//   member of the patch -- unless the mask excludes it, in which case it is absent from the patch
//   while its neighbours remain.
void test_sphere_centre_index() {
  const MR::Header H = make_header();
  {
    MR::Image<bool> mask = make_mask(H);
    SphereFixedRadius kernel(H, no_subsampling, 4.0);
    kernel.set_mask(mask);
    check(centre_is(kernel(centre_pos), centre_pos), "unmasked sphere: centre index locates the centre voxel");
  }
  {
    MR::Image<bool> mask = make_mask(H);
    exclude(mask, Voxel::index_type(3, 3, 2));
    exclude(mask, Voxel::index_type(2, 3, 3));
    SphereFixedRadius kernel(H, no_subsampling, 4.0);
    kernel.set_mask(mask);
    check(centre_is(kernel(centre_pos), centre_pos),
          "sphere with excluded neighbours: centre index locates the centre voxel");
  }
  {
    MR::Image<bool> mask = make_mask(H);
    exclude(mask, centre_pos);
    SphereFixedRadius kernel(H, no_subsampling, 4.0);
    kernel.set_mask(mask);
    const Data patch = kernel(centre_pos);
    check(!patch.voxels.empty(), "a sphere whose centre is excluded still holds its other voxels");
    check(patch.centre_index == -1, "an excluded centre voxel is reported as absent from the sphere patch");
  }
}

} // namespace

int main() {
  test_cuboid_distances();
  test_cuboid_centre_index();
  test_sphere_centre_index();

  if (failures == 0)
    std::fprintf(stderr, "\nkernel_geometry: all checks passed\n");
  else
    std::fprintf(stderr, "\nkernel_geometry: %d check(s) failed\n", failures);
  return failures == 0 ? 0 : 1;
}
