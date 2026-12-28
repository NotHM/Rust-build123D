#include "b123d_occt/gp.h"
#include "b123d-occt-sys/src/gp.rs.h"

#include <cmath>
#include <stdexcept>

#include <gp.hxx>
#include <gp_EulerSequence.hxx>

namespace b123d::occt {

namespace {

constexpr double kAffineRowTol = 1e-9;
constexpr double kRigidTol = 1e-6;

inline void ensure_finite3(const std::array<double, 3>& v, const char* label) {
  if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2])) {
    throw std::runtime_error(std::string(label) + " contains non-finite value");
  }
}

inline void ensure_finite3(double x, double y, double z, const char* label) {
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
    throw std::runtime_error(std::string(label) + " contains non-finite value");
  }
}

inline void validate_affine_matrix(const Trsf4x4& mat) {
  for (std::size_t i = 0; i < 16; ++i) {
    if (!std::isfinite(mat.m[i])) {
      throw std::runtime_error("Trsf4x4 contains non-finite value");
    }
  }
  if (std::abs(mat.m[12]) > kAffineRowTol ||
      std::abs(mat.m[13]) > kAffineRowTol ||
      std::abs(mat.m[14]) > kAffineRowTol ||
      std::abs(mat.m[15] - 1.0) > kAffineRowTol) {
    throw std::runtime_error(
        "Trsf4x4 bottom row must be [0, 0, 0, 1] for an affine transform");
  }
}

inline gp_Mat extract_mat3(const Trsf4x4& mat) noexcept {
  return gp_Mat(
      mat.m[0], mat.m[1], mat.m[2],
      mat.m[4], mat.m[5], mat.m[6],
      mat.m[8], mat.m[9], mat.m[10]);
}

}  // namespace

// ---------------------------------------------------------------------------
// Internal C++ conversion helpers
// ---------------------------------------------------------------------------

gp_Trsf make_gp_trsf(const Trsf4x4& mat) {
  validate_affine_matrix(mat);
  gp_Trsf trsf;
  trsf.SetValues(
      mat.m[0], mat.m[1], mat.m[2], mat.m[3],
      mat.m[4], mat.m[5], mat.m[6], mat.m[7],
      mat.m[8], mat.m[9], mat.m[10], mat.m[11]);
  return trsf;
}

Trsf4x4 gp_trsf_to_matrix(const gp_Trsf& trsf) {
  Trsf4x4 out{};
  out.m[0] = trsf.Value(1, 1);
  out.m[1] = trsf.Value(1, 2);
  out.m[2] = trsf.Value(1, 3);
  out.m[3] = trsf.Value(1, 4);
  out.m[4] = trsf.Value(2, 1);
  out.m[5] = trsf.Value(2, 2);
  out.m[6] = trsf.Value(2, 3);
  out.m[7] = trsf.Value(2, 4);
  out.m[8] = trsf.Value(3, 1);
  out.m[9] = trsf.Value(3, 2);
  out.m[10] = trsf.Value(3, 3);
  out.m[11] = trsf.Value(3, 4);
  out.m[12] = 0.0;
  out.m[13] = 0.0;
  out.m[14] = 0.0;
  out.m[15] = 1.0;
  return out;
}

gp_GTrsf make_gp_gtrsf(const Trsf4x4& mat) {
  validate_affine_matrix(mat);
  return gp_GTrsf(extract_mat3(mat), gp_XYZ(mat.m[3], mat.m[7], mat.m[11]));
}

Trsf4x4 gp_gtrsf_to_matrix(const gp_GTrsf& gtrsf) {
  Trsf4x4 out{};
  out.m[0] = gtrsf.Value(1, 1);
  out.m[1] = gtrsf.Value(1, 2);
  out.m[2] = gtrsf.Value(1, 3);
  out.m[3] = gtrsf.Value(1, 4);
  out.m[4] = gtrsf.Value(2, 1);
  out.m[5] = gtrsf.Value(2, 2);
  out.m[6] = gtrsf.Value(2, 3);
  out.m[7] = gtrsf.Value(2, 4);
  out.m[8] = gtrsf.Value(3, 1);
  out.m[9] = gtrsf.Value(3, 2);
  out.m[10] = gtrsf.Value(3, 3);
  out.m[11] = gtrsf.Value(3, 4);
  out.m[12] = 0.0;
  out.m[13] = 0.0;
  out.m[14] = 0.0;
  out.m[15] = 1.0;
  return out;
}

gp_Ax3 make_gp_ax3(const Ax3Data& data) {
  ensure_finite3(data.origin, "Ax3Data.origin");
  ensure_finite3(data.z_dir, "Ax3Data.z_dir");
  ensure_finite3(data.x_dir, "Ax3Data.x_dir");
  const gp_Pnt origin(data.origin[0], data.origin[1], data.origin[2]);
  const gp_Dir z_dir(data.z_dir[0], data.z_dir[1], data.z_dir[2]);
  const gp_Dir x_dir(data.x_dir[0], data.x_dir[1], data.x_dir[2]);
  return gp_Ax3(origin, z_dir, x_dir);
}

gp_Pln make_gp_pln(const Ax3Data& data) {
  return gp_Pln(make_gp_ax3(data));
}

// ---------------------------------------------------------------------------
// FFI entry points
// ---------------------------------------------------------------------------

Trsf4x4 gp_trsf_from_translation(double dx, double dy, double dz) {
  gp_Trsf trsf;
  trsf.SetTranslation(gp_Vec(dx, dy, dz));
  return gp_trsf_to_matrix(trsf);
}

Trsf4x4 gp_trsf_from_axis_angle(
    double ox,
    double oy,
    double oz,
    double dx,
    double dy,
    double dz,
    double angle_rad) {
  B123D_OCCT_TRY_BEGIN
  ensure_finite3(ox, oy, oz, "axis origin");
  ensure_finite3(dx, dy, dz, "axis direction");
  if (!std::isfinite(angle_rad)) {
    throw std::runtime_error("angle_rad contains non-finite value");
  }
  const gp_Ax1 axis(gp_Pnt(ox, oy, oz), gp_Dir(dx, dy, dz));
  gp_Trsf trsf;
  trsf.SetRotation(axis, angle_rad);
  return gp_trsf_to_matrix(trsf);
  B123D_OCCT_TRY_END
}

Trsf4x4 gp_trsf_from_euler_xyz(double rx, double ry, double rz) {
  B123D_OCCT_TRY_BEGIN
  ensure_finite3(rx, ry, rz, "euler angles");
  gp_Quaternion quat;
  quat.SetEulerAngles(gp_Intrinsic_XYZ, rx, ry, rz);
  gp_Trsf trsf;
  trsf.SetRotation(quat);
  return gp_trsf_to_matrix(trsf);
  B123D_OCCT_TRY_END
}

Trsf4x4 gp_trsf_from_ax3_to_ax3(const Ax3Data& from, const Ax3Data& to) {
  B123D_OCCT_TRY_BEGIN
  const gp_Ax3 ax_from = make_gp_ax3(from);
  const gp_Ax3 ax_to = make_gp_ax3(to);
  gp_Trsf trsf;
  trsf.SetDisplacement(ax_from, ax_to);
  return gp_trsf_to_matrix(trsf);
  B123D_OCCT_TRY_END
}

Trsf4x4 gp_trsf_from_scale(double cx, double cy, double cz, double factor) {
  B123D_OCCT_TRY_BEGIN
  ensure_finite3(cx, cy, cz, "scale center");
  if (!std::isfinite(factor)) {
    throw std::runtime_error("scale factor contains non-finite value");
  }
  gp_Trsf trsf;
  trsf.SetScale(gp_Pnt(cx, cy, cz), factor);
  return gp_trsf_to_matrix(trsf);
  B123D_OCCT_TRY_END
}

Trsf4x4 gp_trsf_from_mirror_plane(
    std::array<double, 3> origin,
    std::array<double, 3> normal) {
  B123D_OCCT_TRY_BEGIN
  ensure_finite3(origin, "mirror plane origin");
  ensure_finite3(normal, "mirror plane normal");
  const gp_Ax2 plane(
      gp_Pnt(origin[0], origin[1], origin[2]),
      gp_Dir(normal[0], normal[1], normal[2]));
  gp_Trsf trsf;
  trsf.SetMirror(plane);
  return gp_trsf_to_matrix(trsf);
  B123D_OCCT_TRY_END
}

Trsf4x4 gp_trsf_from_mirror_axis(
    std::array<double, 3> origin,
    std::array<double, 3> dir) {
  B123D_OCCT_TRY_BEGIN
  ensure_finite3(origin, "mirror axis origin");
  ensure_finite3(dir, "mirror axis direction");
  const gp_Ax1 axis(
      gp_Pnt(origin[0], origin[1], origin[2]),
      gp_Dir(dir[0], dir[1], dir[2]));
  gp_Trsf trsf;
  trsf.SetMirror(axis);
  return gp_trsf_to_matrix(trsf);
  B123D_OCCT_TRY_END
}

Trsf4x4 gp_trsf_multiply(const Trsf4x4& a, const Trsf4x4& b) {
  B123D_OCCT_TRY_BEGIN
  gp_GTrsf ga = make_gp_gtrsf(a);
  const gp_GTrsf gb = make_gp_gtrsf(b);
  ga.Multiply(gb);
  return gp_gtrsf_to_matrix(ga);
  B123D_OCCT_TRY_END
}

Trsf4x4 gp_trsf_invert(const Trsf4x4& m) {
  B123D_OCCT_TRY_BEGIN
  gp_GTrsf g = make_gp_gtrsf(m);
  if (g.IsSingular()) {
    throw std::runtime_error("cannot invert singular transformation matrix");
  }
  g.Invert();
  return gp_gtrsf_to_matrix(g);
  B123D_OCCT_TRY_END
}

EulerAngles gp_trsf_to_euler_xyz(const Trsf4x4& m) {
  B123D_OCCT_TRY_BEGIN
  validate_affine_matrix(m);
  const double det = extract_mat3(m).Determinant();
  if (det <= gp::Resolution()) {
    throw std::runtime_error(
        "cannot extract Euler angles from a singular or reflecting transform");
  }
  const gp_Trsf trsf = make_gp_trsf(m);
  const gp_Quaternion quat = trsf.GetRotation();
  EulerAngles out{};
  quat.GetEulerAngles(gp_Intrinsic_XYZ, out.rx, out.ry, out.rz);
  return out;
  B123D_OCCT_TRY_END
}

std::array<double, 3> gp_trsf_transform_point(
    const Trsf4x4& m,
    std::array<double, 3> p) {
  B123D_OCCT_TRY_BEGIN
  ensure_finite3(p, "point");
  const gp_GTrsf g = make_gp_gtrsf(m);
  gp_XYZ xyz(p[0], p[1], p[2]);
  g.Transforms(xyz);
  return {xyz.X(), xyz.Y(), xyz.Z()};
  B123D_OCCT_TRY_END
}

std::array<double, 3> gp_trsf_transform_vector(
    const Trsf4x4& m,
    std::array<double, 3> v) {
  B123D_OCCT_TRY_BEGIN
  ensure_finite3(v, "vector");
  const gp_GTrsf g = make_gp_gtrsf(m);
  gp_XYZ xyz(v[0], v[1], v[2]);
  xyz.Multiply(g.VectorialPart());
  return {xyz.X(), xyz.Y(), xyz.Z()};
  B123D_OCCT_TRY_END
}

bool gp_trsf_is_rigid(const Trsf4x4& m) {
  for (std::size_t i = 0; i < 16; ++i) {
    if (!std::isfinite(m.m[i])) {
      return false;
    }
  }
  if (std::abs(m.m[12]) > kRigidTol ||
      std::abs(m.m[13]) > kRigidTol ||
      std::abs(m.m[14]) > kRigidTol ||
      std::abs(m.m[15] - 1.0) > kRigidTol) {
    return false;
  }
  const gp_Mat mat = extract_mat3(m);
  // Check R^T * R == I within kRigidTol.
  for (int i = 1; i <= 3; ++i) {
    for (int j = 1; j <= 3; ++j) {
      const double dot = mat.Value(1, i) * mat.Value(1, j) +
                         mat.Value(2, i) * mat.Value(2, j) +
                         mat.Value(3, i) * mat.Value(3, j);
      const double expected = (i == j) ? 1.0 : 0.0;
      if (std::abs(dot - expected) > kRigidTol) {
        return false;
      }
    }
  }
  return std::abs(mat.Determinant() - 1.0) <= kRigidTol;
}

double gp_trsf_determinant(const Trsf4x4& m) {
  return extract_mat3(m).Determinant();
}

double gp_pln_distance_to_point(const Ax3Data& pl, std::array<double, 3> p) {
  B123D_OCCT_TRY_BEGIN
  ensure_finite3(p, "point");
  const gp_Pln plane = make_gp_pln(pl);
  return plane.Distance(gp_Pnt(p[0], p[1], p[2]));
  B123D_OCCT_TRY_END
}

double gp_pln_signed_distance(const Ax3Data& pl, std::array<double, 3> p) {
  B123D_OCCT_TRY_BEGIN
  ensure_finite3(p, "point");
  const gp_Pln plane = make_gp_pln(pl);
  return plane.SignedDistance(gp_Pnt(p[0], p[1], p[2]));
  B123D_OCCT_TRY_END
}

}  // namespace b123d::occt
