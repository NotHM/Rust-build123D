#pragma once

#include <array>

#include "b123d_occt/common.h"

#include <gp_Ax1.hxx>
#include <gp_Ax2.hxx>
#include <gp_Ax3.hxx>
#include <gp_Dir.hxx>
#include <gp_GTrsf.hxx>
#include <gp_Mat.hxx>
#include <gp_Pln.hxx>
#include <gp_Pnt.hxx>
#include <gp_Quaternion.hxx>
#include <gp_Trsf.hxx>
#include <gp_Vec.hxx>

namespace b123d::occt {

// Shared cxx bridge POD structs defined in b123d-occt-sys/src/gp.rs.h.
// Forward-declared here to avoid a circular include with gp.rs.h.
struct Trsf4x4;
struct Ax3Data;
struct EulerAngles;

// ---------------------------------------------------------------------------
// Internal C++ conversion helpers (defined in gp.cc after including gp.rs.h)
// ---------------------------------------------------------------------------

/// Converts a row-major affine 4x4 `Trsf4x4` into an OCCT `gp_Trsf`.
/// Throws `std::runtime_error` if any entry is non-finite or the bottom row is
/// not `[0, 0, 0, 1]`, or `Standard_ConstructionError` if the matrix is
/// singular.
gp_Trsf make_gp_trsf(const Trsf4x4& mat);

/// Converts an OCCT `gp_Trsf` into a row-major affine 4x4 `Trsf4x4`.
Trsf4x4 gp_trsf_to_matrix(const gp_Trsf& trsf);

/// Converts a row-major affine 4x4 `Trsf4x4` into an OCCT `gp_GTrsf`.
/// Throws `std::runtime_error` if any entry is non-finite or the bottom row is
/// not `[0, 0, 0, 1]`.
gp_GTrsf make_gp_gtrsf(const Trsf4x4& mat);

/// Converts an OCCT `gp_GTrsf` into a row-major affine 4x4 `Trsf4x4`.
Trsf4x4 gp_gtrsf_to_matrix(const gp_GTrsf& gtrsf);

/// Constructs a right-handed `gp_Ax3` from `Ax3Data`.
gp_Ax3 make_gp_ax3(const Ax3Data& data);

/// Constructs a `gp_Pln` from `Ax3Data`.
gp_Pln make_gp_pln(const Ax3Data& data);

// ---------------------------------------------------------------------------
// FFI functions exported via src/gp.rs
// ---------------------------------------------------------------------------

Trsf4x4 gp_trsf_from_translation(double dx, double dy, double dz);

Trsf4x4 gp_trsf_from_axis_angle(
    double ox,
    double oy,
    double oz,
    double dx,
    double dy,
    double dz,
    double angle_rad);

Trsf4x4 gp_trsf_from_euler_xyz(double rx, double ry, double rz);

Trsf4x4 gp_trsf_from_ax3_to_ax3(const Ax3Data& from, const Ax3Data& to);

Trsf4x4 gp_trsf_from_scale(double cx, double cy, double cz, double factor);

Trsf4x4 gp_trsf_from_mirror_plane(
    std::array<double, 3> origin,
    std::array<double, 3> normal);

Trsf4x4 gp_trsf_from_mirror_axis(
    std::array<double, 3> origin,
    std::array<double, 3> dir);

Trsf4x4 gp_trsf_multiply(const Trsf4x4& a, const Trsf4x4& b);

Trsf4x4 gp_trsf_invert(const Trsf4x4& m);

EulerAngles gp_trsf_to_euler_xyz(const Trsf4x4& m);

std::array<double, 3> gp_trsf_transform_point(
    const Trsf4x4& m,
    std::array<double, 3> p);

std::array<double, 3> gp_trsf_transform_vector(
    const Trsf4x4& m,
    std::array<double, 3> v);

bool gp_trsf_is_rigid(const Trsf4x4& m);

double gp_trsf_determinant(const Trsf4x4& m);

double gp_pln_distance_to_point(const Ax3Data& pl, std::array<double, 3> p);

double gp_pln_signed_distance(const Ax3Data& pl, std::array<double, 3> p);

}  // namespace b123d::occt
