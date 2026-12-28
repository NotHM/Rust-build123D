#pragma once

// OCCT 8.0.2 bridge header: BRep primitives, topology builders, sweeps,
// transforms, sewing, validity checking, and BRepLib utilities.
//
// Notes:
//   - Include "b123d_occt/brep_builder.h" AND
//     "b123d-occt-sys/src/brep_builder.rs.h" in brep_builder.cc so cxx
//     type-checks every exported signature against src/brep_builder.rs.
//   - Wrap OCCT calls in B123D_OCCT_TRY_BEGIN / B123D_OCCT_TRY_END so
//     Standard_Failure translates cleanly to Result<T, cxx::Exception>.
//   - BRepPrimAPI_MakeBox(dx, dy, dz) creates a box spanning (0, 0, 0) to
//     (dx, dy, dz) (corner at origin, NOT centered).
//   - 4x4 transformation matrices (`mat4x4`) are row-major:
//     [m00, m01, m02, m03, m10, m11, m12, m13, m20, m21, m22, m23, m30..m33].

#include "b123d_occt/common.h"
#include "rust/cxx.h"

#include <array>
#include <memory>

namespace b123d::occt {

// ---------------------------------------------------------------------------
// Primitives (BRepPrimAPI_Make*)
// ---------------------------------------------------------------------------

// Box from (0, 0, 0) to (dx, dy, dz).
std::unique_ptr<OcctShape> make_box(double dx, double dy, double dz);

// Axis-aligned box spanned by two opposite corner points p1 and p2.
std::unique_ptr<OcctShape> make_box_two_pts(
    const std::array<double, 3>& p1,
    const std::array<double, 3>& p2);

// Cylinder centered on the Z axis from z = 0 to z = height.
// angle_rad must be > 0; values >= 2*pi - 1e-12 build the full cylinder.
std::unique_ptr<OcctShape> make_cylinder(
    double radius,
    double height,
    double angle_rad);

// Cone/frustum centered on the Z axis from z = 0 (r1) to z = height (r2).
// angle_rad must be > 0; values >= 2*pi - 1e-12 build the full cone.
std::unique_ptr<OcctShape> make_cone(
    double r1,
    double r2,
    double height,
    double angle_rad);

// Sphere centered at the origin.
// angle_rad must be > 0; values >= 2*pi - 1e-12 build the full sphere.
std::unique_ptr<OcctShape> make_sphere(double radius, double angle_rad);

// Torus centered at the origin in the XY plane around the Z axis.
// angle_rad must be > 0; values >= 2*pi - 1e-12 build the full torus.
std::unique_ptr<OcctShape> make_torus(
    double major_r,
    double minor_r,
    double angle_rad);

// Right angular wedge with base dx * dy * dz and top X length ltx.
std::unique_ptr<OcctShape> make_wedge(
    double dx,
    double dy,
    double dz,
    double ltx);

// ---------------------------------------------------------------------------
// Topology builders (BRepBuilderAPI_Make*)
// ---------------------------------------------------------------------------

std::unique_ptr<OcctShape> make_vertex(double x, double y, double z);

std::unique_ptr<OcctShape> make_edge_two_pts(
    const std::array<double, 3>& p1,
    const std::array<double, 3>& p2);

std::unique_ptr<OcctShape> make_edge_from_curve(
    const OcctGeomCurve& c,
    double u1,
    double u2);

std::unique_ptr<OcctShape> make_edge_circle(
    const std::array<double, 3>& origin,
    const std::array<double, 3>& z_dir,
    const std::array<double, 3>& x_dir,
    double radius,
    double angle1,
    double angle2);

// Builds a polygonal wire from flat XYZ coordinates [x0, y0, z0, x1, ...].
std::unique_ptr<OcctShape> make_polygon(
    rust::Slice<const double> pts_xyz,
    bool close);

// Builds a wire from an edge or compound containing edges (unordered allowed).
std::unique_ptr<OcctShape> make_wire_from_edges(
    const OcctShape& edges_compound);

std::unique_ptr<OcctShape> make_face_from_wire(
    const OcctShape& wire,
    bool only_plane);

std::unique_ptr<OcctShape> make_face_from_surface(
    const OcctGeomSurface& surf,
    double umin,
    double umax,
    double vmin,
    double vmax,
    double tol);

// Builds a face from outer_wire and subtracts inner hole wires contained in
// holes_compound (a single wire, a compound of wires, or a null shape).
std::unique_ptr<OcctShape> make_face_with_holes(
    const OcctShape& outer_wire,
    const OcctShape& holes_compound);

std::unique_ptr<OcctShape> make_shell_from_surface(const OcctGeomSurface& surf);

std::unique_ptr<OcctShape> make_solid_from_shell(const OcctShape& shell);

// Builds a solid from a shell or compound containing one or more shells.
std::unique_ptr<OcctShape> make_solid_from_shells(
    const OcctShape& shells_compound);

// ---------------------------------------------------------------------------
// Sweeps, transforms, sewing, validity check & BRepLib utilities
// ---------------------------------------------------------------------------

std::unique_ptr<OcctShape> make_prism(
    const OcctShape& shape,
    const std::array<double, 3>& vec,
    bool copy);

std::unique_ptr<OcctShape> make_revol(
    const OcctShape& shape,
    const std::array<double, 3>& origin,
    const std::array<double, 3>& dir,
    double angle_rad,
    bool copy);

// Applies an isometric/rigid/uniform-scale 4x4 row-major transform via
// BRepBuilderAPI_Transform.
std::unique_ptr<OcctShape> transform_shape(
    const OcctShape& shape,
    const std::array<double, 16>& mat4x4,
    bool copy);

// Applies a general affine (non-uniform scale / shear) 4x4 row-major transform
// via BRepBuilderAPI_GTransform.
std::unique_ptr<OcctShape> gtransform_shape(
    const OcctShape& shape,
    const std::array<double, 16>& mat4x4,
    bool copy);

// Sews contiguous faces/shells inside compound (or a single shape) with tol.
std::unique_ptr<OcctShape> sew_shapes(const OcctShape& compound, double tol);

// Returns true if BRepCheck_Analyzer reports the shape valid (false if null
// or if an OCCT exception occurs).
bool shape_is_valid(const OcctShape& shape);

// Returns a copy of solid oriented so matter lies inside (fails if open or
// incoherent).
std::unique_ptr<OcctShape> orient_closed_solid(const OcctShape& solid);

// Ensures 3D curves exist on all edges of shape via BRepLib::BuildCurves3d.
bool brep_lib_build_curves_3d(const OcctShape& shape);

// Encodes edge continuity regularity via BRepLib::EncodeRegularity.
// Pass tol_angle <= 0.0 to use OCCT's default (1.0e-10 rad).
void brep_lib_encode_regularity(const OcctShape& shape, double tol_angle);

}  // namespace b123d::occt
