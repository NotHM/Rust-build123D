#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "rust/cxx.h"

#include "b123d_occt/common.h"

namespace b123d::occt {

// Shared cxx bridge POD structs defined in b123d-occt-sys/src/topo_ds.rs.h.
struct BBoxData;
struct MassPropsData;

// ---------------------------------------------------------------------------
// Shape identity, type, orientation, and hashing
// ---------------------------------------------------------------------------

/// Returns the `TopAbs_ShapeEnum` integer value for `s` (`TopAbs_SHAPE` = 8 if null).
std::int32_t shape_type(const OcctShape& s);

/// Returns the `TopAbs_Orientation` integer value for `s`.
std::int32_t shape_orientation(const OcctShape& s);

/// Returns a shallow copy of `s` with reversed orientation (null if `s` is null).
std::unique_ptr<OcctShape> shape_reversed(const OcctShape& s);

/// Returns `true` if `a` and `b` share the same TShape and Location (ignoring Orientation).
bool shape_is_same(const OcctShape& a, const OcctShape& b);

/// Returns `true` if `a` and `b` share the same TShape, Location, and Orientation.
bool shape_is_equal(const OcctShape& a, const OcctShape& b);

/// Returns `true` if `a` and `b` share the same TShape (ignoring Location and Orientation).
bool shape_is_partner(const OcctShape& a, const OcctShape& b);

/// Returns `std::hash<TopoDS_Shape>{}(s.shape)` (OCCT 8.0 replacement for `HashCode()`).
std::uint64_t shape_hash_code(const OcctShape& s);

// ---------------------------------------------------------------------------
// Topology exploration and compound container helpers
// ---------------------------------------------------------------------------

/// Explores sub-shapes of `s` matching `target_type` (excluding those inside
/// `avoid_type`), deduplicated by `IsSame` in discovery order, packed into a
/// `TopoDS_Compound`.
std::unique_ptr<OcctShape> shape_explore(
    const OcctShape& s,
    std::int32_t target_type,
    std::int32_t avoid_type);

/// Constructs an empty `TopoDS_Compound`.
std::unique_ptr<OcctShape> shape_make_compound();

/// Appends `child` to `compound` via `BRep_Builder::Add`.
void compound_add(OcctShape& compound, const OcctShape& child);

/// Returns the number of direct children of `c` (0 if null).
std::size_t compound_nb_children(const OcctShape& c);

/// Returns the direct child of `c` at 0-based `index`.
std::unique_ptr<OcctShape> compound_get_child(
    const OcctShape& c,
    std::size_t index);

// ---------------------------------------------------------------------------
// Vertex / Edge / Face point and tolerance queries
// ---------------------------------------------------------------------------

std::array<double, 3> vertex_point(const OcctShape& v);
double vertex_tolerance(const OcctShape& v);
double edge_tolerance(const OcctShape& e);
double face_tolerance(const OcctShape& f);

// ---------------------------------------------------------------------------
// Bounding box and global mass properties
// ---------------------------------------------------------------------------

BBoxData shape_bounding_box(
    const OcctShape& s,
    bool optimal,
    double tolerance);

MassPropsData shape_linear_props(const OcctShape& s);
MassPropsData shape_surface_props(const OcctShape& s);
MassPropsData shape_volume_props(const OcctShape& s);

// ---------------------------------------------------------------------------
// BRepTools_History queries
// ---------------------------------------------------------------------------

/// Returns unique shapes modified from `s` (deduplicated by `IsSame`), packed
/// into a `TopoDS_Compound`.
std::unique_ptr<OcctShape> history_modified(
    const OcctBRepHistory& h,
    const OcctShape& s);

/// Returns unique shapes generated from `s` (deduplicated by `IsSame`), packed
/// into a `TopoDS_Compound`.
std::unique_ptr<OcctShape> history_generated(
    const OcctBRepHistory& h,
    const OcctShape& s);

/// Returns `true` if `s` was removed according to `h` (`BRepTools_History::IsRemoved`).
bool history_is_deleted(const OcctBRepHistory& h, const OcctShape& s);

// ---------------------------------------------------------------------------
// Location (rigid 4x4 row-major transform)
// ---------------------------------------------------------------------------

/// Returns a shallow copy of `s` with its `TopLoc_Location` replaced by the
/// given row-major 4x4 rigid transformation matrix.
std::unique_ptr<OcctShape> shape_located(
    const OcctShape& s,
    const std::array<double, 16>& mat4x4);

/// Returns the `TopLoc_Location` of `s` as a row-major 4x4 matrix.
std::array<double, 16> shape_get_location(const OcctShape& s);

}  // namespace b123d::occt
