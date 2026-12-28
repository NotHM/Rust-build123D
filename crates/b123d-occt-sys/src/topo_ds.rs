//! `cxx` FFI bridge for OCCT 8.0.2 `TopoDS` topology exploration, compound
//! containers, `BRep_Tool` queries, `BRepBndLib` bounding boxes, `BRepGProp`
//! mass properties, `BRepTools_History` lookups, and `TopLoc_Location` access.

#[cxx::bridge(namespace = "b123d::occt")]
pub mod ffi {
    /// Axis-aligned bounding box returned by [`shape_bounding_box`].
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct BBoxData {
        pub xmin: f64,
        pub ymin: f64,
        pub zmin: f64,
        pub xmax: f64,
        pub ymax: f64,
        pub zmax: f64,
        pub is_void: bool,
    }

    /// Global mass properties returned by `BRepGProp` queries.
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct MassPropsData {
        /// Length, area, or volume depending on the `BRepGProp` routine called.
        pub mass: f64,
        /// Center of mass `[x, y, z]` in global coordinates.
        pub center_of_mass: [f64; 3],
        /// Row-major 3x3 central inertia matrix
        /// `[Ixx, Ixy, Ixz, Ixy, Iyy, Iyz, Ixz, Iyz, Izz]`.
        pub inertia_matrix: [f64; 9],
    }

    unsafe extern "C++" {
        include!("b123d_occt/common.h");
        include!("b123d_occt/topo_ds.h");

        type OcctShape = crate::common::ffi::OcctShape;
        type OcctBRepHistory = crate::common::ffi::OcctBRepHistory;

        /// Returns the `TopAbs_ShapeEnum` integer value (`0 = COMPOUND` .. `8 = SHAPE`).
        /// Returns `8` (`TopAbs_SHAPE`) for a null shape.
        fn shape_type(s: &OcctShape) -> i32;

        /// Returns the `TopAbs_Orientation` integer value
        /// (`0 = FORWARD`, `1 = REVERSED`, `2 = INTERNAL`, `3 = EXTERNAL`).
        fn shape_orientation(s: &OcctShape) -> i32;

        /// Returns a shallow copy of `s` with reversed orientation.
        fn shape_reversed(s: &OcctShape) -> UniquePtr<OcctShape>;

        /// Returns `true` if `a` and `b` share the same TShape and Location
        /// (ignoring Orientation).
        fn shape_is_same(a: &OcctShape, b: &OcctShape) -> bool;

        /// Returns `true` if `a` and `b` share the same TShape, Location, and Orientation.
        fn shape_is_equal(a: &OcctShape, b: &OcctShape) -> bool;

        /// Returns `true` if `a` and `b` share the same TShape
        /// (ignoring Location and Orientation).
        fn shape_is_partner(a: &OcctShape, b: &OcctShape) -> bool;

        /// Returns `std::hash<TopoDS_Shape>{}(s)` (OCCT 8.0 replacement for `HashCode()`).
        fn shape_hash_code(s: &OcctShape) -> u64;

        /// Explores unique sub-shapes of `s` matching `target_type` (excluding those
        /// inside `avoid_type`; pass `8` / `TopAbs_SHAPE` to avoid nothing).
        /// Deduplicated by `IsSame` in discovery order and packed into a `TopoDS_Compound`.
        fn shape_explore(
            s: &OcctShape,
            target_type: i32,
            avoid_type: i32,
        ) -> Result<UniquePtr<OcctShape>>;

        /// Constructs an empty `TopoDS_Compound`.
        fn shape_make_compound() -> UniquePtr<OcctShape>;

        /// Appends `child` to `compound` via `BRep_Builder::Add`.
        fn compound_add(compound: Pin<&mut OcctShape>, child: &OcctShape) -> Result<()>;

        /// Returns the number of direct children in `c` (`0` if null).
        fn compound_nb_children(c: &OcctShape) -> usize;

        /// Returns the direct child of `c` at 0-based `index`.
        fn compound_get_child(c: &OcctShape, index: usize) -> Result<UniquePtr<OcctShape>>;

        /// Returns the 3D coordinates `[x, y, z]` of vertex `v`.
        fn vertex_point(v: &OcctShape) -> Result<[f64; 3]>;

        /// Returns the geometric tolerance of vertex `v`.
        fn vertex_tolerance(v: &OcctShape) -> Result<f64>;

        /// Returns the geometric tolerance of edge `e`.
        fn edge_tolerance(e: &OcctShape) -> Result<f64>;

        /// Returns the geometric tolerance of face `f`.
        fn face_tolerance(f: &OcctShape) -> Result<f64>;

        /// Computes the axis-aligned bounding box of `s`.
        /// When `optimal` is `true`, uses `BRepBndLib::AddOptimal`.
        /// When `tolerance > 0.0`, enlarges the box gap by at least `tolerance`.
        fn shape_bounding_box(s: &OcctShape, optimal: bool, tolerance: f64) -> Result<BBoxData>;

        /// Computes linear (edge length) mass properties via `BRepGProp::LinearProperties`.
        fn shape_linear_props(s: &OcctShape) -> Result<MassPropsData>;

        /// Computes surface (face area) mass properties via `BRepGProp::SurfaceProperties`.
        fn shape_surface_props(s: &OcctShape) -> Result<MassPropsData>;

        /// Computes volume (solid) mass properties via `BRepGProp::VolumeProperties`.
        fn shape_volume_props(s: &OcctShape) -> Result<MassPropsData>;

        /// Returns unique shapes modified from `s` (deduplicated by `IsSame`),
        /// packed into a `TopoDS_Compound`.
        fn history_modified(h: &OcctBRepHistory, s: &OcctShape) -> Result<UniquePtr<OcctShape>>;

        /// Returns unique shapes generated from `s` (deduplicated by `IsSame`),
        /// packed into a `TopoDS_Compound`.
        fn history_generated(h: &OcctBRepHistory, s: &OcctShape) -> Result<UniquePtr<OcctShape>>;

        /// Returns `true` if `s` was removed according to `h`
        /// (`BRepTools_History::IsRemoved`).
        fn history_is_deleted(h: &OcctBRepHistory, s: &OcctShape) -> Result<bool>;

        /// Returns a shallow copy of `s` with its `TopLoc_Location` set from the
        /// row-major 4x4 rigid transformation matrix `mat4x4`.
        fn shape_located(s: &OcctShape, mat4x4: &[f64; 16]) -> Result<UniquePtr<OcctShape>>;

        /// Returns the `TopLoc_Location` of `s` as a row-major 4x4 matrix.
        fn shape_get_location(s: &OcctShape) -> Result<[f64; 16]>;
    }
}

pub use ffi::{
    compound_add, compound_get_child, compound_nb_children, edge_tolerance, face_tolerance,
    history_generated, history_is_deleted, history_modified, shape_bounding_box, shape_explore,
    shape_get_location, shape_hash_code, shape_is_equal, shape_is_partner, shape_is_same,
    shape_linear_props, shape_located, shape_make_compound, shape_orientation, shape_reversed,
    shape_surface_props, shape_type, shape_volume_props, vertex_point, vertex_tolerance, BBoxData,
    MassPropsData,
};
