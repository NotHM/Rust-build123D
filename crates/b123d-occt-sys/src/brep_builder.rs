//! `cxx` FFI bridge for OCCT 8.0.2 BRep primitives, topology builders,
//! sweeps, transforms, sewing, validity checking, and `BRepLib` utilities.

#[cxx::bridge(namespace = "b123d::occt")]
pub mod ffi {
    unsafe extern "C++" {
        include!("b123d_occt/common.h");
        include!("b123d_occt/brep_builder.h");

        type OcctShape = crate::common::ffi::OcctShape;
        type OcctGeomCurve = crate::common::ffi::OcctGeomCurve;
        type OcctGeomSurface = crate::common::ffi::OcctGeomSurface;

        // -------------------------------------------------------------------
        // Primitives (BRepPrimAPI_Make*)
        // -------------------------------------------------------------------

        /// Creates a box spanning `(0, 0, 0)` to `(dx, dy, dz)` (not centered).
        fn make_box(dx: f64, dy: f64, dz: f64) -> Result<UniquePtr<OcctShape>>;

        /// Creates an axis-aligned box spanned by opposite corners `p1` and `p2`.
        fn make_box_two_pts(p1: &[f64; 3], p2: &[f64; 3]) -> Result<UniquePtr<OcctShape>>;

        /// Creates a cylinder centered on the Z axis from `z = 0` to `z = height`.
        ///
        /// `angle_rad` must be positive; values `>= 2π - 1e-12` create the full cylinder.
        fn make_cylinder(radius: f64, height: f64, angle_rad: f64) -> Result<UniquePtr<OcctShape>>;

        /// Creates a cone/frustum centered on the Z axis from `z = 0` (`r1`) to `z = height` (`r2`).
        ///
        /// `angle_rad` must be positive; values `>= 2π - 1e-12` create the full cone.
        fn make_cone(r1: f64, r2: f64, height: f64, angle_rad: f64)
            -> Result<UniquePtr<OcctShape>>;

        /// Creates a sphere centered at the origin.
        ///
        /// `angle_rad` must be positive; values `>= 2π - 1e-12` create the full sphere.
        fn make_sphere(radius: f64, angle_rad: f64) -> Result<UniquePtr<OcctShape>>;

        /// Creates a torus centered at the origin in the XY plane around the Z axis.
        ///
        /// `angle_rad` must be positive; values `>= 2π - 1e-12` create the full torus.
        fn make_torus(major_r: f64, minor_r: f64, angle_rad: f64) -> Result<UniquePtr<OcctShape>>;

        /// Creates a right angular wedge with base `dx * dy * dz` and top X length `ltx`.
        fn make_wedge(dx: f64, dy: f64, dz: f64, ltx: f64) -> Result<UniquePtr<OcctShape>>;

        // -------------------------------------------------------------------
        // Topology builders (BRepBuilderAPI_Make*)
        // -------------------------------------------------------------------

        /// Creates a vertex at `(x, y, z)`.
        fn make_vertex(x: f64, y: f64, z: f64) -> Result<UniquePtr<OcctShape>>;

        /// Creates a straight line-segment edge between `p1` and `p2`.
        fn make_edge_two_pts(p1: &[f64; 3], p2: &[f64; 3]) -> Result<UniquePtr<OcctShape>>;

        /// Creates an edge on `Geom_Curve` trimmed to parameter interval `[u1, u2]`.
        fn make_edge_from_curve(
            c: &OcctGeomCurve,
            u1: f64,
            u2: f64,
        ) -> Result<UniquePtr<OcctShape>>;

        /// Creates a circular arc or full circle edge in the local frame `(origin, z_dir, x_dir)`.
        fn make_edge_circle(
            origin: &[f64; 3],
            z_dir: &[f64; 3],
            x_dir: &[f64; 3],
            radius: f64,
            angle1: f64,
            angle2: f64,
        ) -> Result<UniquePtr<OcctShape>>;

        /// Creates a polygonal wire from flat XYZ coordinates `[x0, y0, z0, x1, ...]`.
        fn make_polygon(pts_xyz: &[f64], close: bool) -> Result<UniquePtr<OcctShape>>;

        /// Creates a wire from an edge or compound containing edges (unordered allowed).
        fn make_wire_from_edges(edges_compound: &OcctShape) -> Result<UniquePtr<OcctShape>>;

        /// Creates a face bounded by `wire` (`only_plane` restricts to planar solutions).
        fn make_face_from_wire(wire: &OcctShape, only_plane: bool) -> Result<UniquePtr<OcctShape>>;

        /// Creates a face on `Geom_Surface` trimmed to `[umin, umax] x [vmin, vmax]`.
        fn make_face_from_surface(
            surf: &OcctGeomSurface,
            umin: f64,
            umax: f64,
            vmin: f64,
            vmax: f64,
            tol: f64,
        ) -> Result<UniquePtr<OcctShape>>;

        /// Creates a face from `outer_wire` and subtracts inner hole wires from `holes_compound`.
        fn make_face_with_holes(
            outer_wire: &OcctShape,
            holes_compound: &OcctShape,
        ) -> Result<UniquePtr<OcctShape>>;

        /// Creates a shell covering a `Geom_Surface`.
        fn make_shell_from_surface(surf: &OcctGeomSurface) -> Result<UniquePtr<OcctShape>>;

        /// Creates a solid from a single `TopoDS_Shell`.
        fn make_solid_from_shell(shell: &OcctShape) -> Result<UniquePtr<OcctShape>>;

        /// Creates a solid from a shell or compound containing one or more shells.
        fn make_solid_from_shells(shells_compound: &OcctShape) -> Result<UniquePtr<OcctShape>>;

        // -------------------------------------------------------------------
        // Sweeps, transforms, sewing, validity check & BRepLib utilities
        // -------------------------------------------------------------------

        /// Extrudes `shape` linearly along `vec` via `BRepPrimAPI_MakePrism`.
        fn make_prism(
            shape: &OcctShape,
            vec: &[f64; 3],
            copy: bool,
        ) -> Result<UniquePtr<OcctShape>>;

        /// Revolves `shape` around `(origin, dir)` by `angle_rad` via `BRepPrimAPI_MakeRevol`.
        ///
        /// `angle_rad` must be positive; values `>= 2π - 1e-12` perform a full revolution.
        fn make_revol(
            shape: &OcctShape,
            origin: &[f64; 3],
            dir: &[f64; 3],
            angle_rad: f64,
            copy: bool,
        ) -> Result<UniquePtr<OcctShape>>;

        /// Applies a rigid/isometric/uniform-scale row-major 4x4 transform via
        /// `BRepBuilderAPI_Transform`.
        fn transform_shape(
            shape: &OcctShape,
            mat4x4: &[f64; 16],
            copy: bool,
        ) -> Result<UniquePtr<OcctShape>>;

        /// Applies a general affine (non-uniform scale / shear) row-major 4x4 transform via
        /// `BRepBuilderAPI_GTransform`.
        fn gtransform_shape(
            shape: &OcctShape,
            mat4x4: &[f64; 16],
            copy: bool,
        ) -> Result<UniquePtr<OcctShape>>;

        /// Sews contiguous faces/shells inside `compound` (or a single shape) within `tol`.
        fn sew_shapes(compound: &OcctShape, tol: f64) -> Result<UniquePtr<OcctShape>>;

        /// Returns `true` if `BRepCheck_Analyzer` reports `shape` valid (`false` if null).
        fn shape_is_valid(shape: &OcctShape) -> bool;

        /// Returns a topology-copied solid oriented so matter lies inside
        /// via `BRepLib::OrientClosedSolid`.
        fn orient_closed_solid(solid: &OcctShape) -> Result<UniquePtr<OcctShape>>;

        /// Builds missing 3D curves on edges of `shape` via `BRepLib::BuildCurves3d`.
        fn brep_lib_build_curves_3d(shape: &OcctShape) -> Result<bool>;

        /// Encodes edge continuity regularity via `BRepLib::EncodeRegularity`.
        ///
        /// Pass `tol_angle <= 0.0` to use OCCT's default (`1.0e-10` rad).
        fn brep_lib_encode_regularity(shape: &OcctShape, tol_angle: f64) -> Result<()>;
    }
}

pub use ffi::{
    brep_lib_build_curves_3d, brep_lib_encode_regularity, gtransform_shape, make_box,
    make_box_two_pts, make_cone, make_cylinder, make_edge_circle, make_edge_from_curve,
    make_edge_two_pts, make_face_from_surface, make_face_from_wire, make_face_with_holes,
    make_polygon, make_prism, make_revol, make_shell_from_surface, make_solid_from_shell,
    make_solid_from_shells, make_sphere, make_torus, make_vertex, make_wedge, make_wire_from_edges,
    orient_closed_solid, sew_shapes, shape_is_valid, transform_shape,
};
