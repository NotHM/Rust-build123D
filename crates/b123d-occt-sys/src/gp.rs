//! OCCT `gp` (geometric primitives) FFI bindings for transforms, coordinate frames, and planes.

#[cxx::bridge(namespace = "b123d::occt")]
pub mod ffi {
    /// Row-major 4x4 affine transformation matrix.
    ///
    /// Layout:
    /// ```text
    /// | m[0]  m[1]  m[2]  m[3]  |   | x |   | x' |
    /// | m[4]  m[5]  m[6]  m[7]  | * | y | = | y' |
    /// | m[8]  m[9]  m[10] m[11] |   | z |   | z' |
    /// | m[12] m[13] m[14] m[15] |   | 1 |   | 1  |
    /// ```
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct Trsf4x4 {
        pub m: [f64; 16],
    }

    /// Right-handed 3D coordinate system (`gp_Ax3`) specified by origin, main (Z) direction,
    /// and X direction.
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct Ax3Data {
        pub origin: [f64; 3],
        pub z_dir: [f64; 3],
        pub x_dir: [f64; 3],
    }

    /// Euler angles in radians using OCCT's `gp_EulerSequence::gp_Intrinsic_XYZ` convention
    /// (`R = Rx(rx) * Ry(ry) * Rz(rz)`).
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct EulerAngles {
        pub rx: f64,
        pub ry: f64,
        pub rz: f64,
    }

    unsafe extern "C++" {
        include!("b123d_occt/gp.h");

        /// Constructs a pure translation transform by `(dx, dy, dz)`.
        fn gp_trsf_from_translation(dx: f64, dy: f64, dz: f64) -> Trsf4x4;

        /// Constructs a rotation transform around the axis through `(ox, oy, oz)` with direction
        /// `(dx, dy, dz)` by `angle_rad` radians.
        fn gp_trsf_from_axis_angle(
            ox: f64,
            oy: f64,
            oz: f64,
            dx: f64,
            dy: f64,
            dz: f64,
            angle_rad: f64,
        ) -> Result<Trsf4x4>;

        /// Constructs a rotation transform from intrinsic XYZ Euler angles (radians).
        fn gp_trsf_from_euler_xyz(rx: f64, ry: f64, rz: f64) -> Result<Trsf4x4>;

        /// Constructs the displacement transform mapping coordinate system `from` onto `to`
        /// via `gp_Trsf::SetDisplacement`.
        fn gp_trsf_from_ax3_to_ax3(from: &Ax3Data, to: &Ax3Data) -> Result<Trsf4x4>;

        /// Constructs a uniform scaling transform centered at `(cx, cy, cz)` with scale `factor`.
        fn gp_trsf_from_scale(cx: f64, cy: f64, cz: f64, factor: f64) -> Result<Trsf4x4>;

        /// Constructs a planar mirror transform across the plane through `origin` with `normal`.
        fn gp_trsf_from_mirror_plane(origin: [f64; 3], normal: [f64; 3]) -> Result<Trsf4x4>;

        /// Constructs an axial mirror transform across the line through `origin` with direction `dir`.
        fn gp_trsf_from_mirror_axis(origin: [f64; 3], dir: [f64; 3]) -> Result<Trsf4x4>;

        /// Multiplies two affine transforms (`a * b`, applying `b` first and then `a`).
        fn gp_trsf_multiply(a: &Trsf4x4, b: &Trsf4x4) -> Result<Trsf4x4>;

        /// Inverts an invertible affine transform.
        fn gp_trsf_invert(m: &Trsf4x4) -> Result<Trsf4x4>;

        /// Extracts intrinsic XYZ Euler angles (radians) from a non-reflecting invertible transform.
        fn gp_trsf_to_euler_xyz(m: &Trsf4x4) -> Result<EulerAngles>;

        /// Transforms a 3D point by `m` (includes translation).
        fn gp_trsf_transform_point(m: &Trsf4x4, p: [f64; 3]) -> Result<[f64; 3]>;

        /// Transforms a 3D free vector by the linear 3x3 part of `m` (ignores translation).
        fn gp_trsf_transform_vector(m: &Trsf4x4, v: [f64; 3]) -> Result<[f64; 3]>;

        /// Returns `true` if `m` is a proper rigid (SE(3)) transform within tolerance (`1e-6`):
        /// finite entries, bottom row `[0, 0, 0, 1]`, orthonormal 3x3 block, and determinant `+1`.
        fn gp_trsf_is_rigid(m: &Trsf4x4) -> bool;

        /// Returns the determinant of the upper-left 3x3 linear part of `m`.
        fn gp_trsf_determinant(m: &Trsf4x4) -> f64;

        /// Returns the unsigned perpendicular distance from plane `pl` to point `p`.
        fn gp_pln_distance_to_point(pl: &Ax3Data, p: [f64; 3]) -> Result<f64>;

        /// Returns the signed distance from plane `pl` to point `p` along `pl.z_dir`.
        fn gp_pln_signed_distance(pl: &Ax3Data, p: [f64; 3]) -> Result<f64>;
    }
}

pub use ffi::{
    gp_pln_distance_to_point, gp_pln_signed_distance, gp_trsf_determinant, gp_trsf_from_ax3_to_ax3,
    gp_trsf_from_axis_angle, gp_trsf_from_euler_xyz, gp_trsf_from_mirror_axis,
    gp_trsf_from_mirror_plane, gp_trsf_from_scale, gp_trsf_from_translation, gp_trsf_invert,
    gp_trsf_is_rigid, gp_trsf_multiply, gp_trsf_to_euler_xyz, gp_trsf_transform_point,
    gp_trsf_transform_vector, Ax3Data, EulerAngles, Trsf4x4,
};

impl Trsf4x4 {
    /// The 4x4 identity matrix.
    pub const IDENTITY: Self = Self {
        m: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    };

    /// Returns the 4x4 identity transformation.
    pub const fn identity() -> Self {
        Self::IDENTITY
    }
}
