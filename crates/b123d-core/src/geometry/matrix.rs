//! General 3D 4×4 homogeneous affine transformation [`Matrix`].
//!
//! This module ports upstream `build123d.geometry.Matrix` (`gp_GTrsf` /
//! `gp_Trsf`), supporting rotations, translations, uniform and non-uniform
//! scaling, reflections, shears, projections, and proper-rotation singular
//! value decomposition ([`Matrix::svd`]).
//!
//! To keep Wave 1B submodules decoupled, this module relies strictly on raw
//! struct fields and `pub(crate)` helpers from [`super::types`].

use std::borrow::Borrow;
use std::fmt;
use std::ops::{Index, Mul};

use b123d_occt_sys::gp::Trsf4x4;
use nalgebra::{Matrix3, Matrix4, Unit, UnitQuaternion};

use crate::constants::TOLERANCE;
use crate::{B123dError, Result};

use super::types::{Axis, Location, Matrix, Vector};
use super::{LocationLike, VectorLike};

const AFFINE_ROW_TOL: f64 = 1e-9;
const SIMILARITY_ORTHO_TOL: f64 = 1e-9;
const SINGULAR_DET_TOL: f64 = 1e-15;

#[inline]
fn clean_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

#[inline]
fn validate_bottom_affine_row(row: [f64; 4]) -> Result<()> {
    if row[0].abs() > AFFINE_ROW_TOL
        || row[1].abs() > AFFINE_ROW_TOL
        || row[2].abs() > AFFINE_ROW_TOL
        || (row[3] - 1.0).abs() > AFFINE_ROW_TOL
    {
        return Err(B123dError::invalid_argument(format!(
            "expected the last row of affine Matrix to be [0.0, 0.0, 0.0, 1.0], got {row:?}"
        )));
    }
    Ok(())
}

impl Matrix {
    /// Return the 4×4 identity matrix.
    #[inline]
    pub fn identity() -> Self {
        Self::default()
    }

    /// Construct an affine [`Matrix`] from four row arrays `[[m_r0, m_r1, m_r2, m_r3]; 4]`.
    ///
    /// Validates that every entry is finite and that the 4th row is
    /// `[0.0, 0.0, 0.0, 1.0]` within `1e-9`, matching upstream `Matrix(rows4x4)`.
    pub fn from_rows(rows: [[f64; 4]; 4]) -> Result<Self> {
        for row in &rows {
            if row.iter().any(|v| !v.is_finite()) {
                return Err(B123dError::invalid_argument(
                    "Matrix entries must be finite floating-point numbers",
                ));
            }
        }
        validate_bottom_affine_row(rows[3])?;
        Ok(Self::from_rows_3x4([rows[0], rows[1], rows[2]]))
    }

    /// Construct an affine [`Matrix`] from the top three 4-element rows,
    /// implicitly setting the 4th row to `[0.0, 0.0, 0.0, 1.0]`.
    ///
    /// Mirrors upstream `Matrix(rows3x4)`.
    #[inline]
    pub fn from_rows_3x4(rows: [[f64; 4]; 3]) -> Self {
        Self::from_nalgebra_raw(Matrix4::new(
            rows[0][0], rows[0][1], rows[0][2], rows[0][3], rows[1][0], rows[1][1], rows[1][2],
            rows[1][3], rows[2][0], rows[2][1], rows[2][2], rows[2][3], 0.0, 0.0, 0.0, 1.0,
        ))
    }

    /// Construct an affine [`Matrix`] from a row-major [`Trsf4x4`], validating
    /// finiteness and the affine bottom row `[0.0, 0.0, 0.0, 1.0]`.
    pub fn from_trsf4x4(trsf: Trsf4x4) -> Result<Self> {
        if trsf.m.iter().any(|v| !v.is_finite()) {
            return Err(B123dError::invalid_argument(
                "Trsf4x4 contains non-finite entries",
            ));
        }
        validate_bottom_affine_row([trsf.m[12], trsf.m[13], trsf.m[14], trsf.m[15]])?;
        Ok(Self::from_rows_3x4([
            [trsf.m[0], trsf.m[1], trsf.m[2], trsf.m[3]],
            [trsf.m[4], trsf.m[5], trsf.m[6], trsf.m[7]],
            [trsf.m[8], trsf.m[9], trsf.m[10], trsf.m[11]],
        ]))
    }

    /// Convert `self` into a row-major [`Trsf4x4`].
    #[inline]
    pub fn to_trsf4x4(&self) -> Trsf4x4 {
        self.to_trsf4x4_raw()
    }

    /// Construct an affine [`Matrix`] from a rigid [`Location`] (or any
    /// [`LocationLike`] such as `Pos`, `Rotation`, or `Plane`).
    #[inline]
    pub fn from_location(loc: impl LocationLike) -> Self {
        Self::from_trsf4x4_raw(loc.to_location().to_trsf4x4_raw())
    }

    /// Return `true` if the 3×3 linear part of `self` is a proper rotation or
    /// reflection scaled by a non-zero uniform factor (`(M / s)ᵀ (M / s) = I`
    /// with `s = cbrt(det(M))` and `|det(M)| >= TOLERANCE³`), matching upstream
    /// `Matrix._is_similarity`.
    pub fn is_similarity(&self) -> bool {
        let m = &self.data;
        if m.iter().any(|v| !v.is_finite()) {
            return false;
        }
        if validate_bottom_affine_row([m[(3, 0)], m[(3, 1)], m[(3, 2)], m[(3, 3)]]).is_err() {
            return false;
        }

        let det = m[(0, 0)] * (m[(1, 1)] * m[(2, 2)] - m[(1, 2)] * m[(2, 1)])
            - m[(0, 1)] * (m[(1, 0)] * m[(2, 2)] - m[(1, 2)] * m[(2, 0)])
            + m[(0, 2)] * (m[(1, 0)] * m[(2, 1)] - m[(1, 1)] * m[(2, 0)]);

        let min_det = TOLERANCE * TOLERANCE * TOLERANCE;
        if det.abs() < min_det {
            return false;
        }

        let scale = det.abs().cbrt().copysign(det);
        let scale_sq = scale * scale;
        for i in 0..3 {
            for j in 0..3 {
                let dot = (m[(0, i)] * m[(0, j)] + m[(1, i)] * m[(1, j)] + m[(2, i)] * m[(2, j)])
                    / scale_sq;
                let expected = if i == j { 1.0 } else { 0.0 };
                let diff = (dot - expected).abs();
                if diff.is_nan() || diff > SIMILARITY_ORTHO_TOL {
                    return false;
                }
            }
        }
        true
    }

    /// Post-multiply `self` in place by a rotation around `axis` by `angle_deg`
    /// degrees (`self = self * R(axis, angle_deg)`).
    ///
    /// Mirrors upstream `Matrix.rotate(axis, angle)`.
    pub fn rotate(&mut self, axis: Axis, angle_deg: f64) {
        if angle_deg == 0.0 {
            return;
        }
        let Some(unit_dir) = Unit::try_new(axis.direction.to_na_vec3(), TOLERANCE) else {
            return;
        };
        let q = UnitQuaternion::from_axis_angle(&unit_dir, angle_deg.to_radians());
        let p0 = axis.position.to_na_vec3();
        let trans = p0 - q * p0;
        let rot_loc = Location::from_pos_quat(
            Vector {
                x: trans.x,
                y: trans.y,
                z: trans.z,
            },
            q,
        );
        let rot_mat = Self::from_trsf4x4_raw(rot_loc.to_trsf4x4_raw());
        *self = self.multiply(rot_mat);
    }

    /// Return the inverse affine [`Matrix`], or [`B123dError::InvalidGeometry`]
    /// if the 3×3 linear part is singular.
    ///
    /// Mirrors upstream `Matrix.inverse()`.
    pub fn inverse(&self) -> Result<Self> {
        let m = &self.data;
        let linear = Matrix3::new(
            m[(0, 0)],
            m[(0, 1)],
            m[(0, 2)],
            m[(1, 0)],
            m[(1, 1)],
            m[(1, 2)],
            m[(2, 0)],
            m[(2, 1)],
            m[(2, 2)],
        );
        let det = linear.determinant();
        if !det.is_finite() || det.abs() <= SINGULAR_DET_TOL {
            return Err(B123dError::invalid_geometry(
                "cannot invert singular transformation Matrix",
            ));
        }
        let inv_linear = linear.try_inverse().ok_or_else(|| {
            B123dError::invalid_geometry("cannot invert singular transformation Matrix")
        })?;
        let trans = nalgebra::Vector3::new(m[(0, 3)], m[(1, 3)], m[(2, 3)]);
        let inv_trans = -(inv_linear * trans);

        Ok(Self::from_rows_3x4([
            [
                inv_linear[(0, 0)],
                inv_linear[(0, 1)],
                inv_linear[(0, 2)],
                inv_trans.x,
            ],
            [
                inv_linear[(1, 0)],
                inv_linear[(1, 1)],
                inv_linear[(1, 2)],
                inv_trans.y,
            ],
            [
                inv_linear[(2, 0)],
                inv_linear[(2, 1)],
                inv_linear[(2, 2)],
                inv_trans.z,
            ],
        ]))
    }

    /// Multiply two affine matrices (`self * other`, applying `other` first and
    /// then `self`), preserving all uniform/non-uniform scales and reflections.
    ///
    /// Mirrors upstream `Matrix.multiply(other: Matrix)`.
    #[inline]
    pub fn multiply(&self, other: impl Borrow<Self>) -> Self {
        let a = &self.data;
        let b = &other.borrow().data;
        let mut rows = [[0.0_f64; 4]; 3];
        for (r, row_out) in rows.iter_mut().enumerate() {
            for (c, cell) in row_out.iter_mut().enumerate() {
                let mut sum = a[(r, 0)] * b[(0, c)] + a[(r, 1)] * b[(1, c)] + a[(r, 2)] * b[(2, c)];
                if c == 3 {
                    sum += a[(r, 3)];
                }
                *cell = sum;
            }
        }
        Self::from_rows_3x4(rows)
    }

    /// Transform a 3D point by `self` (applying both linear part and
    /// translation: `M₃ₓ₃ * p + t`).
    ///
    /// Mirrors upstream `Matrix.multiply(v)` / `Vector.transform(matrix, is_direction=False)`.
    #[inline]
    pub fn transform_point(&self, point: impl VectorLike) -> Vector {
        let p = point.to_vector();
        let m = &self.data;
        Vector {
            x: m[(0, 0)] * p.x + m[(0, 1)] * p.y + m[(0, 2)] * p.z + m[(0, 3)],
            y: m[(1, 0)] * p.x + m[(1, 1)] * p.y + m[(1, 2)] * p.z + m[(1, 3)],
            z: m[(2, 0)] * p.x + m[(2, 1)] * p.y + m[(2, 2)] * p.z + m[(2, 3)],
        }
    }

    /// Transform a 3D direction vector by the 3×3 linear part of `self`
    /// (ignoring translation) and normalize the result to unit length.
    ///
    /// Mirrors upstream `Vector.transform(matrix, is_direction=True)`. Returns
    /// [`B123dError::InvalidGeometry`] if the transformed vector has zero
    /// magnitude (e.g. a zero input or a direction annihilated by a projection).
    pub fn transform_direction(&self, direction: impl VectorLike) -> Result<Vector> {
        let d = direction.to_vector();
        let m = &self.data;
        let rx = m[(0, 0)] * d.x + m[(0, 1)] * d.y + m[(0, 2)] * d.z;
        let ry = m[(1, 0)] * d.x + m[(1, 1)] * d.y + m[(1, 2)] * d.z;
        let rz = m[(2, 0)] * d.x + m[(2, 1)] * d.y + m[(2, 2)] * d.z;
        let len = (rx * rx + ry * ry + rz * rz).sqrt();
        if !len.is_finite() || len <= TOLERANCE {
            return Err(B123dError::invalid_geometry(
                "transformed direction has zero or non-finite magnitude",
            ));
        }
        Ok(Vector {
            x: rx / len,
            y: ry / len,
            z: rz / len,
        })
    }

    /// Return the 16 entries of `self` flattened in column-major (transposed)
    /// order `[m00, m10, m20, 0.0, m01, m11, m21, 0.0, ..., m03, m13, m23, 1.0]`.
    ///
    /// Mirrors upstream `Matrix.transposed_list()` (used for glTF export).
    #[inline]
    pub fn transposed_list(&self) -> [f64; 16] {
        let m = &self.data;
        [
            m[(0, 0)],
            m[(1, 0)],
            m[(2, 0)],
            0.0,
            m[(0, 1)],
            m[(1, 1)],
            m[(2, 1)],
            0.0,
            m[(0, 2)],
            m[(1, 2)],
            m[(2, 2)],
            0.0,
            m[(0, 3)],
            m[(1, 3)],
            m[(2, 3)],
            1.0,
        ]
    }

    /// Singular value decomposition `(left, scales, right)` of the 3×3 linear
    /// part `M₃ₓ₃` such that `M₃ₓ₃ = left * diag(scales) * right`:
    ///
    /// - Both `left` and `right` are pure proper rotations (`det == +1`, zero
    ///   translation).
    /// - `scales` are sorted in descending order of magnitude
    ///   (`|scales.x| >= |scales.y| >= |scales.z|`).
    /// - When `self` includes a reflection (`det(M₃ₓ₃) < 0`), `scales.z`
    ///   carries the negative sign while `scales.x >= 0` and `scales.y >= 0`.
    ///
    /// Mirrors upstream `Matrix.svd()`.
    pub fn svd(&self) -> (Self, Vector, Self) {
        let m = &self.data;
        let linear = Matrix3::new(
            m[(0, 0)],
            m[(0, 1)],
            m[(0, 2)],
            m[(1, 0)],
            m[(1, 1)],
            m[(1, 2)],
            m[(2, 0)],
            m[(2, 1)],
            m[(2, 2)],
        );

        let svd = nalgebra::SVD::new(linear, true, true);
        let u_raw = svd.u.unwrap_or_else(Matrix3::identity);
        let vt_raw = svd.v_t.unwrap_or_else(Matrix3::identity);
        let s_raw = svd.singular_values;

        // Explicitly sort singular values in descending order of magnitude so
        // planar transforms place the zero singular value in the 3rd slot.
        let mut order = [0_usize, 1, 2];
        order.sort_by(|&a, &b| {
            s_raw[b]
                .abs()
                .partial_cmp(&s_raw[a].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut scales = [s_raw[order[0]], s_raw[order[1]], s_raw[order[2]]];
        let mut left = Matrix3::from_columns(&[
            u_raw.column(order[0]),
            u_raw.column(order[1]),
            u_raw.column(order[2]),
        ]);
        let mut right = Matrix3::from_rows(&[
            vt_raw.row(order[0]),
            vt_raw.row(order[1]),
            vt_raw.row(order[2]),
        ]);

        if left.determinant() < 0.0 {
            for r in 0..3 {
                left[(r, 2)] = -left[(r, 2)];
            }
            scales[2] = -scales[2];
        }
        if right.determinant() < 0.0 {
            for c in 0..3 {
                right[(2, c)] = -right[(2, c)];
            }
            scales[2] = -scales[2];
        }

        let mat_from_linear = |mat3: &Matrix3<f64>| -> Self {
            Self::from_rows_3x4([
                [
                    clean_zero(mat3[(0, 0)]),
                    clean_zero(mat3[(0, 1)]),
                    clean_zero(mat3[(0, 2)]),
                    0.0,
                ],
                [
                    clean_zero(mat3[(1, 0)]),
                    clean_zero(mat3[(1, 1)]),
                    clean_zero(mat3[(1, 2)]),
                    0.0,
                ],
                [
                    clean_zero(mat3[(2, 0)]),
                    clean_zero(mat3[(2, 1)]),
                    clean_zero(mat3[(2, 2)]),
                    0.0,
                ],
            ])
        };

        (
            mat_from_linear(&left),
            Vector {
                x: clean_zero(scales[0]),
                y: clean_zero(scales[1]),
                z: clean_zero(scales[2]),
            },
            mat_from_linear(&right),
        )
    }

    /// Element-wise tolerant comparison within `tol`.
    #[inline]
    pub fn approx_eq(&self, other: &Self, tol: f64) -> bool {
        for r in 0..4 {
            for c in 0..4 {
                let diff = (self.data[(r, c)] - other.data[(r, c)]).abs();
                if diff.is_nan() || diff > tol {
                    return false;
                }
            }
        }
        true
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;

    #[inline]
    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        assert!(
            row < 4 && col < 4,
            "out of bounds access into 4x4 Matrix: ({row}, {col})"
        );
        &self.data[(row, col)]
    }
}

impl Mul<Matrix> for Matrix {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Matrix) -> Self::Output {
        self.multiply(rhs)
    }
}

impl Mul<&Matrix> for Matrix {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: &Matrix) -> Self::Output {
        self.multiply(rhs)
    }
}

impl Mul<Matrix> for &Matrix {
    type Output = Matrix;

    #[inline]
    fn mul(self, rhs: Matrix) -> Self::Output {
        self.multiply(rhs)
    }
}

impl Mul<&Matrix> for &Matrix {
    type Output = Matrix;

    #[inline]
    fn mul(self, rhs: &Matrix) -> Self::Output {
        self.multiply(rhs)
    }
}

impl Mul<Vector> for Matrix {
    type Output = Vector;

    #[inline]
    fn mul(self, rhs: Vector) -> Self::Output {
        self.transform_point(rhs)
    }
}

impl Mul<&Vector> for Matrix {
    type Output = Vector;

    #[inline]
    fn mul(self, rhs: &Vector) -> Self::Output {
        self.transform_point(*rhs)
    }
}

impl Mul<Vector> for &Matrix {
    type Output = Vector;

    #[inline]
    fn mul(self, rhs: Vector) -> Self::Output {
        self.transform_point(rhs)
    }
}

impl Mul<&Vector> for &Matrix {
    type Output = Vector;

    #[inline]
    fn mul(self, rhs: &Vector) -> Self::Output {
        self.transform_point(*rhs)
    }
}

impl fmt::Display for Matrix {
    /// Format as `Matrix([[r00, r01, r02, r03],\n        ...])` matching
    /// upstream `Matrix.__repr__`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Matrix([")?;
        for r in 0..4 {
            if r > 0 {
                f.write_str(",\n        ")?;
            }
            write!(
                f,
                "[{:?}, {:?}, {:?}, {:?}]",
                clean_zero(self[(r, 0)]),
                clean_zero(self[(r, 1)]),
                clean_zero(self[(r, 2)]),
                clean_zero(self[(r, 3)]),
            )?;
        }
        f.write_str("])")
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::types::cross_raw;

    fn assert_vec_close(actual: Vector, expected: (f64, f64, f64), tol: f64) {
        assert!(
            (actual.x - expected.0).abs() <= tol
                && (actual.y - expected.1).abs() <= tol
                && (actual.z - expected.2).abs() <= tol,
            "expected {:?}, got {:?} (tol={tol})",
            expected,
            actual
        );
    }

    fn vec_dot(a: Vector, b: Vector) -> f64 {
        a.x * b.x + a.y * b.y + a.z * b.z
    }

    #[test]
    fn creation_indexing_validation_and_display() {
        let id = Matrix::identity();
        assert_eq!(id, Matrix::default());
        for r in 0..4 {
            for c in 0..4 {
                assert_eq!(id[(r, c)], if r == c { 1.0 } else { 0.0 });
            }
        }

        let rows4 = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 2.0],
            [0.0, 0.0, 1.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let m4 = Matrix::from_rows(rows4).unwrap();
        let m3 = Matrix::from_rows_3x4([rows4[0], rows4[1], rows4[2]]);
        assert_eq!(m4, m3);
        assert_eq!(m4[(1, 3)], 2.0);
        assert_eq!(m4[(3, 3)], 1.0);

        let expected_display = "Matrix([[1.0, 0.0, 0.0, 1.0],\n        [0.0, 1.0, 0.0, 2.0],\n        [0.0, 0.0, 1.0, 3.0],\n        [0.0, 0.0, 0.0, 1.0]])";
        assert_eq!(m4.to_string(), expected_display);

        // Transposed list is column-major
        assert_eq!(
            m4.transposed_list(),
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 1.0,]
        );

        // Reject invalid 4th row and non-finite entries
        let bad_row4 = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 2.0],
            [0.0, 0.0, 1.0, 3.0],
            [1.0, 2.0, 3.0, 4.0],
        ];
        assert!(Matrix::from_rows(bad_row4).is_err());

        let mut nan_rows = rows4;
        nan_rows[0][2] = f64::NAN;
        assert!(Matrix::from_rows(nan_rows).is_err());

        let trsf = m4.to_trsf4x4();
        assert_eq!(Matrix::from_trsf4x4(trsf).unwrap(), m4);
    }

    #[test]
    #[should_panic(expected = "out of bounds access into 4x4 Matrix")]
    fn out_of_bounds_index_panics() {
        let m = Matrix::identity();
        let _ = m[(0, 4)];
    }

    #[test]
    fn rotate_multiply_inverse_and_transform() {
        let root3_2 = 3.0_f64.sqrt() / 2.0;
        let ax_x = Axis::from_raw_unchecked(
            Vector::default(),
            Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
        );
        let ax_y = Axis::from_raw_unchecked(
            Vector::default(),
            Vector {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
        );
        let ax_z = Axis::from_raw_unchecked(
            Vector::default(),
            Vector {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
        );

        let mut mx = Matrix::identity();
        mx.rotate(ax_x, 30.0);
        assert!(mx.approx_eq(
            &Matrix::from_rows_3x4([
                [1.0, 0.0, 0.0, 0.0],
                [0.0, root3_2, -0.5, 0.0],
                [0.0, 0.5, root3_2, 0.0],
            ]),
            1e-12
        ));

        let mut my = Matrix::identity();
        my.rotate(ax_y, 30.0);
        assert!(my.approx_eq(
            &Matrix::from_rows_3x4([
                [root3_2, 0.0, 0.5, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-0.5, 0.0, root3_2, 0.0],
            ]),
            1e-12
        ));

        let mut mz = Matrix::identity();
        mz.rotate(ax_z, 30.0);
        assert_vec_close(
            mz * Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            (root3_2, 0.5, 0.0),
            1e-12,
        );

        let mxy = mx * my;
        let expected_xy = Matrix::from_rows_3x4([
            [root3_2, 0.0, 0.5, 0.0],
            [0.25, root3_2, -root3_2 / 2.0, 0.0],
            [-root3_2 / 2.0, 0.5, 0.75, 0.0],
        ]);
        assert!(mxy.approx_eq(&expected_xy, 1e-12));

        // Exact inverse test from upstream test_matrix.py
        let vals = Matrix::from_rows([
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 1.0, 6.0, 7.0],
            [8.0, 9.0, 1.0, 10.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        .unwrap();
        let expected_inv = Matrix::from_rows_3x4([
            [-53.0 / 144.0, 25.0 / 144.0, 1.0 / 16.0, -53.0 / 144.0],
            [43.0 / 144.0, -23.0 / 144.0, 1.0 / 16.0, -101.0 / 144.0],
            [37.0 / 144.0, 7.0 / 144.0, -1.0 / 16.0, -107.0 / 144.0],
        ]);
        let inv = vals.inverse().unwrap();
        assert!(inv.approx_eq(&expected_inv, 1e-12));
        assert!((vals * inv).approx_eq(&Matrix::identity(), 1e-12));

        // Singular projection cannot be inverted
        let proj = Matrix::from_rows_3x4([
            [1.0, 0.0, 0.0, 5.0],
            [0.0, 1.0, 0.0, 6.0],
            [0.0, 0.0, 0.0, 7.0],
        ]);
        assert!(proj.inverse().is_err());

        // transform_point vs transform_direction
        let stretch_translate = Matrix::from_rows_3x4([
            [3.0, 0.0, 0.0, 10.0],
            [0.0, 4.0, 0.0, 20.0],
            [0.0, 0.0, 1.0, 30.0],
        ]);
        assert_vec_close(
            stretch_translate.transform_point((1.0, 1.0, 0.0)),
            (13.0, 24.0, 30.0),
            1e-12,
        );
        // Direction ignores translation (10, 20, 30) and normalizes (3, 4, 0) -> (0.6, 0.8, 0.0)
        assert_vec_close(
            stretch_translate
                .transform_direction((1.0, 1.0, 0.0))
                .unwrap(),
            (0.6, 0.8, 0.0),
            1e-12,
        );
        // Direction annihilated by projection fails cleanly
        assert!(proj.transform_direction((0.0, 0.0, 1.0)).is_err());
    }

    #[test]
    fn similarity_detection_and_mixed_products() {
        let c = 30.0_f64.to_radians().cos();
        let s = 30.0_f64.to_radians().sin();
        let rot_scale_mirror = Matrix::from_rows_3x4([
            [-2.0 * c, 2.0 * s, 0.0, 5.0],
            [2.0 * s, 2.0 * c, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
        ]);
        assert!(rot_scale_mirror.is_similarity());

        let non_uniform = Matrix::from_rows_3x4([
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]);
        assert!(!non_uniform.is_similarity());

        let shear = Matrix::from_rows_3x4([
            [1.0, 0.5, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]);
        assert!(!shear.is_similarity());

        let projection = Matrix::from_rows_3x4([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]);
        assert!(!projection.is_similarity());

        // Similarity * general affine preserves scale and mirror factors
        let mirror = Matrix::from_rows_3x4([
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]);
        let uniform_scale = Matrix::from_rows_3x4([
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
        ]);
        let general = Matrix::from_rows_3x4([
            [2.0, 0.0, 0.0, 1.0],
            [0.0, 3.0, 0.0, 2.0],
            [0.0, 0.0, 0.0, 3.0],
        ]);
        let pt = Vector {
            x: 1.0,
            y: 2.0,
            z: 3.0,
        };
        for (left, right) in [
            (mirror, general),
            (general, mirror),
            (uniform_scale, general),
            (rot_scale_mirror, shear),
        ] {
            let prod = left.multiply(right);
            let via_chain = left * (right * pt);
            let via_prod = prod * pt;
            assert_vec_close(via_prod, (via_chain.x, via_chain.y, via_chain.z), 1e-12);
        }

        // from_location parity
        let loc = Location::from_pos_quat(
            Vector {
                x: 3.0,
                y: -4.0,
                z: 5.0,
            },
            super::super::types::quat_from_intrinsic_xyz_deg(20.0, 35.0, -50.0),
        );
        let m_loc = Matrix::from_location(loc);
        assert!(m_loc.is_similarity());
        assert_eq!(m_loc.to_trsf4x4(), loc.to_trsf4x4_raw());
    }

    #[test]
    fn svd_proper_rotations_reflection_sign_and_planar_sorting() {
        let c = 30.0_f64.to_radians().cos();
        let s = 30.0_f64.to_radians().sin();

        let verify_svd = |matrix: Matrix| -> Vector {
            let (left, scales, right) = matrix.svd();
            let diag = Matrix::from_rows_3x4([
                [scales.x, 0.0, 0.0, 0.0],
                [0.0, scales.y, 0.0, 0.0],
                [0.0, 0.0, scales.z, 0.0],
            ]);
            let product = left * diag * right;
            for r in 0..3 {
                for col in 0..3 {
                    assert!(
                        (product[(r, col)] - matrix[(r, col)]).abs() < 1e-10,
                        "SVD reconstruction mismatch at ({r}, {col}): {} vs {}",
                        product[(r, col)],
                        matrix[(r, col)]
                    );
                }
            }
            // Both left and right must be proper rotations (det == +1, zero translation)
            for factor in [left, right] {
                let ex = factor
                    * Vector {
                        x: 1.0,
                        y: 0.0,
                        z: 0.0,
                    };
                let ey = factor
                    * Vector {
                        x: 0.0,
                        y: 1.0,
                        z: 0.0,
                    };
                let ez = factor
                    * Vector {
                        x: 0.0,
                        y: 0.0,
                        z: 1.0,
                    };
                let triple = vec_dot(cross_raw(ex, ey), ez);
                assert!(
                    (triple - 1.0).abs() < 1e-10,
                    "SVD factor is not a proper rotation: det={triple}"
                );
                assert_eq!(factor[(0, 3)], 0.0);
                assert_eq!(factor[(1, 3)], 0.0);
                assert_eq!(factor[(2, 3)], 0.0);
            }
            // Scales must be sorted in descending order of magnitude
            assert!(scales.x.abs() + 1e-12 >= scales.y.abs());
            assert!(scales.y.abs() + 1e-12 >= scales.z.abs());
            scales
        };

        let rotation =
            Matrix::from_rows_3x4([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]);
        assert_vec_close(verify_svd(rotation), (1.0, 1.0, 1.0), 1e-10);

        let uniform = Matrix::from_rows_3x4([
            [2.0, 0.0, 0.0, 5.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
        ]);
        assert_vec_close(verify_svd(uniform), (2.0, 2.0, 2.0), 1e-10);

        let stretch = Matrix::from_rows_3x4([
            [3.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
        ]);
        assert_vec_close(verify_svd(stretch), (3.0, 2.0, 1.0), 1e-10);

        let mirror = Matrix::from_rows_3x4([
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]);
        assert_vec_close(verify_svd(mirror), (1.0, 1.0, -1.0), 1e-10);

        let general_mirror_shear = Matrix::from_rows_3x4([
            [-2.5, 1.2, -0.4, 7.0],
            [0.3, 1.8, 0.9, -2.0],
            [0.7, -0.5, 3.1, 4.0],
        ]);
        let s_gen = verify_svd(general_mirror_shear);
        assert!(s_gen.x > 0.0 && s_gen.y > 0.0 && s_gen.z < 0.0);

        // Planar transform sorts zero singular value last
        let planar = Matrix::from_rows_3x4([
            [0.2, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]);
        let (left_p, scales_p, _) = planar.svd();
        assert_vec_close(scales_p, (1.0, 0.2, 0.0), 1e-10);
        assert_vec_close(verify_svd(planar), (1.0, 0.2, 0.0), 1e-10);
        assert!(left_p[(2, 0)].abs() < 1e-10);
        assert!(left_p[(2, 1)].abs() < 1e-10);
        assert!((left_p[(2, 2)].abs() - 1.0).abs() < 1e-10);
    }
}
