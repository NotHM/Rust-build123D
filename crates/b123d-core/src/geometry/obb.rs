//! Oriented 3D bounding box ([`OrientedBoundBox`]) behavior and PCA fitting.
//!
//! Mirrors upstream `build123d.geometry.OrientedBoundBox` (`Bnd_OBB`).
//! The struct definition, `Default`, `PartialEq`, `Serialize`, and
//! `Deserialize` live in [`super::types`].

use std::fmt;

use nalgebra::{Matrix3, SymmetricEigen, Vector3};

use crate::constants::TOLERANCE;
use crate::{B123dError, Result};

use super::types::{
    cross_raw, default_x_dir_for_normal, BoundBox, Location, OrientedBoundBox, Plane, Vector,
};
use super::VectorLike;

impl OrientedBoundBox {
    /// Returns an empty (void) oriented bounding box centered at the origin
    /// with the global XY basis and zero extents.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            center: Vector {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            x_dir: Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            y_dir: Vector {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
            z_dir: Vector {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
            x_size: 0.0,
            y_size: 0.0,
            z_size: 0.0,
            is_void: true,
        }
    }

    /// Constructs a validated, non-void oriented bounding box from its center,
    /// right-handed orthonormal axes, and **full** (non-negative) extents.
    pub fn new(
        center: Vector,
        x_dir: Vector,
        y_dir: Vector,
        z_dir: Vector,
        x_size: f64,
        y_size: f64,
        z_size: f64,
    ) -> Result<Self> {
        for (name, v) in [("x_size", x_size), ("y_size", y_size), ("z_size", z_size)] {
            if !v.is_finite() || v < 0.0 {
                return Err(B123dError::invalid_argument(format!(
                    "{name} must be finite and non-negative, got {v}"
                )));
            }
        }
        if !center.x.is_finite() || !center.y.is_finite() || !center.z.is_finite() {
            return Err(B123dError::invalid_argument(
                "OBB center coordinates must be finite",
            ));
        }

        let x_u = normalize_checked(x_dir, "OBB x_dir")?;
        let y_u = normalize_checked(y_dir, "OBB y_dir")?;
        let z_u = normalize_checked(z_dir, "OBB z_dir")?;

        if dot_raw(x_u, y_u).abs() > 1e-3
            || dot_raw(y_u, z_u).abs() > 1e-3
            || dot_raw(z_u, x_u).abs() > 1e-3
        {
            return Err(B123dError::invalid_geometry(
                "OBB axes must be mutually orthogonal",
            ));
        }
        if dot_raw(cross_raw(x_u, y_u), z_u) <= 0.0 {
            return Err(B123dError::invalid_geometry(
                "OBB axes must form a right-handed basis",
            ));
        }

        // Re-orthonormalize precisely so minor input rounding does not drift.
        let y_ortho = normalize_checked(cross_raw(z_u, x_u), "OBB y_dir")?;
        let x_ortho = normalize_checked(cross_raw(y_ortho, z_u), "OBB x_dir")?;

        Ok(Self {
            center,
            x_dir: x_ortho,
            y_dir: y_ortho,
            z_dir: z_u,
            x_size,
            y_size,
            z_size,
            is_void: false,
        })
    }

    /// Constructs a non-void oriented bounding box centered at `plane.origin`
    /// with full extents `size` along `plane`'s local axes.
    pub fn from_plane_and_size(plane: Plane, size: Vector) -> Result<Self> {
        Self::new(
            plane.origin,
            plane.x_dir,
            plane.y_dir,
            plane.z_dir,
            size.x,
            size.y,
            size.z,
        )
    }

    /// Converts an axis-aligned [`BoundBox`] into an equivalent axis-aligned
    /// [`OrientedBoundBox`].
    #[inline]
    pub fn from_bound_box(bbox: &BoundBox) -> Self {
        if bbox.is_void {
            return Self::empty();
        }
        let s = bbox.size();
        Self {
            center: bbox.center(),
            x_dir: Vector {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            y_dir: Vector {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
            z_dir: Vector {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
            x_size: s.x,
            y_size: s.y,
            z_size: s.z,
            is_void: false,
        }
    }

    /// Computes a PCA-aligned oriented bounding box enclosing `points` using
    /// `nalgebra::SymmetricEigen`.
    ///
    /// Principal axes are sorted in descending order of variance (`x_dir` is
    /// the major axis, `y_dir` the middle, and `z_dir` the minor axis), with a
    /// guaranteed right-handed orthonormal frame. Returns [`Self::empty`] when
    /// `points` is empty.
    pub fn from_points<I, P>(points: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: VectorLike,
    {
        let pts: Vec<Vector3<f64>> = points
            .into_iter()
            .map(|p| p.to_vector().to_na_vec3())
            .collect();
        if pts.is_empty() {
            return Self::empty();
        }
        if pts.len() == 1 {
            return Self {
                center: Vector::from_na_vec3(pts[0]),
                x_dir: Vector {
                    x: 1.0,
                    y: 0.0,
                    z: 0.0,
                },
                y_dir: Vector {
                    x: 0.0,
                    y: 1.0,
                    z: 0.0,
                },
                z_dir: Vector {
                    x: 0.0,
                    y: 0.0,
                    z: 1.0,
                },
                x_size: 0.0,
                y_size: 0.0,
                z_size: 0.0,
                is_void: false,
            };
        }

        let inv_n = 1.0 / pts.len() as f64;
        let mean = pts.iter().fold(Vector3::zeros(), |acc, p| acc + p) * inv_n;

        let mut cov = Matrix3::zeros();
        for p in &pts {
            let d = p - mean;
            cov += d * d.transpose();
        }
        cov *= inv_n;

        let eig = SymmetricEigen::new(cov);
        let mut order = [0_usize, 1, 2];
        order.sort_by(|&a, &b| {
            eig.eigenvalues[b]
                .partial_cmp(&eig.eigenvalues[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let raw_x = Vector::from_na_vec3(eig.eigenvectors.column(order[0]).into_owned());
        let raw_y = Vector::from_na_vec3(eig.eigenvectors.column(order[1]).into_owned());
        let (x_dir, y_dir, z_dir) = orthonormal_basis_from_pair(raw_x, raw_y);

        let ax = x_dir.to_na_vec3();
        let ay = y_dir.to_na_vec3();
        let az = z_dir.to_na_vec3();

        let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_w, mut max_w) = (f64::INFINITY, f64::NEG_INFINITY);

        for p in &pts {
            let d = p - mean;
            let u = d.dot(&ax);
            let v = d.dot(&ay);
            let w = d.dot(&az);
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            min_w = min_w.min(w);
            max_w = max_w.max(w);
        }

        let center = mean
            + ax * ((min_u + max_u) * 0.5)
            + ay * ((min_v + max_v) * 0.5)
            + az * ((min_w + max_w) * 0.5);

        Self {
            center: Vector::from_na_vec3(center),
            x_dir,
            y_dir,
            z_dir,
            x_size: (max_u - min_u).max(0.0),
            y_size: (max_v - min_v).max(0.0),
            z_size: (max_w - min_w).max(0.0),
            is_void: false,
        }
    }

    /// Returns `true` if this oriented bounding box is empty (void).
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.is_void
    }

    /// Center point of the oriented bounding box in global coordinates.
    #[inline]
    pub const fn center(&self) -> Vector {
        self.center
    }

    /// Full extents `(x_size, y_size, z_size)` along the local axes (zero
    /// vector when empty).
    #[inline]
    pub const fn size(&self) -> Vector {
        if self.is_void {
            Vector {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }
        } else {
            Vector {
                x: self.x_size,
                y: self.y_size,
                z: self.z_size,
            }
        }
    }

    /// Primary (local X) unit direction vector.
    #[inline]
    pub const fn x_direction(&self) -> Vector {
        self.x_dir
    }

    /// Secondary (local Y) unit direction vector.
    #[inline]
    pub const fn y_direction(&self) -> Vector {
        self.y_dir
    }

    /// Tertiary (local Z) unit direction vector.
    #[inline]
    pub const fn z_direction(&self) -> Vector {
        self.z_dir
    }

    /// Coordinate frame defined by this OBB's center and principal axes
    /// (global `Plane::XY` when empty).
    #[inline]
    pub const fn plane(&self) -> Plane {
        if self.is_void {
            Plane::from_raw_unchecked(
                Vector {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                },
                Vector {
                    x: 1.0,
                    y: 0.0,
                    z: 0.0,
                },
                Vector {
                    x: 0.0,
                    y: 1.0,
                    z: 0.0,
                },
                Vector {
                    x: 0.0,
                    y: 0.0,
                    z: 1.0,
                },
            )
        } else {
            Plane::from_raw_unchecked(self.center, self.x_dir, self.y_dir, self.z_dir)
        }
    }

    /// Rigid [`Location`] corresponding to [`Self::plane`].
    #[inline]
    pub fn location(&self) -> Location {
        Location::from_plane_raw(self.plane())
    }

    /// Full body diagonal length of the oriented bounding box (`0.0` when empty).
    #[inline]
    pub fn diagonal(&self) -> f64 {
        if self.is_void {
            return 0.0;
        }
        (self.x_size * self.x_size + self.y_size * self.y_size + self.z_size * self.z_size).sqrt()
    }

    /// Returns the unique corner points in global coordinates, matching
    /// upstream `OrientedBoundBox.corners` ordering for 1D, 2D (polygon-ready
    /// perimeter order), and 3D boxes.
    ///
    /// Returns an empty `Vec` if `self` is empty, and a single-element `Vec`
    /// containing `center` for a degenerate point box.
    pub fn corners(&self) -> Vec<Vector> {
        if self.is_void {
            return Vec::new();
        }
        let hx = self.x_size * 0.5;
        let hy = self.y_size * 0.5;
        let hz = self.z_size * 0.5;

        let deg = (hx < TOLERANCE, hy < TOLERANCE, hz < TOLERANCE);
        let signs: &[(f64, f64, f64)] = match deg {
            // Degenerate point case
            (true, true, true) => return vec![self.center],
            // Straight line cases
            (true, true, false) => &[(1.0, 1.0, 1.0), (1.0, 1.0, -1.0)],
            (true, false, true) => &[(1.0, 1.0, 1.0), (1.0, -1.0, 1.0)],
            (false, true, true) => &[(1.0, 1.0, 1.0), (-1.0, 1.0, 1.0)],
            // Planar face cases (ordered for direct polygon construction)
            (true, false, false) => &[
                (1.0, 1.0, 1.0),
                (1.0, 1.0, -1.0),
                (1.0, -1.0, -1.0),
                (1.0, -1.0, 1.0),
            ],
            (false, true, false) => &[
                (1.0, 1.0, 1.0),
                (1.0, 1.0, -1.0),
                (-1.0, 1.0, -1.0),
                (-1.0, 1.0, 1.0),
            ],
            (false, false, true) => &[
                (1.0, 1.0, 1.0),
                (1.0, -1.0, 1.0),
                (-1.0, -1.0, 1.0),
                (-1.0, 1.0, 1.0),
            ],
            // 3D object case: itertools.product((-1, 1), (-1, 1), (-1, 1))
            (false, false, false) => &[
                (-1.0, -1.0, -1.0),
                (-1.0, -1.0, 1.0),
                (-1.0, 1.0, -1.0),
                (-1.0, 1.0, 1.0),
                (1.0, -1.0, -1.0),
                (1.0, -1.0, 1.0),
                (1.0, 1.0, -1.0),
                (1.0, 1.0, 1.0),
            ],
        };

        signs
            .iter()
            .map(|&(sx, sy, sz)| self.local_to_global(sx * hx, sy * hy, sz * hz))
            .collect()
    }

    /// Returns whether `other` is completely contained within `self`
    /// (matching upstream `OrientedBoundBox.is_completely_inside` / OCCT
    /// `Bnd_OBB::IsCompletelyInside`).
    ///
    /// Returns `false` if either box is empty.
    pub fn is_completely_inside(&self, other: &OrientedBoundBox) -> bool {
        if self.is_void || other.is_void {
            return false;
        }
        let hx = other.x_size * 0.5;
        let hy = other.y_size * 0.5;
        let hz = other.z_size * 0.5;
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                for sz in [-1.0, 1.0] {
                    let corner = other.local_to_global(sx * hx, sy * hy, sz * hz);
                    if self.is_outside(corner) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Returns whether `point` lies strictly outside this oriented bounding box
    /// (neither inside nor on its surface, within [`TOLERANCE`]).
    ///
    /// Returns `true` if `self` is empty.
    pub fn is_outside(&self, point: Vector) -> bool {
        if self.is_void {
            return true;
        }
        let d = Vector {
            x: point.x - self.center.x,
            y: point.y - self.center.y,
            z: point.z - self.center.z,
        };
        let hx = self.x_size * 0.5 + TOLERANCE;
        let hy = self.y_size * 0.5 + TOLERANCE;
        let hz = self.z_size * 0.5 + TOLERANCE;

        dot_raw(d, self.x_dir).abs() > hx
            || dot_raw(d, self.y_dir).abs() > hy
            || dot_raw(d, self.z_dir).abs() > hz
    }

    /// Returns the tightest axis-aligned [`BoundBox`] enclosing this oriented
    /// bounding box (returns [`BoundBox::empty`] when empty).
    pub fn to_bound_box(&self) -> BoundBox {
        if self.is_void {
            return BoundBox::empty();
        }
        let hx = self.x_size * 0.5;
        let hy = self.y_size * 0.5;
        let hz = self.z_size * 0.5;
        let ex = self.x_dir.x.abs() * hx + self.y_dir.x.abs() * hy + self.z_dir.x.abs() * hz;
        let ey = self.x_dir.y.abs() * hx + self.y_dir.y.abs() * hy + self.z_dir.y.abs() * hz;
        let ez = self.x_dir.z.abs() * hx + self.y_dir.z.abs() * hy + self.z_dir.z.abs() * hz;
        BoundBox {
            xmin: self.center.x - ex,
            ymin: self.center.y - ey,
            zmin: self.center.z - ez,
            xmax: self.center.x + ex,
            ymax: self.center.y + ey,
            zmax: self.center.z + ez,
            is_void: false,
        }
    }

    #[inline]
    fn local_to_global(&self, lx: f64, ly: f64, lz: f64) -> Vector {
        Vector {
            x: self.center.x + self.x_dir.x * lx + self.y_dir.x * ly + self.z_dir.x * lz,
            y: self.center.y + self.x_dir.y * lx + self.y_dir.y * ly + self.z_dir.y * lz,
            z: self.center.z + self.x_dir.z * lx + self.y_dir.z * ly + self.z_dir.z * lz,
        }
    }
}

impl fmt::Display for OrientedBoundBox {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let c = self.center();
        let s = self.size();
        let p = self.plane();
        write!(
            f,
            "OrientedBoundBox(center=({}, {}, {}), size=({}, {}, {}), plane=Plane(origin=({}, {}, {}), x_dir=({}, {}, {}), z_dir=({}, {}, {})))",
            c.x, c.y, c.z,
            s.x, s.y, s.z,
            p.origin.x, p.origin.y, p.origin.z,
            p.x_dir.x, p.x_dir.y, p.x_dir.z,
            p.z_dir.x, p.z_dir.y, p.z_dir.z,
        )
    }
}

#[inline]
fn dot_raw(a: Vector, b: Vector) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

fn normalize_checked(v: Vector, label: &str) -> Result<Vector> {
    if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
        return Err(B123dError::invalid_geometry(format!(
            "{label} components must be finite"
        )));
    }
    let len = (v.x * v.x + v.y * v.y + v.z * v.z).sqrt();
    if len <= TOLERANCE {
        return Err(B123dError::invalid_geometry(format!(
            "{label} must be non-null"
        )));
    }
    Ok(Vector {
        x: v.x / len,
        y: v.y / len,
        z: v.z / len,
    })
}

fn orthonormal_basis_from_pair(raw_x: Vector, raw_y: Vector) -> (Vector, Vector, Vector) {
    let x_dir = normalize_checked(raw_x, "PCA x_dir").unwrap_or(Vector {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    });
    let z_raw = cross_raw(x_dir, raw_y);
    let z_dir =
        normalize_checked(z_raw, "PCA z_dir").unwrap_or_else(|_| default_x_dir_for_normal(x_dir));
    let y_dir = normalize_checked(cross_raw(z_dir, x_dir), "PCA y_dir")
        .unwrap_or_else(|_| cross_raw(z_dir, x_dir));
    (x_dir, y_dir, z_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::types::quat_from_intrinsic_xyz_deg;

    fn vec(x: f64, y: f64, z: f64) -> Vector {
        Vector { x, y, z }
    }

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn empty_and_from_bound_box() {
        let empty = OrientedBoundBox::empty();
        assert!(empty.is_empty());
        assert_eq!(empty.size(), vec(0.0, 0.0, 0.0));
        assert_eq!(empty.diagonal(), 0.0);
        assert!(empty.corners().is_empty());
        assert!(empty.to_bound_box().is_empty());
        assert!(empty.is_outside(vec(0.0, 0.0, 0.0)));
        assert!(!empty.is_completely_inside(&empty));

        let bb = BoundBox {
            xmin: 1.0,
            ymin: 2.0,
            zmin: 3.0,
            xmax: 5.0,
            ymax: 8.0,
            zmax: 15.0,
            is_void: false,
        };
        let obb = OrientedBoundBox::from_bound_box(&bb);
        assert!(!obb.is_empty());
        assert_eq!(obb.center(), vec(3.0, 5.0, 9.0));
        assert_eq!(obb.size(), vec(4.0, 6.0, 12.0));
        assert!(approx(obb.diagonal(), 14.0, 1e-12));
        assert_eq!(obb.to_bound_box(), bb);
    }

    #[test]
    fn new_and_from_plane_and_size_validation() {
        let obb = OrientedBoundBox::from_plane_and_size(Plane::default(), vec(2.0, 4.0, 6.0))
            .expect("valid plane & size");
        assert_eq!(obb.x_direction(), vec(1.0, 0.0, 0.0));
        assert_eq!(obb.y_direction(), vec(0.0, 1.0, 0.0));
        assert_eq!(obb.z_direction(), vec(0.0, 0.0, 1.0));
        assert_eq!(obb.location(), Location::default());

        assert!(
            OrientedBoundBox::from_plane_and_size(Plane::default(), vec(-1.0, 2.0, 3.0)).is_err()
        );
        // Left-handed frame must fail.
        assert!(OrientedBoundBox::new(
            vec(0.0, 0.0, 0.0),
            vec(1.0, 0.0, 0.0),
            vec(0.0, 1.0, 0.0),
            vec(0.0, 0.0, -1.0),
            1.0,
            1.0,
            1.0
        )
        .is_err());
    }

    #[test]
    fn from_points_recovers_rotated_box_extents() {
        let rot = quat_from_intrinsic_xyz_deg(0.0, 0.0, 37.0);
        let center = Vector3::new(5.0, -3.0, 2.0);
        let half = [10.0, 4.0, 1.5];

        let mut pts = Vec::new();
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                for sz in [-1.0, 1.0] {
                    let local = Vector3::new(sx * half[0], sy * half[1], sz * half[2]);
                    pts.push(center + rot * local);
                }
            }
        }

        let obb = OrientedBoundBox::from_points(pts.iter().copied());
        assert!(!obb.is_empty());
        assert!(approx(obb.x_size, 20.0, 1e-6));
        assert!(approx(obb.y_size, 8.0, 1e-6));
        assert!(approx(obb.z_size, 3.0, 1e-6));
        assert!(approx(obb.center.x, 5.0, 1e-6));
        assert!(approx(obb.center.y, -3.0, 1e-6));
        assert!(approx(obb.center.z, 2.0, 1e-6));

        for p in &pts {
            assert!(!obb.is_outside(Vector::from_na_vec3(*p)));
        }

        // Right-handed orthonormal basis check.
        assert!(approx(
            dot_raw(cross_raw(obb.x_dir, obb.y_dir), obb.z_dir),
            1.0,
            1e-12
        ));
    }

    #[test]
    fn from_points_handles_empty_and_single_point() {
        assert!(OrientedBoundBox::from_points(std::iter::empty::<[f64; 3]>()).is_empty());

        let single = OrientedBoundBox::from_points([(2.0, 3.0, 4.0)]);
        assert!(!single.is_empty());
        assert_eq!(single.center(), vec(2.0, 3.0, 4.0));
        assert_eq!(single.size(), vec(0.0, 0.0, 0.0));
        assert_eq!(single.corners(), vec![vec(2.0, 3.0, 4.0)]);
    }

    #[test]
    fn corners_match_upstream_degenerate_and_3d_ordering() {
        // 1D line along Z
        let line_z = OrientedBoundBox::new(
            vec(0.0, 0.0, 0.0),
            vec(1.0, 0.0, 0.0),
            vec(0.0, 1.0, 0.0),
            vec(0.0, 0.0, 1.0),
            0.0,
            0.0,
            4.0,
        )
        .unwrap();
        assert_eq!(
            line_z.corners(),
            vec![vec(0.0, 0.0, 2.0), vec(0.0, 0.0, -2.0)]
        );

        // 2D face in XY plane (polygon order)
        let face_xy = OrientedBoundBox::new(
            vec(0.0, 0.0, 0.0),
            vec(1.0, 0.0, 0.0),
            vec(0.0, 1.0, 0.0),
            vec(0.0, 0.0, 1.0),
            4.0,
            2.0,
            0.0,
        )
        .unwrap();
        assert_eq!(
            face_xy.corners(),
            vec![
                vec(2.0, 1.0, 0.0),
                vec(2.0, -1.0, 0.0),
                vec(-2.0, -1.0, 0.0),
                vec(-2.0, 1.0, 0.0),
            ]
        );

        // 3D box (product((-1, 1), (-1, 1), (-1, 1)))
        let box3 = OrientedBoundBox::new(
            vec(0.0, 0.0, 0.0),
            vec(1.0, 0.0, 0.0),
            vec(0.0, 1.0, 0.0),
            vec(0.0, 0.0, 1.0),
            2.0,
            4.0,
            6.0,
        )
        .unwrap();
        assert_eq!(
            box3.corners(),
            vec![
                vec(-1.0, -2.0, -3.0),
                vec(-1.0, -2.0, 3.0),
                vec(-1.0, 2.0, -3.0),
                vec(-1.0, 2.0, 3.0),
                vec(1.0, -2.0, -3.0),
                vec(1.0, -2.0, 3.0),
                vec(1.0, 2.0, -3.0),
                vec(1.0, 2.0, 3.0),
            ]
        );
    }

    #[test]
    fn containment_and_to_bound_box() {
        let outer =
            OrientedBoundBox::from_plane_and_size(Plane::default(), vec(10.0, 10.0, 10.0)).unwrap();
        let inner =
            OrientedBoundBox::from_plane_and_size(Plane::default(), vec(4.0, 4.0, 4.0)).unwrap();
        let shifted = OrientedBoundBox::new(
            vec(6.0, 0.0, 0.0),
            vec(1.0, 0.0, 0.0),
            vec(0.0, 1.0, 0.0),
            vec(0.0, 0.0, 1.0),
            4.0,
            4.0,
            4.0,
        )
        .unwrap();

        assert!(outer.is_completely_inside(&inner));
        assert!(outer.is_completely_inside(&outer));
        assert!(!inner.is_completely_inside(&outer));
        assert!(!outer.is_completely_inside(&shifted));

        assert!(!outer.is_outside(vec(5.0, 0.0, 0.0))); // on surface
        assert!(outer.is_outside(vec(5.01, 0.0, 0.0)));

        // Rotated square in XY of side 2 rotated 45 deg -> AABB half-extent sqrt(2)
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let rot45 = OrientedBoundBox::new(
            vec(0.0, 0.0, 0.0),
            vec(s, s, 0.0),
            vec(-s, s, 0.0),
            vec(0.0, 0.0, 1.0),
            2.0,
            2.0,
            2.0,
        )
        .unwrap();
        let aabb = rot45.to_bound_box();
        assert!(approx(aabb.xmax, std::f64::consts::SQRT_2, 1e-12));
        assert!(approx(aabb.ymax, std::f64::consts::SQRT_2, 1e-12));
        assert!(approx(aabb.zmax, 1.0, 1e-12));
        assert!(rot45.to_string().starts_with("OrientedBoundBox("));
    }
}
