//! Pure-Rust VTK XML PolyData (`.vtp`) exporter built on OCCT `Poly_Triangulation`.
//!
//! Mirrors the triangulation-to-PolyData export capability of upstream
//! `build123d/vtk_tools.py` without requiring any native VTK C++ dependency.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use b123d_core::{B123dError, Result};
use b123d_occt_sys::hlr_extrema::ffi::{shape_extract_triangulation, TriangulationData};
use b123d_topology::Shape;

/// Options controlling tessellation and VTK XML PolyData (`.vtp`) serialization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VtkExportOptions {
    /// Linear deflection passed to `BRepMesh_IncrementalMesh` (default `1e-3`).
    pub linear_deflection: f64,
    /// Interpret [`Self::linear_deflection`] relative to face/edge bounding box.
    pub is_relative: bool,
    /// Angular deflection in radians (default `0.1`).
    pub angular_deflection: f64,
    /// Enable OCCT parallel meshing (default `true`).
    pub parallel: bool,
    /// Include vertex normals in `<PointData>` when available (default `true`).
    pub compute_normals: bool,
    /// Include per-triangle normals in `<CellData>` when `compute_normals` is true (default `true`).
    pub compute_cell_normals: bool,
    /// Include UV texture coordinates (`TCoords`) when available (default `false`).
    pub include_uvs: bool,
    /// Optional `LineWidth` field datum (written when `Some(w)` and `w != 1.0`,
    /// matching upstream `VtkShape`).
    pub field_line_width: Option<f64>,
}

impl Default for VtkExportOptions {
    fn default() -> Self {
        Self {
            linear_deflection: 1e-3,
            is_relative: false,
            angular_deflection: 0.1,
            parallel: true,
            compute_normals: true,
            compute_cell_normals: true,
            include_uvs: false,
            field_line_width: None,
        }
    }
}

impl VtkExportOptions {
    /// Validate deflection parameters before invoking OCCT meshing.
    pub fn validate(&self) -> Result<()> {
        if !self.linear_deflection.is_finite() || self.linear_deflection <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "linear_deflection must be finite and positive, got {}",
                self.linear_deflection
            )));
        }
        if !self.angular_deflection.is_finite() || self.angular_deflection <= 0.0 {
            return Err(B123dError::invalid_argument(format!(
                "angular_deflection must be finite and positive, got {}",
                self.angular_deflection
            )));
        }
        if let Some(w) = self.field_line_width {
            if !w.is_finite() || w <= 0.0 {
                return Err(B123dError::invalid_argument(format!(
                    "field_line_width must be finite and positive, got {w}"
                )));
            }
        }
        Ok(())
    }
}

/// Extract combined OCCT `Poly_Triangulation` buffers for a [`Shape`].
pub fn extract_triangulation(
    shape: &Shape,
    options: &VtkExportOptions,
) -> Result<TriangulationData> {
    options.validate()?;
    let occt = shape.try_as_occt()?;
    shape_extract_triangulation(
        occt,
        options.linear_deflection,
        options.is_relative,
        options.angular_deflection,
        options.parallel,
        options.compute_normals,
    )
    .map_err(B123dError::occt)
}

/// Convert extracted [`TriangulationData`] into a valid ASCII VTK XML PolyData (`.vtp`) string.
pub fn triangulation_to_vtp_xml(
    tri: &TriangulationData,
    options: &VtkExportOptions,
) -> Result<String> {
    options.validate()?;

    if !tri.nodes.len().is_multiple_of(3) {
        return Err(B123dError::invalid_geometry(format!(
            "triangulation nodes length ({}) is not divisible by 3",
            tri.nodes.len()
        )));
    }
    if !tri.triangles.len().is_multiple_of(3) {
        return Err(B123dError::invalid_geometry(format!(
            "triangulation triangles length ({}) is not divisible by 3",
            tri.triangles.len()
        )));
    }

    let nb_points = tri.nodes.len() / 3;
    let nb_polys = tri.triangles.len() / 3;

    if options.compute_normals && tri.has_normals && tri.normals.len() != tri.nodes.len() {
        return Err(B123dError::invalid_geometry(format!(
            "triangulation normals length ({}) does not match nodes length ({})",
            tri.normals.len(),
            tri.nodes.len()
        )));
    }

    for &idx in &tri.triangles {
        if (idx as usize) >= nb_points {
            return Err(B123dError::invalid_geometry(format!(
                "triangle index {idx} out of range for {nb_points} points"
            )));
        }
    }

    let write_point_normals =
        options.compute_normals && tri.has_normals && tri.normals.len() == nb_points * 3;
    let write_uvs = options.include_uvs && tri.has_uvs && tri.uvs.len() == nb_points * 2;
    let write_cell_normals =
        options.compute_normals && options.compute_cell_normals && nb_polys > 0;

    let mut xml = String::with_capacity(512 + nb_points * 64 + nb_polys * 48);
    xml.push_str("<?xml version=\"1.0\"?>\n");
    xml.push_str("<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
    xml.push_str("  <PolyData>\n");
    let _ = writeln!(
        xml,
        "    <Piece NumberOfPoints=\"{nb_points}\" NumberOfVerts=\"0\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"{nb_polys}\">"
    );

    // PointData
    if write_point_normals || write_uvs {
        xml.push_str("      <PointData");
        if write_point_normals {
            xml.push_str(" Normals=\"Normals\"");
        }
        if write_uvs {
            xml.push_str(" TCoords=\"TCoords\"");
        }
        xml.push_str(">\n");
        if write_point_normals {
            xml.push_str(
                "        <DataArray type=\"Float32\" Name=\"Normals\" NumberOfComponents=\"3\" format=\"ascii\">\n",
            );
            for (i, n) in tri.normals.as_chunks::<3>().0.iter().enumerate() {
                if i > 0 {
                    xml.push(' ');
                }
                let _ = write!(xml, "{} {} {}", n[0], n[1], n[2]);
            }
            xml.push_str("\n        </DataArray>\n");
        }
        if write_uvs {
            xml.push_str(
                "        <DataArray type=\"Float64\" Name=\"TCoords\" NumberOfComponents=\"2\" format=\"ascii\">\n",
            );
            for (i, uv) in tri.uvs.as_chunks::<2>().0.iter().enumerate() {
                if i > 0 {
                    xml.push(' ');
                }
                let _ = write!(xml, "{} {}", uv[0], uv[1]);
            }
            xml.push_str("\n        </DataArray>\n");
        }
        xml.push_str("      </PointData>\n");
    } else {
        xml.push_str("      <PointData/>\n");
    }

    // CellData
    if write_cell_normals {
        xml.push_str("      <CellData Normals=\"Normals\">\n");
        xml.push_str(
            "        <DataArray type=\"Float32\" Name=\"Normals\" NumberOfComponents=\"3\" format=\"ascii\">\n",
        );
        for (i, t) in tri.triangles.as_chunks::<3>().0.iter().enumerate() {
            let n =
                compute_triangle_normal(&tri.nodes, t[0] as usize, t[1] as usize, t[2] as usize);
            if i > 0 {
                xml.push(' ');
            }
            let _ = write!(xml, "{} {} {}", n[0], n[1], n[2]);
        }
        xml.push_str("\n        </DataArray>\n");
        xml.push_str("      </CellData>\n");
    } else {
        xml.push_str("      <CellData/>\n");
    }

    // Points
    xml.push_str("      <Points>\n");
    xml.push_str(
        "        <DataArray type=\"Float64\" Name=\"Points\" NumberOfComponents=\"3\" format=\"ascii\">\n",
    );
    for (i, p) in tri.nodes.as_chunks::<3>().0.iter().enumerate() {
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{} {} {}", p[0], p[1], p[2]);
    }
    xml.push_str("\n        </DataArray>\n");
    xml.push_str("      </Points>\n");

    // Polys (connectivity + offsets)
    xml.push_str("      <Polys>\n");
    xml.push_str("        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n");
    for (i, t) in tri.triangles.as_chunks::<3>().0.iter().enumerate() {
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{} {} {}", t[0], t[1], t[2]);
    }
    xml.push_str("\n        </DataArray>\n");
    xml.push_str("        <DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n");
    for i in 0..nb_polys {
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{}", (i + 1) * 3);
    }
    xml.push_str("\n        </DataArray>\n");
    xml.push_str("      </Polys>\n");

    // Optional FieldData (mirrors upstream VtkShape LineWidth)
    if let Some(width) = options.field_line_width {
        if (width - 1.0).abs() > f64::EPSILON {
            xml.push_str("      <FieldData>\n");
            xml.push_str(
                "        <DataArray type=\"Float32\" Name=\"LineWidth\" NumberOfTuples=\"1\" format=\"ascii\">\n",
            );
            let _ = writeln!(xml, "          {}", width as f32);
            xml.push_str("        </DataArray>\n");
            xml.push_str("      </FieldData>\n");
        }
    }

    xml.push_str("    </Piece>\n");
    xml.push_str("  </PolyData>\n");
    xml.push_str("</VTKFile>\n");

    Ok(xml)
}

/// Export a [`Shape`] to an ASCII VTK XML PolyData (`.vtp`) string using default options.
pub fn to_vtp_xml(shape: &Shape) -> Result<String> {
    to_vtp_xml_with_options(shape, &VtkExportOptions::default())
}

/// Export a [`Shape`] to an ASCII VTK XML PolyData (`.vtp`) string using explicit options.
pub fn to_vtp_xml_with_options(shape: &Shape, options: &VtkExportOptions) -> Result<String> {
    let tri = extract_triangulation(shape, options)?;
    triangulation_to_vtp_xml(&tri, options)
}

/// Export a [`Shape`] directly to a `.vtp` file on disk.
pub fn write_vtp_file(
    shape: &Shape,
    path: impl AsRef<Path>,
    options: &VtkExportOptions,
) -> Result<()> {
    let xml = to_vtp_xml_with_options(shape, options)?;
    fs::write(path, xml)?;
    Ok(())
}

/// Compute a unit face normal for triangle `(i0, i1, i2)` in flat `[x, y, z, ...]` coordinates.
#[inline]
pub(crate) fn compute_triangle_normal(nodes: &[f64], i0: usize, i1: usize, i2: usize) -> [f32; 3] {
    let p0 = [nodes[i0 * 3], nodes[i0 * 3 + 1], nodes[i0 * 3 + 2]];
    let p1 = [nodes[i1 * 3], nodes[i1 * 3 + 1], nodes[i1 * 3 + 2]];
    let p2 = [nodes[i2 * 3], nodes[i2 * 3 + 1], nodes[i2 * 3 + 2]];
    let ux = p1[0] - p0[0];
    let uy = p1[1] - p0[1];
    let uz = p1[2] - p0[2];
    let vx = p2[0] - p0[0];
    let vy = p2[1] - p0[1];
    let vz = p2[2] - p0[2];
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len <= 1e-18 {
        [0.0, 0.0, 0.0]
    } else {
        [(nx / len) as f32, (ny / len) as f32, (nz / len) as f32]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_topology::Solid;

    fn sample_triangulation() -> TriangulationData {
        TriangulationData {
            nodes: vec![
                0.0, 0.0, 0.0, //
                1.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, //
                1.0, 1.0, 0.0, //
            ],
            normals: vec![
                0.0, 0.0, 1.0, //
                0.0, 0.0, 1.0, //
                0.0, 0.0, 1.0, //
                0.0, 0.0, 1.0, //
            ],
            uvs: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            triangles: vec![0, 1, 2, 1, 3, 2],
            deflection: 1e-3,
            has_normals: true,
            has_uvs: true,
        }
    }

    #[test]
    fn synthetic_triangulation_produces_valid_vtp_xml() {
        let tri = sample_triangulation();
        let opts = VtkExportOptions {
            include_uvs: true,
            field_line_width: Some(2.5),
            ..Default::default()
        };
        let xml = triangulation_to_vtp_xml(&tri, &opts).unwrap();

        assert!(xml.starts_with("<?xml version=\"1.0\"?>"));
        assert!(
            xml.contains("<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">")
        );
        assert!(xml.contains("NumberOfPoints=\"4\""));
        assert!(xml.contains("NumberOfPolys=\"2\""));
        assert!(xml.contains("<PointData Normals=\"Normals\" TCoords=\"TCoords\">"));
        assert!(xml.contains("<CellData Normals=\"Normals\">"));
        assert!(xml.contains("Name=\"connectivity\""));
        assert!(xml.contains("0 1 2 1 3 2"));
        assert!(xml.contains("Name=\"offsets\""));
        assert!(xml.contains("3 6"));
        assert!(xml.contains("Name=\"LineWidth\""));
        assert!(xml.contains("2.5"));
        assert!(xml.ends_with("</VTKFile>\n"));
    }

    #[test]
    fn validation_rejects_bad_inputs() {
        let null_shape = Shape::null();
        assert!(matches!(
            to_vtp_xml(&null_shape),
            Err(B123dError::NullShape)
        ));

        let bad_opts = VtkExportOptions {
            linear_deflection: 0.0,
            ..Default::default()
        };
        let tri = sample_triangulation();
        assert!(triangulation_to_vtp_xml(&tri, &bad_opts).is_err());

        let mut bad_idx = sample_triangulation();
        bad_idx.triangles = vec![0, 1, 9];
        assert!(triangulation_to_vtp_xml(&bad_idx, &VtkExportOptions::default()).is_err());

        let mut bad_nodes = sample_triangulation();
        bad_nodes.nodes.pop();
        assert!(triangulation_to_vtp_xml(&bad_nodes, &VtkExportOptions::default()).is_err());

        let mut bad_normals = sample_triangulation();
        bad_normals.normals.pop();
        assert!(triangulation_to_vtp_xml(&bad_normals, &VtkExportOptions::default()).is_err());
    }

    #[test]
    fn box_exports_12_triangles_with_normals_and_offsets() {
        let bx = Solid::make_box(10.0, 20.0, 30.0).unwrap();
        let xml = to_vtp_xml(bx.as_ref()).unwrap();

        assert!(xml.contains("NumberOfPolys=\"12\""));
        assert!(xml.contains("<PointData Normals=\"Normals\">"));
        assert!(xml.contains("<CellData Normals=\"Normals\">"));
        assert!(xml.contains("3 6 9 12 15 18 21 24 27 30 33 36"));
        assert!(!xml.contains("LineWidth"));
    }

    #[test]
    fn cylinder_exports_curved_mesh_and_writes_vtp_file() {
        let cyl = Solid::make_cylinder(5.0, 15.0, 360.0).unwrap();
        let opts = VtkExportOptions {
            linear_deflection: 0.05,
            angular_deflection: 0.25,
            ..Default::default()
        };
        let path =
            std::env::temp_dir().join(format!("b123d_viz_vtk_test_{}.vtp", std::process::id()));
        write_vtp_file(cyl.as_ref(), &path, &opts).unwrap();
        let xml = fs::read_to_string(&path).unwrap();
        let _ = fs::remove_file(&path);

        assert!(xml.contains("<VTKFile type=\"PolyData\""));
        assert!(xml.contains("Name=\"Normals\""));
        assert!(!xml.contains("NumberOfPolys=\"0\""));
    }
}
