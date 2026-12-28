//! Self-contained offline 3D HTML & SVG preview generators and the [`Display3D`] trait.
//!
//! Mirrors upstream `build123d/jupyter_tools.py` while eliminating all external
//! CDN / Three.js / VTK dependencies. The generated HTML document embeds the
//! triangulated mesh directly as JSON and renders shaded + wireframe geometry
//! with interactive orbit/zoom controls on a pure HTML5 Canvas2D surface.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use b123d_core::{B123dError, Result};
use b123d_occt_sys::hlr_extrema::ffi::TriangulationData;
use b123d_topology::{
    Compound, Curve, Edge, Face, Part, Shape, Shell, Sketch, Solid, Vertex, Wire,
};

use crate::vtk::{
    compute_triangle_normal, extract_triangulation, to_vtp_xml, to_vtp_xml_with_options,
    VtkExportOptions,
};

/// Default RGBA display color matching upstream `jupyter_tools.DEFAULT_COLOR`.
pub const DEFAULT_COLOR: [f64; 4] = [1.0, 0.8, 0.0, 1.0];

/// Configuration for the self-contained offline HTML preview generator.
#[derive(Debug, Clone, PartialEq)]
pub struct HtmlViewerOptions {
    /// Document title shown in `<title>` and the viewer header.
    pub title: String,
    /// Canvas viewport width in CSS pixels.
    pub width: u32,
    /// Canvas viewport height in CSS pixels.
    pub height: u32,
    /// CSS background color (e.g. `"#141820"`).
    pub background: String,
    /// Optional RGBA color override; `None` falls back to `shape.color` or [`DEFAULT_COLOR`].
    pub color: Option<[f64; 4]>,
    /// Show triangle edge wireframe overlay by default.
    pub show_wireframe: bool,
    /// Show RGB world coordinate axes indicator by default.
    pub show_axes: bool,
    /// Linear deflection for OCCT `BRepMesh_IncrementalMesh`.
    pub linear_deflection: f64,
    /// Angular deflection in radians for OCCT `BRepMesh_IncrementalMesh`.
    pub angular_deflection: f64,
    /// Enable OCCT parallel meshing.
    pub parallel: bool,
}

impl Default for HtmlViewerOptions {
    fn default() -> Self {
        Self {
            title: "build123d Preview".to_string(),
            width: 800,
            height: 520,
            background: "#141820".to_string(),
            color: None,
            show_wireframe: true,
            show_axes: true,
            linear_deflection: 1e-2,
            angular_deflection: 0.15,
            parallel: true,
        }
    }
}

/// A single triangulated object inside an offline preview scene.
#[derive(Debug, Clone)]
pub struct SceneMesh {
    /// Optional display label for the object.
    pub label: String,
    /// Normalized sRGB + alpha color `[r, g, b, a]` in `[0.0, 1.0]`.
    pub color: [f64; 4],
    /// Flat vertex coordinates `[x0, y0, z0, ...]`.
    pub vertices: Vec<f64>,
    /// Flat vertex normals `[nx0, ny0, nz0, ...]` (may be empty).
    pub normals: Vec<f32>,
    /// Flat 0-based triangle indices `[i0, i1, i2, ...]`.
    pub triangles: Vec<u32>,
}

impl SceneMesh {
    /// Build a [`SceneMesh`] from OCCT [`TriangulationData`], label, and RGBA color.
    pub fn from_triangulation(
        label: impl Into<String>,
        color: [f64; 4],
        tri: TriangulationData,
    ) -> Self {
        Self {
            label: label.into(),
            color: [
                color[0].clamp(0.0, 1.0),
                color[1].clamp(0.0, 1.0),
                color[2].clamp(0.0, 1.0),
                color[3].clamp(0.0, 1.0),
            ],
            vertices: tri.nodes,
            normals: tri.normals,
            triangles: tri.triangles,
        }
    }

    /// Number of vertices in this mesh.
    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len() / 3
    }

    /// Number of triangles in this mesh.
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len() / 3
    }
}

/// Visualization trait implemented for [`Shape`] and all typed topological wrappers.
pub trait Display3D {
    /// Export this shape as VTK XML PolyData (`.vtp`) using default options.
    fn to_vtp_xml(&self) -> Result<String>;

    /// Export this shape as VTK XML PolyData (`.vtp`) using explicit options.
    fn to_vtp_xml_with_options(&self, options: &VtkExportOptions) -> Result<String>;

    /// Export this shape as a self-contained offline HTML5 3D preview document.
    fn to_html_preview(&self) -> Result<String>;

    /// Export this shape as a self-contained offline HTML5 3D preview document with options.
    fn to_html_preview_with_options(&self, options: &HtmlViewerOptions) -> Result<String>;

    /// Export this shape as a static isometric SVG projection (no JavaScript required).
    fn to_svg_preview(&self, width: u32, height: u32) -> Result<String>;
}

macro_rules! impl_display_3d {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl Display3D for $ty {
                fn to_vtp_xml(&self) -> Result<String> {
                    to_vtp_xml(self.as_ref())
                }

                fn to_vtp_xml_with_options(&self, options: &VtkExportOptions) -> Result<String> {
                    to_vtp_xml_with_options(self.as_ref(), options)
                }

                fn to_html_preview(&self) -> Result<String> {
                    to_html_preview(self.as_ref())
                }

                fn to_html_preview_with_options(
                    &self,
                    options: &HtmlViewerOptions,
                ) -> Result<String> {
                    to_html_preview_with_options(self.as_ref(), options)
                }

                fn to_svg_preview(&self, width: u32, height: u32) -> Result<String> {
                    let opts = HtmlViewerOptions::default();
                    let mesh = shape_to_scene_mesh(self.as_ref(), &opts, 0)?;
                    triangulation_to_svg_preview(&[mesh], width, height, opts.show_wireframe)
                }
            }
        )+
    };
}

impl_display_3d!(Shape, Vertex, Edge, Wire, Face, Shell, Solid, Compound, Curve, Sketch, Part);

/// Distinct fallback palette used when rendering multi-shape scenes without explicit colors.
const SCENE_PALETTE: &[[f64; 4]] = &[
    DEFAULT_COLOR,
    [0.32, 0.67, 0.96, 1.0],
    [0.38, 0.82, 0.56, 1.0],
    [0.95, 0.45, 0.36, 1.0],
    [0.72, 0.52, 0.96, 1.0],
    [0.96, 0.62, 0.28, 1.0],
];

fn shape_to_scene_mesh(
    shape: &Shape,
    options: &HtmlViewerOptions,
    palette_idx: usize,
) -> Result<SceneMesh> {
    let vtk_opts = VtkExportOptions {
        linear_deflection: options.linear_deflection,
        is_relative: false,
        angular_deflection: options.angular_deflection,
        parallel: options.parallel,
        compute_normals: true,
        compute_cell_normals: false,
        include_uvs: false,
        field_line_width: None,
    };
    let tri = extract_triangulation(shape, &vtk_opts)?;
    let color = options
        .color
        .or_else(|| shape.color.map(|c| [c.r, c.g, c.b, c.a]))
        .unwrap_or(SCENE_PALETTE[palette_idx % SCENE_PALETTE.len()]);
    let label = if shape.label.is_empty() {
        format!("shape_{palette_idx}")
    } else {
        shape.label.clone()
    };
    Ok(SceneMesh::from_triangulation(label, color, tri))
}

/// Generate a self-contained offline HTML5 preview for a single [`Shape`].
pub fn to_html_preview(shape: &Shape) -> Result<String> {
    to_html_preview_with_options(shape, &HtmlViewerOptions::default())
}

/// Generate a self-contained offline HTML5 preview for a single [`Shape`] with options.
pub fn to_html_preview_with_options(shape: &Shape, options: &HtmlViewerOptions) -> Result<String> {
    let mesh = shape_to_scene_mesh(shape, options, 0)?;
    triangulation_to_html_preview(&[mesh], options)
}

/// Generate a self-contained offline HTML5 preview combining multiple shapes.
pub fn shapes_to_html_preview(shapes: &[&Shape], options: &HtmlViewerOptions) -> Result<String> {
    let mut meshes = Vec::with_capacity(shapes.len());
    for (i, shape) in shapes.iter().enumerate() {
        meshes.push(shape_to_scene_mesh(shape, options, i)?);
    }
    triangulation_to_html_preview(&meshes, options)
}

/// Write a self-contained offline HTML5 preview for `shape` to `path`.
pub fn write_html_preview(
    shape: &Shape,
    path: impl AsRef<Path>,
    options: &HtmlViewerOptions,
) -> Result<()> {
    let html = to_html_preview_with_options(shape, options)?;
    fs::write(path, html)?;
    Ok(())
}

/// Render [`SceneMesh`] buffers into a self-contained, zero-CDN HTML5 Canvas2D viewer.
pub fn triangulation_to_html_preview(
    meshes: &[SceneMesh],
    options: &HtmlViewerOptions,
) -> Result<String> {
    if options.width == 0 || options.height == 0 {
        return Err(B123dError::invalid_argument(
            "viewer width and height must be > 0",
        ));
    }

    let total_vertices: usize = meshes.iter().map(SceneMesh::vertex_count).sum();
    let total_triangles: usize = meshes.iter().map(SceneMesh::triangle_count).sum();
    let scene_json = serialize_scene_json(meshes);
    let title_html = escape_html(&options.title);
    let bg_css = escape_html(&options.background);
    let wire_checked = if options.show_wireframe {
        " checked"
    } else {
        ""
    };
    let axes_checked = if options.show_axes { " checked" } else { "" };

    let mut html = String::with_capacity(4096 + scene_json.len());
    let _ = write!(
        html,
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title_html}</title>
<style>
  :root {{ color-scheme: dark; }}
  html, body {{
    margin: 0;
    padding: 0;
    background: {bg_css};
    color: #e6ebf2;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }}
  .b123d-wrap {{
    display: inline-flex;
    flex-direction: column;
    gap: 6px;
    padding: 10px;
  }}
  .b123d-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    font-size: 12px;
  }}
  .b123d-controls {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .b123d-controls button {{
    background: #232a36;
    color: #e6ebf2;
    border: 1px solid #3c4657;
    border-radius: 4px;
    padding: 2px 8px;
    cursor: pointer;
    font-size: 12px;
  }}
  .b123d-canvas {{
    border: 1px solid #2f3847;
    border-radius: 6px;
    cursor: grab;
    display: block;
    background: {bg_css};
  }}
  .b123d-canvas:active {{ cursor: grabbing; }}
  .b123d-hud {{
    font-size: 11px;
    color: #9aa7b8;
  }}
</style>
</head>
<body>
<div class="b123d-wrap">
  <div class="b123d-bar">
    <strong>{title_html}</strong>
    <div class="b123d-controls">
      <label><input type="checkbox" id="b123d-wire"{wire_checked}> Wireframe</label>
      <label><input type="checkbox" id="b123d-axes"{axes_checked}> Axes</label>
      <button type="button" id="b123d-reset">Reset</button>
    </div>
  </div>
  <canvas id="b123d-canvas" class="b123d-canvas" width="{width}" height="{height}"></canvas>
  <div class="b123d-hud">{meshes_len} mesh(es) &middot; {total_vertices} vertices &middot; {total_triangles} triangles &middot; Drag to orbit, scroll to zoom</div>
</div>
<script type="application/json" id="b123d-scene">{scene_json}</script>
<script>
(function() {{
  "use strict";
  const canvas = document.getElementById("b123d-canvas");
  const ctx = canvas.getContext("2d");
  const wireInput = document.getElementById("b123d-wire");
  const axesInput = document.getElementById("b123d-axes");
  const resetBtn = document.getElementById("b123d-reset");
  const scene = JSON.parse(document.getElementById("b123d-scene").textContent);

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const m of scene.meshes) {{
    const v = m.vertices;
    for (let i = 0; i < v.length; i += 3) {{
      if (v[i] < minX) minX = v[i];
      if (v[i] > maxX) maxX = v[i];
      if (v[i + 1] < minY) minY = v[i + 1];
      if (v[i + 1] > maxY) maxY = v[i + 1];
      if (v[i + 2] < minZ) minZ = v[i + 2];
      if (v[i + 2] > maxZ) maxZ = v[i + 2];
    }}
  }}
  const hasGeo = isFinite(minX);
  const cx = hasGeo ? 0.5 * (minX + maxX) : 0;
  const cy = hasGeo ? 0.5 * (minY + maxY) : 0;
  const cz = hasGeo ? 0.5 * (minZ + maxZ) : 0;
  const span = hasGeo ? Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-6) : 1;

  let yaw = 0.7853981633974483;
  let pitch = 0.6154797086703874;
  let zoom = 1.0;

  function project(x, y, z) {{
    const px = x - cx, py = y - cy, pz = z - cz;
    const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const rx = px * cyaw - py * syaw;
    const ry = px * syaw + py * cyaw;
    const sy = ry * sp - pz * cp;
    const depth = ry * cp + pz * sp;
    const scale = (Math.min(canvas.width, canvas.height) * 0.62 * zoom) / span;
    return [canvas.width * 0.5 + rx * scale, canvas.height * 0.5 + sy * scale, depth];
  }}

  function drawAxes() {{
    const len = span * 0.35;
    const o = project(cx, cy, cz);
    const axes = [
      ["X", project(cx + len, cy, cz), "#ef5350"],
      ["Y", project(cx, cy + len, cz), "#66bb6a"],
      ["Z", project(cx, cy, cz + len), "#42a5f5"]
    ];
    ctx.lineWidth = 1.5;
    ctx.font = "11px sans-serif";
    for (const [label, pt, color] of axes) {{
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.moveTo(o[0], o[1]);
      ctx.lineTo(pt[0], pt[1]);
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.fillText(label, pt[0] + 3, pt[1] - 3);
    }}
  }}

  function render() {{
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const faces = [];
    const lx = 0.45, ly = -0.35, lz = 0.82;
    const ll = Math.hypot(lx, ly, lz);
    const lnx = lx / ll, lny = ly / ll, lnz = lz / ll;

    for (const m of scene.meshes) {{
      const v = m.vertices;
      const t = m.triangles;
      const c = m.color;
      for (let i = 0; i < t.length; i += 3) {{
        const i0 = t[i] * 3, i1 = t[i + 1] * 3, i2 = t[i + 2] * 3;
        const p0 = project(v[i0], v[i0 + 1], v[i0 + 2]);
        const p1 = project(v[i1], v[i1 + 1], v[i1 + 2]);
        const p2 = project(v[i2], v[i2 + 1], v[i2 + 2]);
        const ux = v[i1] - v[i0], uy = v[i1 + 1] - v[i0 + 1], uz = v[i1 + 2] - v[i0 + 2];
        const vx = v[i2] - v[i0], vy = v[i2 + 1] - v[i0 + 1], vz = v[i2 + 2] - v[i0 + 2];
        let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl; ny /= nl; nz /= nl;
        const diff = Math.abs(nx * lnx + ny * lny + nz * lnz);
        const shade = 0.25 + 0.75 * diff;
        const r = Math.min(255, Math.round(c[0] * 255 * shade));
        const g = Math.min(255, Math.round(c[1] * 255 * shade));
        const b = Math.min(255, Math.round(c[2] * 255 * shade));
        faces.push({{
          z: (p0[2] + p1[2] + p2[2]) / 3,
          p0, p1, p2,
          fill: `rgba(${{r}},${{g}},${{b}},${{c[3].toFixed(3)}})`
        }});
      }}
    }}

    faces.sort((a, b) => b.z - a.z);
    const drawWire = wireInput.checked;
    ctx.lineWidth = 0.5;
    for (const f of faces) {{
      ctx.beginPath();
      ctx.moveTo(f.p0[0], f.p0[1]);
      ctx.lineTo(f.p1[0], f.p1[1]);
      ctx.lineTo(f.p2[0], f.p2[1]);
      ctx.closePath();
      ctx.fillStyle = f.fill;
      ctx.fill();
      if (drawWire) {{
        ctx.strokeStyle = "rgba(15,20,28,0.35)";
        ctx.stroke();
      }}
    }}

    if (axesInput.checked) {{
      drawAxes();
    }}
  }}

  let dragging = false, lastX = 0, lastY = 0;
  canvas.addEventListener("pointerdown", (e) => {{
    dragging = true; lastX = e.clientX; lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  }});
  canvas.addEventListener("pointermove", (e) => {{
    if (!dragging) return;
    yaw += (e.clientX - lastX) * 0.01;
    pitch = Math.max(-1.55, Math.min(1.55, pitch + (e.clientY - lastY) * 0.01));
    lastX = e.clientX; lastY = e.clientY;
    render();
  }});
  canvas.addEventListener("pointerup", () => {{ dragging = false; }});
  canvas.addEventListener("wheel", (e) => {{
    e.preventDefault();
    zoom = Math.max(0.2, Math.min(10.0, zoom * (e.deltaY > 0 ? 0.9 : 1.1)));
    render();
  }}, {{ passive: false }});
  wireInput.addEventListener("change", render);
  axesInput.addEventListener("change", render);
  resetBtn.addEventListener("click", () => {{
    yaw = 0.7853981633974483; pitch = 0.6154797086703874; zoom = 1.0; render();
  }});

  render();
}})();
</script>
</body>
</html>
"##,
        width = options.width,
        height = options.height,
        meshes_len = meshes.len(),
    );
    Ok(html)
}

/// Render [`SceneMesh`] buffers into a static isometric SVG preview with zero JavaScript.
pub fn triangulation_to_svg_preview(
    meshes: &[SceneMesh],
    width: u32,
    height: u32,
    show_wireframe: bool,
) -> Result<String> {
    if width == 0 || height == 0 {
        return Err(B123dError::invalid_argument(
            "SVG width and height must be > 0",
        ));
    }

    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut min_z = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for m in meshes {
        for v in m.vertices.as_chunks::<3>().0 {
            min_x = min_x.min(v[0]);
            max_x = max_x.max(v[0]);
            min_y = min_y.min(v[1]);
            max_y = max_y.max(v[1]);
            min_z = min_z.min(v[2]);
            max_z = max_z.max(v[2]);
        }
    }

    let has_geo = min_x.is_finite();
    let cx = if has_geo { 0.5 * (min_x + max_x) } else { 0.0 };
    let cy = if has_geo { 0.5 * (min_y + max_y) } else { 0.0 };
    let cz = if has_geo { 0.5 * (min_z + max_z) } else { 0.0 };
    let span = if has_geo {
        (max_x - min_x)
            .max(max_y - min_y)
            .max(max_z - min_z)
            .max(1e-6)
    } else {
        1.0
    };

    let yaw = std::f64::consts::FRAC_PI_4;
    let pitch = 0.615_479_708_670_387_4_f64;
    let (cyaw, syaw) = (yaw.cos(), yaw.sin());
    let (cp, sp) = (pitch.cos(), pitch.sin());
    let scale = (width.min(height) as f64 * 0.62) / span;
    let hw = width as f64 * 0.5;
    let hh = height as f64 * 0.5;

    let project = |x: f64, y: f64, z: f64| -> (f64, f64, f64) {
        let px = x - cx;
        let py = y - cy;
        let pz = z - cz;
        let rx = px * cyaw - py * syaw;
        let ry = px * syaw + py * cyaw;
        let sy = ry * sp - pz * cp;
        let depth = ry * cp + pz * sp;
        (hw + rx * scale, hh + sy * scale, depth)
    };

    struct TriDraw {
        depth: f64,
        p0: (f64, f64),
        p1: (f64, f64),
        p2: (f64, f64),
        r: u8,
        g: u8,
        b: u8,
        a: f64,
    }

    let l_len = (0.45_f64 * 0.45 + 0.35 * 0.35 + 0.82 * 0.82).sqrt();
    let light = [0.45 / l_len, -0.35 / l_len, 0.82 / l_len];

    let mut tris = Vec::new();
    for m in meshes {
        for t in m.triangles.as_chunks::<3>().0 {
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            if i0 * 3 + 2 >= m.vertices.len()
                || i1 * 3 + 2 >= m.vertices.len()
                || i2 * 3 + 2 >= m.vertices.len()
            {
                return Err(B123dError::invalid_geometry(
                    "triangle index out of bounds in SceneMesh",
                ));
            }
            let p0 = project(
                m.vertices[i0 * 3],
                m.vertices[i0 * 3 + 1],
                m.vertices[i0 * 3 + 2],
            );
            let p1 = project(
                m.vertices[i1 * 3],
                m.vertices[i1 * 3 + 1],
                m.vertices[i1 * 3 + 2],
            );
            let p2 = project(
                m.vertices[i2 * 3],
                m.vertices[i2 * 3 + 1],
                m.vertices[i2 * 3 + 2],
            );
            let n = compute_triangle_normal(&m.vertices, i0, i1, i2);
            let diff =
                (n[0] as f64 * light[0] + n[1] as f64 * light[1] + n[2] as f64 * light[2]).abs();
            let shade = 0.25 + 0.75 * diff;
            tris.push(TriDraw {
                depth: (p0.2 + p1.2 + p2.2) / 3.0,
                p0: (p0.0, p0.1),
                p1: (p1.0, p1.1),
                p2: (p2.0, p2.1),
                r: (m.color[0] * 255.0 * shade).clamp(0.0, 255.0).round() as u8,
                g: (m.color[1] * 255.0 * shade).clamp(0.0, 255.0).round() as u8,
                b: (m.color[2] * 255.0 * shade).clamp(0.0, 255.0).round() as u8,
                a: m.color[3].clamp(0.0, 1.0),
            });
        }
    }

    tris.sort_by(|a, b| b.depth.total_cmp(&a.depth));

    let mut out = String::with_capacity(256 + tris.len() * 112);
    let _ = writeln!(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\">"
    );
    let _ = writeln!(
        out,
        "  <rect width=\"{width}\" height=\"{height}\" fill=\"#141820\"/>"
    );
    let stroke_attr = if show_wireframe {
        " stroke=\"rgba(15,20,28,0.35)\" stroke-width=\"0.5\""
    } else {
        ""
    };
    for tri in tris {
        let _ = writeln!(
            out,
            "  <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"rgb({},{},{})\" fill-opacity=\"{:.3}\"{stroke_attr}/>",
            tri.p0.0, tri.p0.1, tri.p1.0, tri.p1.1, tri.p2.0, tri.p2.1, tri.r, tri.g, tri.b, tri.a
        );
    }
    out.push_str("</svg>\n");
    Ok(out)
}

fn serialize_scene_json(meshes: &[SceneMesh]) -> String {
    let mut out = String::from("{\"meshes\":[");
    for (idx, m) in meshes.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"label\":");
        push_json_string(&mut out, &m.label);
        let _ = write!(
            out,
            ",\"color\":[{:.4},{:.4},{:.4},{:.4}],\"vertices\":[",
            m.color[0], m.color[1], m.color[2], m.color[3]
        );
        for (i, v) in m.vertices.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{v:.5}");
        }
        out.push_str("],\"normals\":[");
        for (i, n) in m.normals.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{n:.4}");
        }
        out.push_str("],\"triangles\":[");
        for (i, t) in m.triangles.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{t}");
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    // Prevent `</script>` inside labels from prematurely terminating the JSON script tag.
    out.replace("</", "<\\/")
}

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use b123d_core::geometry::Color;
    use b123d_topology::Solid;

    #[test]
    fn html_preview_is_self_contained_with_zero_external_refs() {
        let bx = Solid::make_box(10.0, 20.0, 30.0).unwrap();
        let html = bx.to_html_preview().unwrap();

        assert!(html.contains("<!DOCTYPE html>"));
        assert!(html.contains("<canvas id=\"b123d-canvas\""));
        assert!(html.contains("<script type=\"application/json\" id=\"b123d-scene\">"));
        assert!(html.contains("12 triangles"));
        assert!(!html.contains("http://"));
        assert!(!html.contains("https://"));
        assert!(!html.contains("three.js"));
        assert!(!html.contains("three.min.js"));
        assert!(!html.contains("cdn"));
    }

    #[test]
    fn html_and_json_escape_script_tags_safely() {
        let mesh = SceneMesh {
            label: "bad</script><img src=x>".to_string(),
            color: DEFAULT_COLOR,
            vertices: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            normals: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            triangles: vec![0, 1, 2],
        };
        let opts = HtmlViewerOptions {
            title: "Test </title><script>alert(1)</script>".to_string(),
            ..Default::default()
        };
        let html = triangulation_to_html_preview(&[mesh], &opts).unwrap();

        assert!(!html.contains("bad</script>"));
        assert!(html.contains("bad<\\/script>"));
        assert!(!html.contains("<script>alert(1)</script>"));
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
    }

    #[test]
    fn multi_shape_preview_preserves_colors_and_labels() {
        let mut s1 = Solid::make_box(10.0, 10.0, 10.0).unwrap().into_shape();
        s1.label = "cube".to_string();
        s1.color = Some(Color::from_rgb(0.2, 0.6, 0.9));

        let mut s2 = Solid::make_cylinder(4.0, 12.0, 360.0)
            .unwrap()
            .into_shape()
            .translated((20.0, 0.0, 0.0))
            .unwrap();
        s2.label = "pin".to_string();

        let opts = HtmlViewerOptions {
            title: "Assembly".to_string(),
            ..Default::default()
        };
        let html = shapes_to_html_preview(&[&s1, &s2], &opts).unwrap();

        assert!(html.contains("2 mesh(es)"));
        assert!(html.contains("\"label\":\"cube\""));
        assert!(html.contains("\"label\":\"pin\""));
        assert!(html.contains("[0.2000,0.6000,0.9000,1.0000]"));
    }

    #[test]
    fn svg_preview_and_display3d_trait_work_for_box_and_null() {
        let bx = Solid::make_box(10.0, 10.0, 10.0).unwrap();
        let svg = bx.to_svg_preview(320, 240).unwrap();
        assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
        assert!(svg.contains("<polygon "));
        assert!(svg.ends_with("</svg>\n"));
        assert!(!svg.contains("http://cdn"));

        let vtp = bx.to_vtp_xml().unwrap();
        assert!(vtp.contains("<VTKFile type=\"PolyData\""));

        let path =
            std::env::temp_dir().join(format!("b123d_viz_html_test_{}.html", std::process::id()));
        write_html_preview(bx.as_ref(), &path, &HtmlViewerOptions::default()).unwrap();
        let disk = fs::read_to_string(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert!(disk.contains("<!DOCTYPE html>"));

        let null_shape = Shape::null();
        assert!(matches!(
            null_shape.to_html_preview(),
            Err(B123dError::NullShape)
        ));
    }
}
