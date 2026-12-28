//! Pure-Rust Surface Nets isosurface reconstruction from 3D medical HU volumes.
//!
//! Extracts watertight, indexed triangle meshes (`qa_3d_core::MeshData`) at any Hounsfield Unit
//! threshold (e.g. bone `>= 280 HU`, contrast vessels `>= 180 HU`, soft tissue / skin `>= -200 HU`),
//! with optional volume-preserving Taubin smoothing and direct export to:
//! - Binary STL (for surgical guides & 3D printing, in true physical millimeters)
//! - Quick3D `Scene3D` / GLB / OBJ+MTL (for WGSL GPU path tracing & BVH collision linting in Quick3D)

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, bail};
use qa_3d_core::{
    LightingPreset, MeshData, PbrMaterial, Scene3D, Transform3D, Vec3, Vertex3D,
    export_scene_glb, export_scene_obj_mtl,
};

use crate::volume3d::Volume3d;

/// Clinical presets for 3D isosurface mesh extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsosurfacePreset {
    pub name: &'static str,
    pub threshold_hu: f32,
    pub smooth_iterations: u32,
    pub base_color: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
}

impl IsosurfacePreset {
    pub const BONE: Self = Self {
        name: "bone",
        threshold_hu: 260.0,
        smooth_iterations: 4,
        base_color: [0.92, 0.89, 0.82],
        roughness: 0.42,
        metallic: 0.02,
    };

    pub const VESSELS: Self = Self {
        name: "vessels",
        threshold_hu: 160.0,
        smooth_iterations: 4,
        base_color: [0.78, 0.14, 0.16],
        roughness: 0.28,
        metallic: 0.04,
    };

    pub const SOFT_TISSUE: Self = Self {
        name: "soft_tissue",
        threshold_hu: -60.0,
        smooth_iterations: 6,
        base_color: [0.84, 0.56, 0.50],
        roughness: 0.48,
        metallic: 0.0,
    };

    pub const SKIN: Self = Self {
        name: "skin",
        threshold_hu: -380.0,
        smooth_iterations: 6,
        base_color: [0.88, 0.72, 0.62],
        roughness: 0.58,
        metallic: 0.0,
    };

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "bone" | "skeleton" | "ribs" => Some(Self::BONE),
            "vessels" | "angio" | "vascular" => Some(Self::VESSELS),
            "soft" | "soft_tissue" | "organ" => Some(Self::SOFT_TISSUE),
            "skin" | "surface" | "body" => Some(Self::SKIN),
            _ => None,
        }
    }
}

/// Configuration for `extract_isosurface`.
#[derive(Debug, Clone, Copy)]
pub struct IsosurfaceOptions {
    /// Isosurface threshold in Hounsfield Units (voxels `>= threshold_hu` are inside).
    pub threshold_hu: f32,
    /// Voxel sampling stride (`1` = full resolution, `2` = 2x coarser & ~8x faster).
    pub stride: usize,
    /// Volume-preserving Taubin smoothing iterations (`0` disables smoothing).
    pub smooth_iterations: u32,
    /// Scale factor applied to physical millimeters (`1.0` = mm for STL 3D printing, `0.01` = dm/studio units).
    pub unit_scale: f32,
    /// Center the mesh at the origin `(0, 0, 0)`.
    pub center_at_origin: bool,
}

impl Default for IsosurfaceOptions {
    fn default() -> Self {
        Self {
            threshold_hu: IsosurfacePreset::BONE.threshold_hu,
            stride: 1,
            smooth_iterations: 4,
            unit_scale: 1.0,
            center_at_origin: true,
        }
    }
}

/// Summary statistics of an extracted medical mesh.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct IsosurfaceStats {
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub threshold_hu: f32,
    pub stride: usize,
    pub bounds_min_mm: [f32; 3],
    pub bounds_max_mm: [f32; 3],
    pub surface_area_mm2: f64,
}

const CUBE_CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

const CUBE_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

/// Extract an indexed, watertight Surface Nets triangle mesh from a `Volume3d`.
///
/// Coordinate convention aligns with Quick3D right-handed Y-up studio space:
/// - `X` = patient Left (+X) / Right (-X)
/// - `Y` = patient Superior (+Y, head) / Inferior (-Y, feet)  [from DICOM Z]
/// - `Z` = patient Anterior (+Z, front) / Posterior (-Z, back) [from inverted DICOM Y]
pub fn extract_isosurface(
    vol: &Volume3d,
    opts: IsosurfaceOptions,
) -> Result<(MeshData, IsosurfaceStats)> {
    let stride = opts.stride.max(1);
    let xy_spacing = (vol.spacing[0] + vol.spacing[1]) * 0.5;
    // Automatically upsample anisotropic Z slices (e.g. 2.5mm/5mm CT) so the extracted
    // Surface Nets mesh is isotropic and free of horizontal staircase terraces!
    let z_subdiv: usize = if vol.spacing[2] > xy_spacing * 1.35 {
        ((vol.spacing[2] / xy_spacing).round() as usize).clamp(1, 4)
    } else {
        1
    };

    let sx = (vol.nx + stride - 1) / stride;
    let sy = (vol.ny + stride - 1) / stride;
    let base_sz = (vol.nz + stride - 1) / stride;
    let sz = if base_sz > 1 {
        (base_sz - 1) * z_subdiv + 1
    } else {
        base_sz
    };
    if sx < 2 || sy < 2 || sz < 2 {
        bail!("Volume dimensions ({sx}x{sy}x{sz} at stride {stride}) too small for isosurface extraction");
    }

    let z_step_vox = (stride as f32) / (z_subdiv as f32);
    let sample = |gx: usize, gy: usize, gz: usize| -> f32 {
        let fx = (gx * stride).min(vol.nx - 1) as f32;
        let fy = (gy * stride).min(vol.ny - 1) as f32;
        let fz = (gz as f32 * z_step_vox).min((vol.nz - 1) as f32);
        // Smoothstep-weighted trilinear sample along Z eliminates slice-boundary staircase ridges
        let z0 = fz.floor() as usize;
        let z1 = (z0 + 1).min(vol.nz - 1);
        let t_raw = (fz - z0 as f32).clamp(0.0, 1.0);
        let t = t_raw * t_raw * (3.0 - 2.0 * t_raw);
        let x_i = fx as usize;
        let y_i = fy as usize;
        let v0 = vol.voxels[(z0 * vol.ny + y_i) * vol.nx + x_i] as f32;
        let v1 = vol.voxels[(z1 * vol.ny + y_i) * vol.nx + x_i] as f32;
        v0 + (v1 - v0) * t
    };

    let iso = opts.threshold_hu;
    let cx = sx - 1;
    let cy = sy - 1;
    let cz = sz - 1;

    let half_mm = [
        vol.nx as f32 * vol.spacing[0] * 0.5,
        vol.ny as f32 * vol.spacing[1] * 0.5,
        vol.nz as f32 * vol.spacing[2] * 0.5,
    ];

    let to_world = |fx: f32, fy: f32, fz: f32| -> Vec3 {
        let mx = fx * stride as f32 * vol.spacing[0];
        let my = fy * stride as f32 * vol.spacing[1];
        let mz = fz * z_step_vox * vol.spacing[2];
        let (rx, ry, rz) = if opts.center_at_origin {
            (mx - half_mm[0], mz - half_mm[2], half_mm[1] - my)
        } else {
            (mx, mz, vol.ny as f32 * vol.spacing[1] - my)
        };
        Vec3::new(rx, ry, rz) * opts.unit_scale
    };

    // Pass 1: Place one vertex per active grid cell at the centroid of its edge crossings.
    let mut cell_to_vert: HashMap<(usize, usize, usize), u32> = HashMap::new();
    let mut positions: Vec<Vec3> = Vec::new();

    for gz in 0..cz {
        for gy in 0..cy {
            for gx in 0..cx {
                let mut vals = [0.0f32; 8];
                let mut mask = 0u8;
                for (i, &[ox, oy, oz]) in CUBE_CORNERS.iter().enumerate() {
                    let v = sample(gx + ox, gy + oy, gz + oz);
                    vals[i] = v;
                    if v >= iso {
                        mask |= 1 << i;
                    }
                }
                if mask == 0 || mask == 0xFF {
                    continue;
                }

                let mut sum = [0.0f32; 3];
                let mut crossings = 0u32;
                for &(a, b) in &CUBE_EDGES {
                    let ia = (mask >> a) & 1;
                    let ib = (mask >> b) & 1;
                    if ia == ib {
                        continue;
                    }
                    let va = vals[a];
                    let vb = vals[b];
                    let denom = vb - va;
                    let t = if denom.abs() > 1e-6 {
                        ((iso - va) / denom).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let ca = CUBE_CORNERS[a];
                    let cb = CUBE_CORNERS[b];
                    sum[0] += ca[0] as f32 + t * (cb[0] as f32 - ca[0] as f32);
                    sum[1] += ca[1] as f32 + t * (cb[1] as f32 - ca[1] as f32);
                    sum[2] += ca[2] as f32 + t * (cb[2] as f32 - ca[2] as f32);
                    crossings += 1;
                }

                if crossings > 0 {
                    let inv = 1.0 / crossings as f32;
                    let idx = positions.len() as u32;
                    positions.push(to_world(
                        gx as f32 + sum[0] * inv,
                        gy as f32 + sum[1] * inv,
                        gz as f32 + sum[2] * inv,
                    ));
                    cell_to_vert.insert((gx, gy, gz), idx);
                }
            }
        }
    }

    if positions.is_empty() {
        bail!("No voxels crossed threshold {iso:.1} HU");
    }

    // Pass 2: Emit one quad (2 triangles) for every interior grid edge that crosses `iso`.
    let mut indices: Vec<u32> = Vec::with_capacity(positions.len() * 6);
    let push_quad = |indices: &mut Vec<u32>, q: [u32; 4], flip: bool| {
        if flip {
            indices.extend_from_slice(&[q[0], q[3], q[2], q[0], q[2], q[1]]);
        } else {
            indices.extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
        }
    };

    // X-axis edges: (gx, gy, gz) -> (gx + 1, gy, gz), shared by 4 cells around (gy-1..gy, gz-1..gz)
    for gz in 1..cz {
        for gy in 1..cy {
            for gx in 0..cx {
                let a = sample(gx, gy, gz) >= iso;
                let b = sample(gx + 1, gy, gz) >= iso;
                if a == b {
                    continue;
                }
                if let (Some(&v0), Some(&v1), Some(&v2), Some(&v3)) = (
                    cell_to_vert.get(&(gx, gy - 1, gz - 1)),
                    cell_to_vert.get(&(gx, gy, gz - 1)),
                    cell_to_vert.get(&(gx, gy, gz)),
                    cell_to_vert.get(&(gx, gy - 1, gz)),
                ) {
                    push_quad(&mut indices, [v0, v1, v2, v3], !a);
                }
            }
        }
    }

    // Y-axis edges: (gx, gy, gz) -> (gx, gy + 1, gz), shared by 4 cells around (gx-1..gx, gz-1..gz)
    for gz in 1..cz {
        for gy in 0..cy {
            for gx in 1..cx {
                let a = sample(gx, gy, gz) >= iso;
                let b = sample(gx, gy + 1, gz) >= iso;
                if a == b {
                    continue;
                }
                if let (Some(&v0), Some(&v1), Some(&v2), Some(&v3)) = (
                    cell_to_vert.get(&(gx - 1, gy, gz - 1)),
                    cell_to_vert.get(&(gx - 1, gy, gz)),
                    cell_to_vert.get(&(gx, gy, gz)),
                    cell_to_vert.get(&(gx, gy, gz - 1)),
                ) {
                    push_quad(&mut indices, [v0, v1, v2, v3], !a);
                }
            }
        }
    }

    // Z-axis edges: (gx, gy, gz) -> (gx, gy, gz + 1), shared by 4 cells around (gx-1..gx, gy-1..gy)
    for gz in 0..cz {
        for gy in 1..cy {
            for gx in 1..cx {
                let a = sample(gx, gy, gz) >= iso;
                let b = sample(gx, gy, gz + 1) >= iso;
                if a == b {
                    continue;
                }
                if let (Some(&v0), Some(&v1), Some(&v2), Some(&v3)) = (
                    cell_to_vert.get(&(gx - 1, gy - 1, gz)),
                    cell_to_vert.get(&(gx, gy - 1, gz)),
                    cell_to_vert.get(&(gx, gy, gz)),
                    cell_to_vert.get(&(gx - 1, gy, gz)),
                ) {
                    push_quad(&mut indices, [v0, v1, v2, v3], !a);
                }
            }
        }
    }

    if indices.is_empty() {
        bail!("Isosurface at {iso:.1} HU produced 0 triangles");
    }

    // Pass 3: Optional volume-preserving Taubin smoothing (lambda = 0.5, mu = -0.53).
    if opts.smooth_iterations > 0 {
        taubin_smooth(&mut positions, &indices, opts.smooth_iterations, 0.50, -0.53);
    }

    // Pass 4: Compute smooth area-weighted vertex normals and surface area.
    let mut normals = vec![Vec3::ZERO; positions.len()];
    let mut surface_area_units2 = 0.0f64;
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let e1 = positions[i1] - positions[i0];
        let e2 = positions[i2] - positions[i0];
        let n = e1.cross(e2);
        let len = n.length();
        if len > 1e-12 {
            surface_area_units2 += 0.5 * len as f64;
            normals[i0] += n;
            normals[i1] += n;
            normals[i2] += n;
        }
    }

    // Compute bounds and pack into `qa_3d_core::MeshData`.
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for &p in &positions {
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    let span = (bmax - bmin).max(Vec3::splat(1e-4));

    let vertices: Vec<Vertex3D> = positions
        .iter()
        .zip(normals.iter())
        .map(|(&pos, &n)| {
            let unit_n = if n.length_squared() > 1e-12 {
                n.normalize()
            } else {
                Vec3::Y
            };
            let u = ((pos.x - bmin.x) / span.x).clamp(0.0, 1.0);
            let v = ((pos.y - bmin.y) / span.y).clamp(0.0, 1.0);
            Vertex3D::new(pos.to_array(), unit_n.to_array(), [u, v])
        })
        .collect();

    let inv_scale = if opts.unit_scale.abs() > 1e-6 {
        1.0 / opts.unit_scale
    } else {
        1.0
    };
    let stats = IsosurfaceStats {
        vertex_count: vertices.len(),
        triangle_count: indices.len() / 3,
        threshold_hu: iso,
        stride,
        bounds_min_mm: (bmin * inv_scale).to_array(),
        bounds_max_mm: (bmax * inv_scale).to_array(),
        surface_area_mm2: surface_area_units2 * (inv_scale as f64 * inv_scale as f64),
    };

    let mut mesh = MeshData::from_parts(vertices, indices);
    mesh.ensure_tangents();
    Ok((mesh, stats))
}

fn taubin_smooth(
    positions: &mut [Vec3],
    indices: &[u32],
    iterations: u32,
    lambda: f32,
    mu: f32,
) {
    let n = positions.len();
    let mut neighbors: Vec<Vec<u32>> = vec![Vec::new(); n];
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [tri[0], tri[1], tri[2]];
        neighbors[a as usize].push(b);
        neighbors[a as usize].push(c);
        neighbors[b as usize].push(a);
        neighbors[b as usize].push(c);
        neighbors[c as usize].push(a);
        neighbors[c as usize].push(b);
    }
    for list in &mut neighbors {
        list.sort_unstable();
        list.dedup();
    }

    let mut scratch = vec![Vec3::ZERO; n];
    for _ in 0..iterations {
        for &factor in &[lambda, mu] {
            for i in 0..n {
                let adj = &neighbors[i];
                if adj.is_empty() {
                    scratch[i] = positions[i];
                    continue;
                }
                let mut avg = Vec3::ZERO;
                for &j in adj {
                    avg += positions[j as usize];
                }
                avg /= adj.len() as f32;
                scratch[i] = positions[i] + (avg - positions[i]) * factor;
            }
            positions.copy_from_slice(&scratch);
        }
    }
}

/// Build a studio-lit Quick3D `Scene3D` containing an extracted medical mesh, ready for
/// Quick3D WGSL GPU path tracing, GLB/OBJ export, or interactive Studio 3D inspection.
pub fn build_quick3d_scene(
    title: impl Into<String>,
    mesh: MeshData,
    preset: IsosurfacePreset,
) -> Scene3D {
    let mut scene = Scene3D::new(title);
    scene.apply_lighting_preset(LightingPreset::Studio);
    scene.show_grid = true;
    scene.show_gizmo = false;

    let material = PbrMaterial::solid(
        preset.base_color[0],
        preset.base_color[1],
        preset.base_color[2],
        preset.metallic,
        preset.roughness,
    );
    let node_id = scene.add_node(
        format!("DICOM {}", preset.name),
        "Medical",
        Transform3D::default(),
        material,
        mesh,
    );
    scene.select_one(Some(node_id));
    if let Some(bounds) = scene.selection_bounds() {
        scene.camera.yaw_deg = -32.0;
        scene.camera.pitch_deg = 18.0;
        scene.camera.frame_bounds(bounds, 16.0 / 9.0);
    }
    scene
}

/// Write a `MeshData` to a standard Binary STL file (ideal for 3D printing & CAD surgical guides).
pub fn export_mesh_stl_binary(mesh: &MeshData, path: &Path) -> Result<usize> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let tri_count = mesh.indices.len() / 3;
    let mut file = std::fs::File::create(path)
        .with_context(|| format!("failed to create STL file {}", path.display()))?;

    let mut header = [0u8; 80];
    let banner = b"QuickDICOM Pure-Rust Surface Nets STL (units: mm)";
    header[..banner.len()].copy_from_slice(banner);
    file.write_all(&header)?;
    file.write_all(&(tri_count as u32).to_le_bytes())?;

    let mut buf = Vec::with_capacity(tri_count * 50);
    for tri in mesh.indices.chunks_exact(3) {
        let p0 = Vec3::from_array(mesh.vertices[tri[0] as usize].pos);
        let p1 = Vec3::from_array(mesh.vertices[tri[1] as usize].pos);
        let p2 = Vec3::from_array(mesh.vertices[tri[2] as usize].pos);
        let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        for f in [
            n.x, n.y, n.z, p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, p2.x, p2.y, p2.z,
        ] {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        buf.extend_from_slice(&0u16.to_le_bytes());
    }
    file.write_all(&buf)?;
    Ok(tri_count)
}

/// Convenience exporter supporting `.stl`, `.glb`, and `.obj` (via `qa-3d-core`).
pub fn export_volume_mesh(
    vol: &Volume3d,
    preset: IsosurfacePreset,
    opts: IsosurfaceOptions,
    path: &Path,
) -> Result<IsosurfaceStats> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("stl")
        .to_ascii_lowercase();
    let (mesh, stats) = extract_isosurface(vol, opts)?;
    match ext.as_str() {
        "stl" => {
            export_mesh_stl_binary(&mesh, path)?;
        }
        "glb" | "gltf" => {
            let scene = build_quick3d_scene("QuickDICOM Export", mesh, preset);
            export_scene_glb(&scene, path)?;
        }
        "obj" => {
            let scene = build_quick3d_scene("QuickDICOM Export", mesh, preset);
            export_scene_obj_mtl(&scene, path)?;
        }
        other => bail!("Unsupported 3D mesh format '.{other}' (expected .stl, .glb, or .obj)"),
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::MedicalWorkspace;

    #[test]
    fn extract_bone_isosurface_and_export_stl_glb_obj() {
        let dir = tempfile::tempdir().unwrap();
        let ws = MedicalWorkspace::new();
        ws.load_demo_phantom(dir.path()).unwrap();
        let (_, vol) = ws.volume_for_series(None).expect("volume built from demo phantom");
        let opts = IsosurfaceOptions {
            threshold_hu: IsosurfacePreset::BONE.threshold_hu,
            stride: 2,
            smooth_iterations: 2,
            unit_scale: 1.0,
            center_at_origin: true,
        };
        let (mesh, stats) = extract_isosurface(&vol, opts).expect("bone mesh extracted");
        assert!(stats.vertex_count > 100);
        assert!(stats.triangle_count > 100);
        assert!(stats.surface_area_mm2 > 100.0);
        assert_eq!(mesh.indices.len(), stats.triangle_count * 3);

        let stl = dir.path().join("ribs.stl");
        let glb = dir.path().join("ribs.glb");
        let obj = dir.path().join("ribs.obj");
        export_mesh_stl_binary(&mesh, &stl).unwrap();
        assert_eq!(
            std::fs::metadata(&stl).unwrap().len(),
            84 + (stats.triangle_count as u64) * 50
        );
        let scene = build_quick3d_scene("Demo Bone", mesh, IsosurfacePreset::BONE);
        export_scene_glb(&scene, &glb).unwrap();
        export_scene_obj_mtl(&scene, &obj).unwrap();
        assert!(std::fs::metadata(&glb).unwrap().len() > 256);
        assert!(std::fs::metadata(&obj).unwrap().len() > 256);
    }
}
