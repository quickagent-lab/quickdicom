//! Fast Parallel Multi-Layer Smooth Surface Nets Mesh Extraction (`qa-med-core`).
//!
//! Converts a 3D `Volume3d` + `AnatomyAnalysis` into 6 watertight, Taubin-smoothed triangle meshes
//! in normalized QuickDICOM / Quick3D world space (`[-half_w, +half_w]`), ready for
//! hardware 4x MSAA Fresnel X-Ray / PBR / Nebula WGPU rasterization.

use qa_3d_core::Vec3;
use rayon::prelude::*;

use crate::anatomy::{AnatomyAnalysis, AnatomyLayer};
use crate::volume3d::Volume3d;

/// Smooth indexed triangle mesh for a single anatomical layer (`Lung`, `Vessels`, `Airways`, etc.).
#[derive(Debug, Clone, Default)]
pub struct AnatomyLayerMesh {
    pub layer: u8,
    /// World-space vertex positions (`+X = L, +Y = S, +Z = A`, max extent = `1.0`).
    pub positions: Vec<[f32; 3]>,
    /// Area-weighted smooth unit outward normals.
    pub normals: Vec<[f32; 3]>,
    /// Laterality sign (`-1.0` = Right lung/side, `+1.0` = Left lung/side, `0.0` = Midline)
    /// used by the GPU vertex shader for 144fps zero-rebuild Exploded View ("结构拆解").
    pub side_signs: Vec<f32>,
    /// Dynamic sub-organ part ID (`0` = default, `1..=63` = `AnatomyPartInfo::part_id`) per vertex
    /// for 144fps zero-rebuild per-organ visibility, opacity & solo filtering.
    pub part_ids: Vec<u8>,
    /// Triangle indices (CCW outward).
    pub indices: Vec<u32>,
}

impl AnatomyLayerMesh {
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Complete 6-layer smooth 3D anatomical mesh bundle extracted from a CT `Volume3d`.
#[derive(Debug, Clone)]
pub struct AnatomyMeshSet {
    pub layers: [AnatomyLayerMesh; 6],
    pub world_half: [f32; 3],
}

impl AnatomyMeshSet {
    pub fn layer(&self, l: AnatomyLayer) -> &AnatomyLayerMesh {
        &self.layers[l.index()]
    }

    pub fn total_triangles(&self) -> usize {
        self.layers.iter().map(|m| m.triangle_count()).sum()
    }

    pub fn total_vertices(&self) -> usize {
        self.layers.iter().map(|m| m.positions.len()).sum()
    }
}

/// Extract all 6 smooth anatomical meshes in parallel from a `Volume3d` and its `AnatomyAnalysis`.
///
/// Uses continuous sub-voxel scalar fields (masked HU for Vessels/Bone, 3D Gaussian-smoothed
/// signed occupancy for Lung envelope / Airways / Heart / Nodules) so Surface Nets produces
/// silky, stair-step-free organic anatomy even on thin 1.5 mm pulmonary vascular branches.
pub fn extract_anatomy_meshes(vol: &Volume3d, analysis: &AnatomyAnalysis) -> AnatomyMeshSet {
    let ext = vol.extent_mm();
    let world_ext = [ext[0], ext[2], ext[1]];
    let max_dim = world_ext[0].max(world_ext[1]).max(world_ext[2]).max(1.0);
    let world_half = [
        0.5 * world_ext[0] / max_dim,
        0.5 * world_ext[1] / max_dim,
        0.5 * world_ext[2] / max_dim,
    ];

    // Use the exact analysis grid dimensions (already isotropic ~256x256xZ!)
    let gx = analysis.nx;
    let gy = analysis.ny;
    let gz = analysis.nz;
    let stride_xy = (vol.nx / gx.max(1)).max(1);

    // Precompute both average HU (for smooth bone) and MAX-pooled HU (to preserve fine 1.5mm
    // branching pulmonary vessels against -850 HU lung air without partial-volume washout!)
    let g_plane = gx * gy;
    let g_total = g_plane * gz;
    let (hu_avg, hu_max): (Vec<f32>, Vec<f32>) = {
        let slices: Vec<(Vec<f32>, Vec<f32>)> = (0..gz)
            .into_par_iter()
            .map(|z| {
                let mut avg_s = vec![-1000.0f32; g_plane];
                let mut max_s = vec![-1000.0f32; g_plane];
                let z_off = z * vol.ny * vol.nx;
                for y in 0..gy {
                    let y0 = (y * stride_xy).min(vol.ny - 1);
                    let y1 = (y0 + stride_xy - 1).min(vol.ny - 1);
                    for x in 0..gx {
                        let x0 = (x * stride_xy).min(vol.nx - 1);
                        let x1 = (x0 + stride_xy - 1).min(vol.nx - 1);
                        let mut sum = 0.0f32;
                        let mut cnt = 0.0f32;
                        let mut mx = -3000.0f32;
                        for yy in y0..=y1 {
                            let row = z_off + yy * vol.nx;
                            for xx in x0..=x1 {
                                let v = vol.voxels[row + xx] as f32;
                                sum += v;
                                cnt += 1.0;
                                if v > mx {
                                    mx = v;
                                }
                            }
                        }
                        avg_s[y * gx + x] = sum / cnt.max(1.0);
                        max_s[y * gx + x] = mx;
                    }
                }
                (avg_s, max_s)
            })
            .collect();
        let mut a = Vec::with_capacity(g_total);
        let mut m = Vec::with_capacity(g_total);
        for (sa, sm) in slices {
            a.extend_from_slice(&sa);
            m.extend_from_slice(&sm);
        }
        (a, m)
    };

    // Direct 1:1 mask lookup on the analysis grid (no double-striding!)
    let sample_mask = |pred: fn(u8) -> bool| -> Vec<f32> {
        analysis
            .labels
            .par_iter()
            .map(|&l| if pred(l) { 1.0f32 } else { 0.0f32 })
            .collect()
    };

    // Extract all 6 layers in parallel!
    let layer_specs = [
        AnatomyLayer::Lung,
        AnatomyLayer::Vessels,
        AnatomyLayer::Airways,
        AnatomyLayer::Heart,
        AnatomyLayer::Bone,
        AnatomyLayer::Nodules,
    ];

    let midline_world_x = (analysis.midline_norm_x * 2.0 - 1.0) * world_half[0];

    let part_labels = &analysis.part_labels;

    let extracted: Vec<AnatomyLayerMesh> = layer_specs
        .par_iter()
        .map(|&layer| match layer {
            AnatomyLayer::Lung => {
                // Smooth closed pleural envelope (unbroken glassy outer lung lobes!)
                let mut field: Vec<f32> = analysis
                    .lung_envelope
                    .par_iter()
                    .map(|&v| v as f32)
                    .collect();
                blur_3d_separable(&mut field, gx, gy, gz, 2);
                extract_field_mesh(
                    gx,
                    gy,
                    gz,
                    &field,
                    part_labels,
                    0.46,
                    8,
                    0.50,
                    -0.52,
                    world_half,
                    layer as u8,
                    Some(midline_world_x),
                )
            }
            AnatomyLayer::Vessels => {
                // Crisp MAX-pooled HU branching pulmonary vascular tree:
                // preserves delicate 1.5-2mm distal twigs all the way to the periphery!
                let mut mask = sample_mask(|l| l == AnatomyLayer::Vessels as u8);
                let mut field = vec![0.0f32; g_total];
                for i in 0..g_total {
                    if mask[i] > 0.5 {
                        // Continuous sub-voxel score from MAX-pooled HU (-620 .. +150 HU)
                        let hu_score = ((hu_max[i] + 640.0) / 480.0).clamp(0.35, 1.35);
                        field[i] = hu_score;
                    }
                }
                // Single very light blend pass only on the mask to keep thin twigs connected
                blur_3d_separable(&mut mask, gx, gy, gz, 1);
                for i in 0..g_total {
                    if field[i] > 0.0 {
                        field[i] = field[i] * 0.72 + mask[i] * 0.42;
                    } else if mask[i] > 0.35 && hu_max[i] > -580.0 {
                        field[i] = mask[i] * 0.48;
                    }
                }
                extract_field_mesh(
                    gx,
                    gy,
                    gz,
                    &field,
                    part_labels,
                    0.34,
                    2,
                    0.36,
                    -0.38,
                    world_half,
                    layer as u8,
                    Some(midline_world_x),
                )
            }
            AnatomyLayer::Airways => {
                // Smooth trachea + carina + main/lobar bronchi
                let mut field = sample_mask(|l| l == AnatomyLayer::Airways as u8);
                blur_3d_separable(&mut field, gx, gy, gz, 1);
                extract_field_mesh(
                    gx,
                    gy,
                    gz,
                    &field,
                    part_labels,
                    0.38,
                    5,
                    0.48,
                    -0.50,
                    world_half,
                    layer as u8,
                    None,
                )
            }
            AnatomyLayer::Heart => {
                // Smooth mediastinal heart & great vessels (+ upper abdomen organs if in FOV)
                let mut field = sample_mask(|l| l == AnatomyLayer::Heart as u8);
                blur_3d_separable(&mut field, gx, gy, gz, 2);
                extract_field_mesh(
                    gx,
                    gy,
                    gz,
                    &field,
                    part_labels,
                    0.46,
                    8,
                    0.50,
                    -0.52,
                    world_half,
                    layer as u8,
                    None,
                )
            }
            AnatomyLayer::Bone => {
                // Smooth thoracic skeleton (ribs, clavicles, sternum, scapulae, thoracic spine)
                let mut mask = sample_mask(|l| l == AnatomyLayer::Bone as u8);
                blur_3d_separable(&mut mask, gx, gy, gz, 1);
                let mut field = vec![0.0f32; g_total];
                for i in 0..g_total {
                    if mask[i] > 0.08 {
                        let hu_score = ((hu_avg[i] - 120.0) / 380.0).clamp(0.0, 1.5);
                        field[i] = mask[i] * 0.65 + hu_score * 0.45;
                    }
                }
                extract_field_mesh(
                    gx,
                    gy,
                    gz,
                    &field,
                    part_labels,
                    0.42,
                    4,
                    0.46,
                    -0.48,
                    world_half,
                    layer as u8,
                    None,
                )
            }
            AnatomyLayer::Nodules => {
                // Extract nodules directly from detected nodule voxels (plus gentle smooth)
                let mut field = sample_mask(|l| l == AnatomyLayer::Nodules as u8);
                blur_3d_separable(&mut field, gx, gy, gz, 1);
                let mut mesh = extract_field_mesh(
                    gx,
                    gy,
                    gz,
                    &field,
                    part_labels,
                    0.30,
                    4,
                    0.46,
                    -0.48,
                    world_half,
                    layer as u8,
                    Some(midline_world_x),
                );
                // If a tiny 4 mm nodule got smoothed away at stride 2, ensure every detected
                // nodule has a crisp visible smooth icosphere of its true physical diameter!
                if mesh.is_empty() && !analysis.nodules.is_empty() {
                    for (ni, n) in analysis.nodules.iter().enumerate() {
                        let r_world = (n.diameter_mm * 0.5 / max_dim).max(0.012);
                        append_smooth_sphere(
                            &mut mesh,
                            Vec3::from_array(n.world_pos),
                            r_world,
                            if n.world_pos[0] >= 0.0 { 1.0 } else { -1.0 },
                            20 + (ni.min(5) as u8),
                        );
                    }
                }
                mesh
            }
        })
        .collect();

    let mut it = extracted.into_iter();
    let layers = [
        it.next().unwrap_or_default(),
        it.next().unwrap_or_default(),
        it.next().unwrap_or_default(),
        it.next().unwrap_or_default(),
        it.next().unwrap_or_default(),
        it.next().unwrap_or_default(),
    ];

    AnatomyMeshSet { layers, world_half }
}

/// Separable 3D `[0.25, 0.50, 0.25]` binomial blur (fast, zero allocations beyond one scratch buffer).
fn blur_3d_separable(field: &mut [f32], nx: usize, ny: usize, nz: usize, passes: usize) {
    if nx < 3 || ny < 3 || nz < 3 || passes == 0 {
        return;
    }
    let plane = nx * ny;
    let mut tmp = vec![0.0f32; field.len()];
    for _ in 0..passes {
        // X pass
        tmp.par_chunks_mut(plane)
            .enumerate()
            .for_each(|(z, dst_plane)| {
                let src_plane = &field[z * plane..(z + 1) * plane];
                for y in 0..ny {
                    let row = y * nx;
                    dst_plane[row] = 0.75 * src_plane[row] + 0.25 * src_plane[row + 1];
                    for x in 1..nx - 1 {
                        dst_plane[row + x] = 0.25 * src_plane[row + x - 1]
                            + 0.50 * src_plane[row + x]
                            + 0.25 * src_plane[row + x + 1];
                    }
                    dst_plane[row + nx - 1] =
                        0.25 * src_plane[row + nx - 2] + 0.75 * src_plane[row + nx - 1];
                }
            });
        // Y pass
        field
            .par_chunks_mut(plane)
            .enumerate()
            .for_each(|(z, dst_plane)| {
                let src_plane = &tmp[z * plane..(z + 1) * plane];
                for x in 0..nx {
                    dst_plane[x] = 0.75 * src_plane[x] + 0.25 * src_plane[nx + x];
                    for y in 1..ny - 1 {
                        dst_plane[y * nx + x] = 0.25 * src_plane[(y - 1) * nx + x]
                            + 0.50 * src_plane[y * nx + x]
                            + 0.25 * src_plane[(y + 1) * nx + x];
                    }
                    dst_plane[(ny - 1) * nx + x] =
                        0.25 * src_plane[(ny - 2) * nx + x] + 0.75 * src_plane[(ny - 1) * nx + x];
                }
            });
        // Z pass
        tmp.par_chunks_mut(plane)
            .enumerate()
            .for_each(|(z, dst_plane)| {
                let zm = z.saturating_sub(1);
                let zp = (z + 1).min(nz - 1);
                let a = &field[zm * plane..(zm + 1) * plane];
                let b = &field[z * plane..(z + 1) * plane];
                let c = &field[zp * plane..(zp + 1) * plane];
                for i in 0..plane {
                    dst_plane[i] = 0.25 * a[i] + 0.50 * b[i] + 0.25 * c[i];
                }
            });
        field.copy_from_slice(&tmp);
    }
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

/// Fast flat-array Surface Nets extractor operating on a continuous 3D scalar field.
#[allow(clippy::too_many_arguments)]
fn extract_field_mesh(
    nx: usize,
    ny: usize,
    nz: usize,
    field: &[f32],
    part_labels: &[u8],
    iso: f32,
    smooth_iters: u32,
    smooth_lambda: f32,
    smooth_mu: f32,
    world_half: [f32; 3],
    layer_id: u8,
    split_midline_x: Option<f32>,
) -> AnatomyLayerMesh {
    if nx < 3 || ny < 3 || nz < 3 {
        return AnatomyLayerMesh {
            layer: layer_id,
            ..Default::default()
        };
    }

    // Tight active bounding box dramatically speeds up sparse layers (Airways, Nodules, Heart)
    let plane = nx * ny;
    let mut min_x = nx;
    let mut max_x = 0usize;
    let mut min_y = ny;
    let mut max_y = 0usize;
    let mut min_z = nz;
    let mut max_z = 0usize;
    for z in 0..nz {
        let z_off = z * plane;
        for y in 0..ny {
            let row = z_off + y * nx;
            for x in 0..nx {
                if field[row + x] >= iso {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                    min_z = min_z.min(z);
                    max_z = max_z.max(z);
                }
            }
        }
    }
    if min_x > max_x || min_y > max_y || min_z > max_z {
        return AnatomyLayerMesh {
            layer: layer_id,
            ..Default::default()
        };
    }

    let x0 = min_x.saturating_sub(1);
    let y0 = min_y.saturating_sub(1);
    let z0 = min_z.saturating_sub(1);
    let x1 = (max_x + 1).min(nx - 1);
    let y1 = (max_y + 1).min(ny - 1);
    let z1 = (max_z + 1).min(nz - 1);

    let cx = x1 - x0;
    let cy = y1 - y0;
    let cz = z1 - z0;
    if cx == 0 || cy == 0 || cz == 0 {
        return AnatomyLayerMesh {
            layer: layer_id,
            ..Default::default()
        };
    }

    let inv_nx = 1.0 / (nx - 1) as f32;
    let inv_ny = 1.0 / (ny - 1) as f32;
    let inv_nz = 1.0 / (nz - 1) as f32;
    let to_world = |fx: f32, fy: f32, fz: f32| -> Vec3 {
        let mx = fx * inv_nx;
        let my = fy * inv_ny;
        let mz = fz * inv_nz;
        Vec3::new(
            (mx * 2.0 - 1.0) * world_half[0],
            (mz * 2.0 - 1.0) * world_half[1],
            (1.0 - my * 2.0) * world_half[2],
        )
    };

    let cell_plane = cx * cy;
    let mut cell_to_vert = vec![u32::MAX; cell_plane * cz];
    let mut positions: Vec<Vec3> = Vec::with_capacity(8192);

    // Pass 1: Place one vertex per active grid cell at the average of its edge crossings
    for lz in 0..cz {
        let gz = z0 + lz;
        let z_off0 = gz * plane;
        let z_off1 = (gz + 1) * plane;
        let cell_z = lz * cell_plane;
        for ly in 0..cy {
            let gy = y0 + ly;
            let r00 = z_off0 + gy * nx;
            let r10 = z_off0 + (gy + 1) * nx;
            let r01 = z_off1 + gy * nx;
            let r11 = z_off1 + (gy + 1) * nx;
            let cell_row = cell_z + ly * cx;
            for lx in 0..cx {
                let gx = x0 + lx;
                let vals = [
                    field[r00 + gx],
                    field[r00 + gx + 1],
                    field[r10 + gx],
                    field[r10 + gx + 1],
                    field[r01 + gx],
                    field[r01 + gx + 1],
                    field[r11 + gx],
                    field[r11 + gx + 1],
                ];
                let mut mask = 0u8;
                for i in 0..8 {
                    if vals[i] >= iso {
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
                    cell_to_vert[cell_row + lx] = idx;
                }
            }
        }
    }

    if positions.is_empty() {
        return AnatomyLayerMesh {
            layer: layer_id,
            ..Default::default()
        };
    }

    let get_v = |lx: usize, ly: usize, lz: usize| -> u32 {
        cell_to_vert[lz * cell_plane + ly * cx + lx]
    };
    let mut indices: Vec<u32> = Vec::with_capacity(positions.len() * 6);
    let push_quad = |indices: &mut Vec<u32>, q: [u32; 4], flip: bool| {
        if q[0] == u32::MAX || q[1] == u32::MAX || q[2] == u32::MAX || q[3] == u32::MAX {
            return;
        }
        if flip {
            indices.extend_from_slice(&[q[0], q[3], q[2], q[0], q[2], q[1]]);
        } else {
            indices.extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
        }
    };

    // X-axis interior edges
    for lz in 1..cz {
        let gz = z0 + lz;
        for ly in 1..cy {
            let gy = y0 + ly;
            let row = gz * plane + gy * nx;
            for lx in 0..cx {
                let gx = x0 + lx;
                let a = field[row + gx] >= iso;
                let b = field[row + gx + 1] >= iso;
                if a != b {
                    push_quad(
                        &mut indices,
                        [
                            get_v(lx, ly - 1, lz - 1),
                            get_v(lx, ly, lz - 1),
                            get_v(lx, ly, lz),
                            get_v(lx, ly - 1, lz),
                        ],
                        !a,
                    );
                }
            }
        }
    }

    // Y-axis interior edges
    for lz in 1..cz {
        let gz = z0 + lz;
        let z_off = gz * plane;
        for ly in 0..cy {
            let gy = y0 + ly;
            let r0 = z_off + gy * nx;
            let r1 = z_off + (gy + 1) * nx;
            for lx in 1..cx {
                let gx = x0 + lx;
                let a = field[r0 + gx] >= iso;
                let b = field[r1 + gx] >= iso;
                if a != b {
                    push_quad(
                        &mut indices,
                        [
                            get_v(lx - 1, ly, lz - 1),
                            get_v(lx - 1, ly, lz),
                            get_v(lx, ly, lz),
                            get_v(lx, ly, lz - 1),
                        ],
                        !a,
                    );
                }
            }
        }
    }

    // Z-axis interior edges
    for lz in 0..cz {
        let gz = z0 + lz;
        let z_off0 = gz * plane;
        let z_off1 = (gz + 1) * plane;
        for ly in 1..cy {
            let gy = y0 + ly;
            let r0 = z_off0 + gy * nx;
            let r1 = z_off1 + gy * nx;
            for lx in 1..cx {
                let gx = x0 + lx;
                let a = field[r0 + gx] >= iso;
                let b = field[r1 + gx] >= iso;
                if a != b {
                    push_quad(
                        &mut indices,
                        [
                            get_v(lx - 1, ly - 1, lz),
                            get_v(lx, ly - 1, lz),
                            get_v(lx, ly, lz),
                            get_v(lx - 1, ly, lz),
                        ],
                        !a,
                    );
                }
            }
        }
    }

    if indices.is_empty() {
        return AnatomyLayerMesh {
            layer: layer_id,
            ..Default::default()
        };
    }

    // Pass 3: Volume-preserving Taubin smoothing
    if smooth_iters > 0 {
        taubin_smooth_fast(&mut positions, &indices, smooth_iters, smooth_lambda, smooth_mu);
    }

    // Pass 4: Area-weighted smooth outward normals
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let n = (positions[i1] - positions[i0]).cross(positions[i2] - positions[i0]);
        normals[i0] += n;
        normals[i1] += n;
        normals[i2] += n;
    }

    let mut out_pos = Vec::with_capacity(positions.len());
    let mut out_nrm = Vec::with_capacity(positions.len());
    let mut out_side = Vec::with_capacity(positions.len());
    let mut out_parts = Vec::with_capacity(positions.len());
    let has_part_grid = part_labels.len() == nx * ny * nz;
    let plane = nx * ny;
    let inv_hx = if world_half[0] > 1e-6 { 0.5 / world_half[0] } else { 0.0 };
    let inv_hy = if world_half[1] > 1e-6 { 0.5 / world_half[1] } else { 0.0 };
    let inv_hz = if world_half[2] > 1e-6 { 0.5 / world_half[2] } else { 0.0 };

    for (p, n) in positions.iter().zip(normals.iter()) {
        out_pos.push(p.to_array());
        let unit = if n.length_squared() > 1e-12 {
            n.normalize()
        } else {
            Vec3::Y
        };
        out_nrm.push(unit.to_array());
        let side = match split_midline_x {
            Some(mid_x) => {
                if p.x >= mid_x {
                    1.0
                } else {
                    -1.0
                }
            }
            None => 0.0,
        };
        out_side.push(side);
        let pid = if has_part_grid {
            let ux = ((p.x + world_half[0]) * inv_hx).clamp(0.0, 1.0);
            let uz = ((p.y + world_half[1]) * inv_hy).clamp(0.0, 1.0);
            let uy = (1.0 - ((p.z + world_half[2]) * inv_hz)).clamp(0.0, 1.0);
            let ix = ((ux * (nx - 1) as f32).round() as usize).min(nx - 1);
            let iy = ((uy * (ny - 1) as f32).round() as usize).min(ny - 1);
            let iz = ((uz * (nz - 1) as f32).round() as usize).min(nz - 1);
            let direct = part_labels[iz * plane + iy * nx + ix];
            if direct != 0 {
                direct
            } else {
                sample_nearest_part(part_labels, nx, ny, nz, ix, iy, iz)
            }
        } else {
            0
        };
        out_parts.push(pid);
    }

    AnatomyLayerMesh {
        layer: layer_id,
        positions: out_pos,
        normals: out_nrm,
        side_signs: out_side,
        part_ids: out_parts,
        indices,
    }
}

#[inline]
fn sample_nearest_part(
    part_labels: &[u8],
    nx: usize,
    ny: usize,
    nz: usize,
    ix: usize,
    iy: usize,
    iz: usize,
) -> u8 {
    let plane = nx * ny;
    for r in 1..=2isize {
        for dz in -r..=r {
            let z = iz as isize + dz;
            if z < 0 || z >= nz as isize {
                continue;
            }
            let z_off = z as usize * plane;
            for dy in -r..=r {
                let y = iy as isize + dy;
                if y < 0 || y >= ny as isize {
                    continue;
                }
                let y_off = z_off + y as usize * nx;
                for dx in -r..=r {
                    let x = ix as isize + dx;
                    if x < 0 || x >= nx as isize {
                        continue;
                    }
                    let v = part_labels[y_off + x as usize];
                    if v != 0 {
                        return v;
                    }
                }
            }
        }
    }
    0
}

/// Fast volume-preserving Taubin smoothing using CSR adjacency (single allocation, parallelizable).
fn taubin_smooth_fast(
    positions: &mut [Vec3],
    indices: &[u32],
    iterations: u32,
    lambda: f32,
    mu: f32,
) {
    let n = positions.len();
    let mut sum_pos = vec![Vec3::ZERO; n];
    let mut counts = vec![0u32; n];
    let mut scratch = vec![Vec3::ZERO; n];

    // Edge-accumulator Taubin smoothing: avoids building Vec<Vec<u32>> adjacency lists!
    for _ in 0..iterations {
        for &factor in &[lambda, mu] {
            sum_pos.fill(Vec3::ZERO);
            counts.fill(0);
            for tri in indices.chunks_exact(3) {
                let a = tri[0] as usize;
                let b = tri[1] as usize;
                let c = tri[2] as usize;
                let pa = positions[a];
                let pb = positions[b];
                let pc = positions[c];
                sum_pos[a] += pb + pc;
                counts[a] += 2;
                sum_pos[b] += pa + pc;
                counts[b] += 2;
                sum_pos[c] += pa + pb;
                counts[c] += 2;
            }
            for i in 0..n {
                if counts[i] > 0 {
                    let avg = sum_pos[i] / (counts[i] as f32);
                    scratch[i] = positions[i] + (avg - positions[i]) * factor;
                } else {
                    scratch[i] = positions[i];
                }
            }
            positions.copy_from_slice(&scratch);
        }
    }
}

/// Append a smooth UV sphere for small nodules whose sub-voxel mask fell below stride threshold.
fn append_smooth_sphere(
    mesh: &mut AnatomyLayerMesh,
    center: Vec3,
    radius: f32,
    side_sign: f32,
    part_id: u8,
) {
    let stacks = 12usize;
    let slices = 16usize;
    let base = mesh.positions.len() as u32;
    for i in 0..=stacks {
        let phi = std::f32::consts::PI * (i as f32 / stacks as f32);
        let sin_p = phi.sin();
        let cos_p = phi.cos();
        for j in 0..=slices {
            let theta = std::f32::consts::TAU * (j as f32 / slices as f32);
            let n = Vec3::new(sin_p * theta.cos(), cos_p, sin_p * theta.sin());
            let p = center + n * radius;
            mesh.positions.push(p.to_array());
            mesh.normals.push(n.to_array());
            mesh.side_signs.push(side_sign);
            mesh.part_ids.push(part_id);
        }
    }
    let ring = (slices + 1) as u32;
    for i in 0..stacks as u32 {
        for j in 0..slices as u32 {
            let a = base + i * ring + j;
            let b = a + ring;
            let c = b + 1;
            let d = a + 1;
            mesh.indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
}
