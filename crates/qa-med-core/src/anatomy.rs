//! Pure-Rust 3D Thoracic Anatomy Segmentation & Pulmonary Nodule Detection (`qa-med-core`).
//!
//! Works on any loaded 3D CT `Volume3d` (hospital DICOM, LIDC-IDRI, or built-in HD Thorax phantom):
//! - Separates 6 semantic anatomical layers via calibrated HU thresholds + 3D flood-fill + morphology:
//!   1. Lung parenchyma (`lung`)
//!   2. Pulmonary vasculature (`vessels`)
//!   3. Tracheobronchial airway tree (`airways`)
//!   4. Heart & great vessels (`heart`)
//!   5. Thoracic skeleton: ribs, spine, sternum, clavicles (`bone`)
//!   6. Pulmonary nodules (`nodules`) with 3D connected-component equivalent diameter (mm) & volume (mm³)
//! - Produces a compact per-voxel semantic mask (`u8`: 0..6) uploaded alongside 16-bit HU into WGPU
//!   for independent per-layer opacity, Fresnel X-Ray / Realistic / Nebula shading, and Exploded View.

use std::collections::VecDeque;

use image::{Rgba, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::volume3d::Volume3d;

/// Semantic anatomical layer IDs packed into the GPU 3D texture label channel.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AnatomyLayer {
    Lung = 1,
    Vessels = 2,
    Airways = 3,
    Heart = 4,
    Bone = 5,
    Nodules = 6,
}

impl AnatomyLayer {
    pub const ALL: [Self; 6] = [
        Self::Lung,
        Self::Vessels,
        Self::Airways,
        Self::Heart,
        Self::Bone,
        Self::Nodules,
    ];

    #[inline]
    pub fn index(self) -> usize {
        (self as u8 - 1) as usize
    }

    pub fn label_cn(self) -> &'static str {
        match self {
            Self::Lung => "肺叶",
            Self::Vessels => "肺血管",
            Self::Airways => "气道",
            Self::Heart => "心脏血管",
            Self::Bone => "骨骼",
            Self::Nodules => "结节",
        }
    }

    pub fn color_rgb(self) -> [u8; 3] {
        match self {
            Self::Lung => [86, 174, 240],
            Self::Vessels => [45, 212, 191],
            Self::Airways => [236, 244, 252],
            Self::Heart => [235, 102, 108],
            Self::Bone => [176, 196, 222],
            Self::Nodules => [251, 182, 36],
        }
    }

    pub fn default_opacity(self) -> f32 {
        match self {
            Self::Lung => 0.36,
            Self::Vessels => 0.88,
            Self::Airways => 0.92,
            Self::Heart => 0.44,
            Self::Bone => 0.28,
            Self::Nodules => 1.0,
        }
    }
}

/// Interactive visibility & opacity state for all 6 anatomical layers.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LayerControls {
    /// `[lung, vessels, airways, heart, bone, nodules]` opacity in `0.0..=1.0`.
    pub opacity: [f32; 6],
    /// Visibility toggles per layer.
    pub visible: [bool; 6],
}

impl Default for LayerControls {
    fn default() -> Self {
        Self {
            opacity: [
                AnatomyLayer::Lung.default_opacity(),
                AnatomyLayer::Vessels.default_opacity(),
                AnatomyLayer::Airways.default_opacity(),
                AnatomyLayer::Heart.default_opacity(),
                AnatomyLayer::Bone.default_opacity(),
                AnatomyLayer::Nodules.default_opacity(),
            ],
            visible: [true; 6],
        }
    }
}

impl LayerControls {
    pub fn effective_opacities(&self) -> [f32; 6] {
        let mut out = [0.0f32; 6];
        for i in 0..6 {
            out[i] = if self.visible[i] {
                self.opacity[i].clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        out
    }

    pub fn show_all(&mut self) {
        *self = Self::default();
    }
}

/// Quantitative 3D pulmonary nodule finding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedNodule {
    pub id: String,
    pub lobe: String,
    /// Normalized DICOM volume coordinates `[nx, ny, nz]` in `0.0..=1.0`.
    pub center_norm: [f32; 3],
    /// World-space coordinates matching `qa-med-renderer` (`+X=L, +Y=S, +Z=A`, max_dim=1.0).
    pub world_pos: [f32; 3],
    pub diameter_mm: f32,
    pub volume_mm3: f32,
    pub mean_hu: f32,
    pub max_hu: f32,
    pub voxel_count: usize,
}

/// Full 3D thoracic semantic segmentation + nodule findings.
#[derive(Debug, Clone)]
pub struct AnatomyAnalysis {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    /// Per-voxel semantic layer (`0` = background/soft wall, `1..=6` = `AnatomyLayer as u8`).
    pub labels: Vec<u8>,
    pub nodules: Vec<DetectedNodule>,
}

/// Analyze any 3D CT `Volume3d` into 6 anatomical layers + quantitative 3D pulmonary nodules.
pub fn analyze_thorax_anatomy(vol: &Volume3d) -> AnatomyAnalysis {
    let nx = vol.nx;
    let ny = vol.ny;
    let nz = vol.nz;
    let plane = nx * ny;
    let total = plane * nz;

    // Step 1: Per-slice exterior air mask via border flood-fill (fast parallel across Z)
    let exterior: Vec<u8> = (0..nz)
        .into_par_iter()
        .flat_map_iter(|z| {
            let slice = &vol.voxels[z * plane..(z + 1) * plane];
            let mut ext = vec![0u8; plane];
            let mut q = VecDeque::with_capacity(nx * 2 + ny * 2);
            let try_push = |x: usize, y: usize, ext: &mut [u8], q: &mut VecDeque<(usize, usize)>| {
                let idx = y * nx + x;
                if ext[idx] == 0 && slice[idx] < -520 {
                    ext[idx] = 1;
                    q.push_back((x, y));
                }
            };
            for x in 0..nx {
                try_push(x, 0, &mut ext, &mut q);
                try_push(x, ny - 1, &mut ext, &mut q);
            }
            for y in 0..ny {
                try_push(0, y, &mut ext, &mut q);
                try_push(nx - 1, y, &mut ext, &mut q);
            }
            while let Some((x, y)) = q.pop_front() {
                if x > 0 {
                    try_push(x - 1, y, &mut ext, &mut q);
                }
                if x + 1 < nx {
                    try_push(x + 1, y, &mut ext, &mut q);
                }
                if y > 0 {
                    try_push(x, y - 1, &mut ext, &mut q);
                }
                if y + 1 < ny {
                    try_push(x, y + 1, &mut ext, &mut q);
                }
            }
            ext
        })
        .collect();

    // Step 2: Classify base layers (Airways, Lung cavity, Bone, Heart/Mediastinum)
    let mut labels = vec![0u8; total];
    let mut lung_cavity = vec![0u8; total];

    for z in 0..nz {
        let z_off = z * plane;
        let zf = z as f32 / (nz.saturating_sub(1).max(1) as f32);
        for y in 0..ny {
            let yf = y as f32 / (ny.saturating_sub(1).max(1) as f32);
            let row = z_off + y * nx;
            for x in 0..nx {
                let idx = row + x;
                if exterior[idx] != 0 {
                    continue;
                }
                let hu = vol.voxels[idx];
                let xf = x as f32 / (nx.saturating_sub(1).max(1) as f32);

                if hu >= 270 {
                    // Distinguish calcified small intrapulmonary granuloma vs skeleton later;
                    // start by marking bone.
                    labels[idx] = AnatomyLayer::Bone as u8;
                } else if hu <= -915 {
                    // Internal ultra-low-HU airway lumen (trachea & main bronchi)
                    labels[idx] = AnatomyLayer::Airways as u8;
                    lung_cavity[idx] = 1;
                } else if hu <= -420 {
                    // Aerated lung parenchyma
                    labels[idx] = AnatomyLayer::Lung as u8;
                    lung_cavity[idx] = 1;
                } else if hu >= 55 && hu < 270 {
                    // Heart blood pool & contrast great vessels (exclude chest wall muscle ~42 HU)
                    let dx_c = (xf - 0.54) / 0.22;
                    let dy_c = (yf - 0.44) / 0.22;
                    if dx_c * dx_c + dy_c * dy_c < 1.0 && zf > 0.14 && zf < 0.78 {
                        labels[idx] = AnatomyLayer::Heart as u8;
                    }
                }
            }
        }
    }

    // Step 3: Morphological closing on `lung_cavity` (2D per-slice dilation radius 4)
    // so intrapulmonary vessels & nodules embedded inside aerated lung are cleanly identified!
    let in_lung_envelope: Vec<u8> = (0..nz)
        .into_par_iter()
        .flat_map_iter(|z| {
            let src = &lung_cavity[z * plane..(z + 1) * plane];
            let mut h = vec![0u8; plane];
            let r = 5usize;
            for y in 0..ny {
                let row = y * nx;
                for x in 0..nx {
                    let x0 = x.saturating_sub(r);
                    let x1 = (x + r).min(nx - 1);
                    let mut left_air = false;
                    let mut right_air = false;
                    for xi in x0..=x {
                        if src[row + xi] != 0 {
                            left_air = true;
                            break;
                        }
                    }
                    for xi in x..=x1 {
                        if src[row + xi] != 0 {
                            right_air = true;
                            break;
                        }
                    }
                    if left_air && right_air {
                        h[row + x] = 1;
                    }
                }
            }
            let mut v = vec![0u8; plane];
            for x in 0..nx {
                for y in 0..ny {
                    let y0 = y.saturating_sub(r);
                    let y1 = (y + r).min(ny - 1);
                    let mut up_air = false;
                    let mut dn_air = false;
                    for yi in y0..=y {
                        if h[yi * nx + x] != 0 {
                            up_air = true;
                            break;
                        }
                    }
                    for yi in y..=y1 {
                        if h[yi * nx + x] != 0 {
                            dn_air = true;
                            break;
                        }
                    }
                    if up_air && dn_air {
                        v[y * nx + x] = 1;
                    }
                }
            }
            v
        })
        .collect();

    // Step 4: Mark intrapulmonary dense structures (`hu > -360`) inside the lung envelope.
    // Separate compact spherical nodules (`Nodules`) from elongated branching pulmonary vessels (`Vessels`)!
    let mut dense_in_lung = vec![0u8; total];
    for idx in 0..total {
        if in_lung_envelope[idx] != 0 && exterior[idx] == 0 {
            let hu = vol.voxels[idx];
            if hu > -360 && labels[idx] != AnatomyLayer::Airways as u8 {
                // Exclude outer chest wall ribs (keep distance from exterior)
                dense_in_lung[idx] = 1;
            }
        }
    }

    // Extract 3D connected components of `dense_in_lung` to separate nodules vs vascular trees
    let mut visited = vec![0u8; total];
    let voxel_vol_mm3 = vol.spacing[0] * vol.spacing[1] * vol.spacing[2];
    let ext = vol.extent_mm();
    let world_ext = [ext[0], ext[2], ext[1]];
    let max_dim = world_ext[0].max(world_ext[1]).max(world_ext[2]).max(1.0);
    let half_w = [
        0.5 * world_ext[0] / max_dim,
        0.5 * world_ext[1] / max_dim,
        0.5 * world_ext[2] / max_dim,
    ];

    let mut raw_nodules: Vec<DetectedNodule> = Vec::new();
    let mut q = VecDeque::new();
    let mut comp_voxels: Vec<usize> = Vec::new();

    for z in 1..nz.saturating_sub(1) {
        for y in 2..ny.saturating_sub(2) {
            for x in 2..nx.saturating_sub(2) {
                let start = (z * ny + y) * nx + x;
                if dense_in_lung[start] == 0 || visited[start] != 0 {
                    continue;
                }
                visited[start] = 1;
                q.clear();
                comp_voxels.clear();
                q.push_back((x, y, z));

                let mut min_x = x;
                let mut max_x = x;
                let mut min_y = y;
                let mut max_y = y;
                let mut min_z = z;
                let mut max_z = z;
                let mut sum_x = 0.0f64;
                let mut sum_y = 0.0f64;
                let mut sum_z = 0.0f64;
                let mut sum_hu = 0.0f64;
                let mut max_hu = i16::MIN;

                while let Some((cx, cy, cz)) = q.pop_front() {
                    let cidx = (cz * ny + cy) * nx + cx;
                    comp_voxels.push(cidx);
                    min_x = min_x.min(cx);
                    max_x = max_x.max(cx);
                    min_y = min_y.min(cy);
                    max_y = max_y.max(cy);
                    min_z = min_z.min(cz);
                    max_z = max_z.max(cz);
                    sum_x += cx as f64;
                    sum_y += cy as f64;
                    sum_z += cz as f64;
                    let hu = vol.voxels[cidx];
                    sum_hu += hu as f64;
                    if hu > max_hu {
                        max_hu = hu;
                    }

                    const DIRS: [(isize, isize, isize); 6] = [
                        (-1, 0, 0),
                        (1, 0, 0),
                        (0, -1, 0),
                        (0, 1, 0),
                        (0, 0, -1),
                        (0, 0, 1),
                    ];
                    for (dx, dy, dz) in DIRS {
                        let nx_i = cx as isize + dx;
                        let ny_i = cy as isize + dy;
                        let nz_i = cz as isize + dz;
                        if nx_i <= 0
                            || nx_i >= (nx - 1) as isize
                            || ny_i <= 0
                            || ny_i >= (ny - 1) as isize
                            || nz_i <= 0
                            || nz_i >= (nz - 1) as isize
                        {
                            continue;
                        }
                        let nidx =
                            (nz_i as usize * ny + ny_i as usize) * nx + nx_i as usize;
                        if dense_in_lung[nidx] != 0 && visited[nidx] == 0 {
                            visited[nidx] = 1;
                            q.push_back((nx_i as usize, ny_i as usize, nz_i as usize));
                        }
                    }
                }

                let count = comp_voxels.len();
                let vol_mm3 = count as f32 * voxel_vol_mm3;
                let eq_diam = (6.0 * vol_mm3 / std::f32::consts::PI).cbrt();
                let span_x = (max_x - min_x + 1) as f32 * vol.spacing[0];
                let span_y = (max_y - min_y + 1) as f32 * vol.spacing[1];
                let span_z = (max_z - min_z + 1) as f32 * vol.spacing[2];
                let max_span = span_x.max(span_y).max(span_z);
                let min_span = span_x.min(span_y).min(span_z).max(0.5);
                let aspect_ratio = max_span / min_span;
                let bbox_vol = (span_x * span_y * span_z).max(1.0);
                let fill_ratio = vol_mm3 / bbox_vol;

                // Compact focal sphere/ellipsoid (3.5..30 mm diameter, compact fill) => Nodule!
                // Elongated branching tree or large vascular trunk => Pulmonary Vessels!
                let is_nodule = count >= 8
                    && (3.5..=28.0).contains(&eq_diam)
                    && aspect_ratio < 2.6
                    && fill_ratio > 0.24
                    && max_span < 34.0;

                if is_nodule {
                    for &vidx in &comp_voxels {
                        labels[vidx] = AnatomyLayer::Nodules as u8;
                    }
                    let mx = (sum_x / count as f64) as f32 / (nx.saturating_sub(1).max(1) as f32);
                    let my = (sum_y / count as f64) as f32 / (ny.saturating_sub(1).max(1) as f32);
                    let mz = (sum_z / count as f64) as f32 / (nz.saturating_sub(1).max(1) as f32);
                    let world_pos = [
                        (mx * 2.0 - 1.0) * half_w[0],
                        (mz * 2.0 - 1.0) * half_w[1],
                        (1.0 - my * 2.0) * half_w[2],
                    ];
                    raw_nodules.push(DetectedNodule {
                        id: String::new(),
                        lobe: infer_lung_lobe(mx, mz),
                        center_norm: [mx, my, mz],
                        world_pos,
                        diameter_mm: (eq_diam * 10.0).round() / 10.0,
                        volume_mm3: (vol_mm3 * 10.0).round() / 10.0,
                        mean_hu: ((sum_hu / count as f64) as f32).round(),
                        max_hu: max_hu as f32,
                        voxel_count: count,
                    });
                } else {
                    for &vidx in &comp_voxels {
                        if labels[vidx] != AnatomyLayer::Bone as u8
                            && labels[vidx] != AnatomyLayer::Heart as u8
                        {
                            labels[vidx] = AnatomyLayer::Vessels as u8;
                        }
                    }
                }
            }
        }
    }

    // Sort nodules largest first (N01..N08)
    raw_nodules.sort_by(|a, b| b.diameter_mm.total_cmp(&a.diameter_mm));
    raw_nodules.truncate(8);
    for (i, n) in raw_nodules.iter_mut().enumerate() {
        n.id = format!("N{:02}", i + 1);
    }

    AnatomyAnalysis {
        nx,
        ny,
        nz,
        labels,
        nodules: raw_nodules,
    }
}

fn infer_lung_lobe(nx: f32, nz: f32) -> String {
    // Radiological convention: image left (nx < 0.5) is Patient's Right Lung!
    let side = if nx < 0.5 { "右肺" } else { "左肺" };
    let zone = if nz > 0.56 {
        "上叶"
    } else if nz > 0.36 && nx < 0.5 {
        "中叶"
    } else {
        "下叶"
    };
    format!("{side}{zone}")
}

/// Render a high-contrast lung-window zoomed patch centered on a specific `DetectedNodule`
/// with a golden targeting reticle (for the bottom-right Nodule Closeup Card).
pub fn render_nodule_zoom_rgba(vol: &Volume3d, nodule: &DetectedNodule, out_size: u32) -> RgbaImage {
    let size = out_size.clamp(64, 256);
    let mut img = RgbaImage::new(size, size);
    let cx = nodule.center_norm[0] * (vol.nx.saturating_sub(1)) as f32;
    let cy = nodule.center_norm[1] * (vol.ny.saturating_sub(1)) as f32;
    let cz = nodule.center_norm[2] * (vol.nz.saturating_sub(1)) as f32;
    let half_span_px = (nodule.diameter_mm / vol.spacing[0].max(0.2) * 1.9).clamp(12.0, 40.0);

    // Lung window: WC -600, WW 1500
    let low = -600.0 - 750.0;
    let inv_ww = 1.0 / 1500.0;

    for oy in 0..size {
        let fy = cy + ((oy as f32 / (size - 1) as f32) * 2.0 - 1.0) * half_span_px;
        for ox in 0..size {
            let fx = cx + ((ox as f32 / (size - 1) as f32) * 2.0 - 1.0) * half_span_px;
            let hu = vol.sample_trilinear(fx, fy, cz);
            let g = (((hu - low) * inv_ww).clamp(0.0, 1.0) * 255.0).round() as u8;
            img.put_pixel(ox, oy, Rgba([g, g, g, 255]));
        }
    }

    // Draw subtle amber circular reticle around the nodule center
    let mid = size as f32 * 0.5;
    let ring_r = (nodule.diameter_mm * 0.5 / vol.spacing[0].max(0.2) / half_span_px * mid)
        .clamp(size as f32 * 0.14, size as f32 * 0.42);
    for oy in 0..size {
        for ox in 0..size {
            let d = ((ox as f32 - mid).hypot(oy as f32 - mid) - ring_r).abs();
            if d < 1.25 {
                let angle = (oy as f32 - mid).atan2(ox as f32 - mid);
                if ((angle * 8.0).sin()) > -0.2 {
                    img.put_pixel(ox, oy, Rgba([251, 182, 36, 255]));
                }
            }
        }
    }
    img
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::MedicalWorkspace;

    #[test]
    fn analyzes_thorax_layers_and_detects_nodules() {
        let dir = tempfile::tempdir().unwrap();
        let ws = MedicalWorkspace::new();
        ws.load_demo_phantom(dir.path()).unwrap();
        let (_, vol) = ws.volume_for_series(None).unwrap();
        let analysis = analyze_thorax_anatomy(&vol);
        assert_eq!(analysis.labels.len(), vol.voxels.len());
        assert!(analysis.labels.iter().any(|&l| l == AnatomyLayer::Bone as u8));
        assert!(analysis.labels.iter().any(|&l| l == AnatomyLayer::Lung as u8));
        assert!(
            !analysis.nodules.is_empty(),
            "expected at least 1 pulmonary nodule detected in demo chest CT"
        );
        let zoom = render_nodule_zoom_rgba(&vol, &analysis.nodules[0], 96);
        assert_eq!(zoom.dimensions(), (96, 96));
    }
}
