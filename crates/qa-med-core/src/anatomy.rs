//! Pure-Rust 3D Thoracic Anatomy Segmentation & Pulmonary Nodule Detection (`qa-med-core`).
//!
//! Works on ANY loaded 3D CT `Volume3d` (real hospital DICOM such as TCIA `LIDC-IDRI-0068`
//! `512x512x261`, or built-in HD Thorax phantom):
//! - Strips CT scanner table, pillows, and ECG leads via 2D torso morphological opening
//! - Separates 6 semantic anatomical layers:
//!   1. Lung parenchyma & closed pleural envelope (`lung`)
//!   2. Branching pulmonary vascular tree (`vessels`)
//!   3. Leak-proof tracheobronchial airway tree (`airways`)
//!   4. Mediastinal heart & great vessels (`heart`)
//!   5. Thoracic skeleton: ribs, clavicles, sternum, spine, scapulae (`bone`)
//!   6. Pulmonary nodules (`nodules`) with equivalent diameter (mm) & volume (mm³)

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use image::{Rgba, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::volume3d::Volume3d;

/// Semantic anatomical layer IDs (`1..=6`).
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
            Self::Heart => [228, 92, 102],
            Self::Bone => [176, 198, 224],
            Self::Nodules => [251, 182, 36],
        }
    }

    pub fn default_opacity(self) -> f32 {
        match self {
            Self::Lung => 0.42,
            Self::Vessels => 0.94,
            Self::Airways => 0.95,
            Self::Heart => 0.46,
            Self::Bone => 0.30,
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

/// Auto-detected anatomical scan region from DICOM geometry & HU distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyRegion {
    #[default]
    Thorax,
    ThoraxAbdomen,
    Abdomen,
    Head,
    General,
}

impl BodyRegion {
    pub fn label_cn(self) -> &'static str {
        match self {
            Self::Thorax => "胸部 CT",
            Self::ThoraxAbdomen => "胸腹联合 CT",
            Self::Abdomen => "腹部 CT",
            Self::Head => "头颅 CT",
            Self::General => "通用三维 CT",
        }
    }
}

/// Dynamic sub-organ / anatomical part detected inside the current CT scan FOV.
/// Only structures actually present (non-zero voxels) are populated per study.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnatomyPartInfo {
    /// GPU shader slot ID (`1..=63`).
    pub part_id: u8,
    /// Stable programmatic key (e.g. `"lung_ru"`, `"bone_spine"`, `"nodule_0"`, `"ts_liver"`).
    pub key: String,
    /// Parent anatomical group (`肺叶` / `肺血管` / `气道` / `心脏血管` / `骨骼` / `结节`).
    pub group: AnatomyLayer,
    /// Localized Chinese label displayed in the filter tree.
    pub name_cn: String,
    pub voxel_count: usize,
    pub default_opacity: f32,
    pub color_rgb: [u8; 3],
}

/// Full 3D thoracic semantic segmentation + dynamic sub-organ catalog + nodule findings.
#[derive(Debug, Clone)]
pub struct AnatomyAnalysis {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    /// Physical spacing `[dx, dy, dz]` in mm on the analysis grid.
    pub spacing: [f32; 3],
    /// Normalized midline X (`0..1`) separating Right Lung (`< midline_norm_x`) and Left Lung (`>= midline_norm_x`).
    pub midline_norm_x: f32,
    /// Auto-detected anatomical scan region (`胸部 CT` / `胸腹联合 CT` / `腹部 CT` / `头颅 CT`...).
    pub body_region: BodyRegion,
    /// Per-voxel semantic layer (`0` = background/soft wall, `1..=6` = `AnatomyLayer as u8`).
    pub labels: Vec<u8>,
    /// Per-voxel dynamic sub-organ part ID (`0` = uncategorized, `1..=63` = `AnatomyPartInfo::part_id`).
    pub part_labels: Vec<u8>,
    /// Dynamic list of anatomical sub-parts detected within THIS scan's field of view.
    pub parts: Vec<AnatomyPartInfo>,
    /// Smooth closed pleural envelope wrapping both lungs (`0` or `1`).
    pub lung_envelope: Vec<u8>,
    /// Detected focal pulmonary nodules sorted by equivalent diameter descending.
    pub nodules: Vec<DetectedNodule>,
}

#[derive(Copy, Clone, Eq, PartialEq)]
struct AirwayHeapNode {
    hu: i16,
    idx: usize,
}

impl Ord for AirwayHeapNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by HU (lowest air HU expands first)
        other.hu.cmp(&self.hu).then_with(|| self.idx.cmp(&other.idx))
    }
}

impl PartialOrd for AirwayHeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Analyze any 3D CT `Volume3d` into 6 anatomical layers + smooth lung envelope + 3D nodules.
pub fn analyze_thorax_anatomy(vol: &Volume3d) -> AnatomyAnalysis {
    // Work on an ~isotropic grid (`<= 256` in XY) for 4x faster, clean real-CT segmentation
    let stride_xy = if vol.nx >= 420 { 2usize } else { 1usize };
    let nx = (vol.nx + stride_xy - 1) / stride_xy;
    let ny = (vol.ny + stride_xy - 1) / stride_xy;
    let nz = vol.nz;
    let spacing = [
        vol.spacing[0] * stride_xy as f32,
        vol.spacing[1] * stride_xy as f32,
        vol.spacing[2],
    ];
    let plane = nx * ny;
    let total = plane * nz;
    let vox_vol_mm3 = spacing[0] * spacing[1] * spacing[2];

    let (hu_grid, hu_max): (Vec<i16>, Vec<i16>) = if stride_xy == 1 {
        (vol.voxels.clone(), vol.voxels.clone())
    } else {
        let pairs: Vec<(Vec<i16>, Vec<i16>)> = (0..nz)
            .into_par_iter()
            .map(|z| {
                let z_off = z * vol.ny * vol.nx;
                let mut avg_s = vec![-1000i16; plane];
                let mut max_s = vec![-1000i16; plane];
                for y in 0..ny {
                    let y0 = (y * stride_xy).min(vol.ny - 1);
                    let y1 = (y0 + 1).min(vol.ny - 1);
                    for x in 0..nx {
                        let x0 = (x * stride_xy).min(vol.nx - 1);
                        let x1 = (x0 + 1).min(vol.nx - 1);
                        let v00 = vol.voxels[z_off + y0 * vol.nx + x0];
                        let v01 = vol.voxels[z_off + y0 * vol.nx + x1];
                        let v10 = vol.voxels[z_off + y1 * vol.nx + x0];
                        let v11 = vol.voxels[z_off + y1 * vol.nx + x1];
                        avg_s[y * nx + x] = ((v00 as i32 + v01 as i32 + v10 as i32 + v11 as i32) / 4) as i16;
                        max_s[y * nx + x] = v00.max(v01).max(v10).max(v11);
                    }
                }
                (avg_s, max_s)
            })
            .collect();
        let mut a = Vec::with_capacity(total);
        let mut m = Vec::with_capacity(total);
        for (sa, sm) in pairs {
            a.extend_from_slice(&sa);
            m.extend_from_slice(&sm);
        }
        (a, m)
    };

    // ── Step 1: Patient Body Mask (strip CT scanner bed/table, pillow & FOV border) ──
    let body_mask: Vec<u8> = (0..nz)
        .into_par_iter()
        .flat_map_iter(|z| compute_patient_body_slice(&hu_grid[z * plane..(z + 1) * plane], nx, ny))
        .collect();

    // ── Step 2: Internal Aerated Lung Mask (largest 3D air cavities inside patient torso) ──
    let mut cand_air = vec![0u8; total];
    for i in 0..total {
        if body_mask[i] != 0 {
            let hu = hu_grid[i];
            if hu <= -340 && hu >= -1050 {
                cand_air[i] = 1;
            }
        }
    }

    let (mut lung_air, lung_vol_mm3) = keep_lung_components(&cand_air, nx, ny, nz, vox_vol_mm3);

    // Restrict `lung_air` to the true thoracic Z span (where per-slice lung air area >= 1500 mm²)
    // so full-body Head-to-Pelvis CTs never include nasal sinuses (connected via pharynx/trachea)
    // or upper abdominal bowel gas in lung/nodule masks!
    let slice_vox_area_mm2 = spacing[0] * spacing[1];
    let min_thorax_slice_vox = ((1500.0 / slice_vox_area_mm2.max(0.25)).round() as usize).max(60);
    let mut best_run = (0usize, 0usize);
    let mut cur_start: Option<usize> = None;
    for z in 0..nz {
        let s = &lung_air[z * plane..(z + 1) * plane];
        let cnt = s.iter().filter(|&&v| v != 0).count();
        if cnt >= min_thorax_slice_vox {
            if cur_start.is_none() {
                cur_start = Some(z);
            }
            let st = cur_start.unwrap();
            if z + 1 - st > best_run.1 - best_run.0 {
                best_run = (st, z + 1);
            }
        } else {
            cur_start = None;
        }
    }
    if best_run.1 > best_run.0 + 6 {
        let keep_lo = best_run.0.saturating_sub(3);
        let keep_hi = (best_run.1 + 4).min(nz);
        for z in 0..nz {
            if z < keep_lo || z >= keep_hi {
                lung_air[z * plane..(z + 1) * plane].fill(0);
            }
        }
    }

    // ── Step 3: Smooth Closed Lung Envelope (radius 2 keeps left & right lobes cleanly separated!) ──
    let mut lung_envelope: Vec<u8> = (0..nz)
        .into_par_iter()
        .flat_map_iter(|z| {
            let s = &lung_air[z * plane..(z + 1) * plane];
            let b = &body_mask[z * plane..(z + 1) * plane];
            let h = &hu_grid[z * plane..(z + 1) * plane];
            close_and_fill_lung_slice(s, b, h, nx, ny, 2)
        })
        .collect();

    // ── Step 4: Leak-Proof Trachea & Main/Lobar Bronchi (`Airways`) ──
    let airways = segment_tracheobronchial_tree(
        &hu_grid,
        &body_mask,
        &lung_air,
        nx,
        ny,
        nz,
        vox_vol_mm3,
        lung_vol_mm3,
    );

    // Clear extrapulmonary trachea from `lung_envelope`, plus enforce a clean 2-voxel anterior
    // mediastinal midline septum so left & right lungs / vascular trees never fuse across X=mid
    // (eliminates any artificial cross-midline bridge in both X-Ray and Exploded View!)
    let mut lung_z_min = nz;
    let mut lung_z_max = 0usize;
    let mut lung_x_min = nx;
    let mut lung_x_max = 0usize;
    let mut lung_y_min = ny;
    let mut lung_y_max = 0usize;
    for z in 0..nz {
        let z_off = z * plane;
        for y in 0..ny {
            let row = z_off + y * nx;
            for x in 0..nx {
                if lung_envelope[row + x] != 0 {
                    if airways[row + x] != 0 && z > (nz as f32 * 0.68) as usize {
                        lung_envelope[row + x] = 0;
                        continue;
                    }
                    lung_z_min = lung_z_min.min(z);
                    lung_z_max = lung_z_max.max(z);
                    lung_x_min = lung_x_min.min(x);
                    lung_x_max = lung_x_max.max(x);
                    lung_y_min = lung_y_min.min(y);
                    lung_y_max = lung_y_max.max(y);
                }
            }
        }
    }
    let mut midline_norm_x = 0.5f32;
    if lung_x_max > lung_x_min {
        let sep_x = (lung_x_min + lung_x_max) / 2;
        midline_norm_x = sep_x as f32 / (nx.saturating_sub(1).max(1) as f32);
        for z in 0..nz {
            let z_off = z * plane;
            for y in 0..ny {
                let row = z_off + y * nx;
                for dx in 0..=2usize {
                    if sep_x >= dx {
                        lung_envelope[row + sep_x - dx] = 0;
                    }
                    if sep_x + dx < nx {
                        lung_envelope[row + sep_x + dx] = 0;
                    }
                }
            }
        }
    }

    // Erode `lung_envelope` inward by 2 voxels in XY + 1 slice in Z for pure intrapulmonary vessels
    // (eliminates both rib/chest-wall bleed AND bottom diaphragm-dome flat caps!),
    // while keeping 1-voxel XY erosion for nodules so subpleural nodules remain intact.
    let inner_lung_1: Vec<u8> = (0..nz)
        .into_par_iter()
        .flat_map_iter(|z| erode_2d(&lung_envelope[z * plane..(z + 1) * plane], nx, ny, 1))
        .collect();
    let inner_lung_2_xy: Vec<u8> = (0..nz)
        .into_par_iter()
        .flat_map_iter(|z| erode_2d(&inner_lung_1[z * plane..(z + 1) * plane], nx, ny, 1))
        .collect();
    let inner_lung_2: Vec<u8> = (0..nz)
        .into_par_iter()
        .flat_map_iter(|z| {
            let mut slice = vec![0u8; plane];
            if z > 1 && z + 2 < nz {
                let pm2 = &inner_lung_2_xy[(z - 2) * plane..(z - 1) * plane];
                let pm1 = &inner_lung_2_xy[(z - 1) * plane..z * plane];
                let p0 = &inner_lung_2_xy[z * plane..(z + 1) * plane];
                let pp1 = &inner_lung_2_xy[(z + 1) * plane..(z + 2) * plane];
                for i in 0..plane {
                    if p0[i] != 0 && pm1[i] != 0 && pm2[i] != 0 && pp1[i] != 0 {
                        slice[i] = 1;
                    }
                }
            }
            slice
        })
        .collect();

    // ── Step 5: Assemble Base Labels (Lung, Airways, Bone, Heart) ──
    let mut labels = vec![0u8; total];

    for i in 0..total {
        if lung_envelope[i] != 0 {
            labels[i] = AnatomyLayer::Lung as u8;
        }
        if airways[i] != 0 {
            labels[i] = AnatomyLayer::Airways as u8;
        }
    }

    // Thoracic skeleton (`body_mask == 1`, CT table already stripped, `hu >= 230`, remove small abdominal crumbs)
    let mut raw_bone = vec![0u8; total];
    for i in 0..total {
        if body_mask[i] != 0 && hu_grid[i] >= 230 && inner_lung_2[i] == 0 {
            raw_bone[i] = 1;
        }
    }
    let clean_bone = filter_components_min_vol(&raw_bone, nx, ny, nz, vox_vol_mm3, 450.0);
    for i in 0..total {
        if clean_bone[i] != 0 && labels[i] != AnatomyLayer::Airways as u8 {
            labels[i] = AnatomyLayer::Bone as u8;
        }
    }

    // Organic Mediastinal Heart & Great Vessels bounded by an anatomical 3D cardiac ellipsoid
    // (no hard rectangular box cuts; follows the natural left-leaning cardiac silhouette!)
    if lung_x_max > lung_x_min && lung_y_max > lung_y_min && lung_z_max > lung_z_min {
        let mid_x = 0.5 * (lung_x_min + lung_x_max) as f32;
        let lung_w = (lung_x_max - lung_x_min) as f32;
        let lung_d = (lung_y_max - lung_y_min) as f32;
        let lung_h = (lung_z_max - lung_z_min) as f32;

        // Cardiac center shifted toward patient's left (+X), anterior mediastinum, lower-mid chest
        let cx = mid_x + 0.06 * lung_w;
        let cy = lung_y_min as f32 + 0.37 * lung_d;
        let cz = lung_z_min as f32 + 0.32 * lung_h;
        let rx = (0.26 * lung_w).max(6.0);
        let ry = (0.28 * lung_d).max(6.0);
        let rz = (0.31 * lung_h).max(6.0);

        let mut raw_heart = vec![0u8; total];
        for z in lung_z_min..=lung_z_max {
            let z_off = z * plane;
            let dz = (z as f32 - cz) / rz;
            if dz * dz > 1.0 {
                continue;
            }
            for y in lung_y_min..=lung_y_max {
                let dy = (y as f32 - cy) / ry;
                if dy * dy + dz * dz > 1.0 {
                    continue;
                }
                let row = z_off + y * nx;
                for x in lung_x_min..=lung_x_max {
                    let dx = (x as f32 - cx) / rx;
                    // Right hemidiaphragm sits slightly higher than left apex; gently curve floor
                    let floor_bias = if (x as f32) < mid_x { 0.08 * lung_h } else { 0.0 };
                    let dz_adj = (z as f32 - (cz + floor_bias * 0.5)) / (rz - floor_bias * 0.5).max(4.0);
                    if dx * dx + dy * dy + dz_adj * dz_adj > 1.0 {
                        continue;
                    }
                    let idx = row + x;
                    if body_mask[idx] == 0
                        || lung_envelope[idx] != 0
                        || airways[idx] != 0
                        || clean_bone[idx] != 0
                    {
                        continue;
                    }
                    let hu = hu_grid[idx];
                    if (25..295).contains(&hu) {
                        raw_heart[idx] = 1;
                    }
                }
            }
        }
        let clean_heart = keep_largest_component(&raw_heart, nx, ny, nz);
        for i in 0..total {
            if clean_heart[i] != 0 {
                labels[i] = AnatomyLayer::Heart as u8;
            }
        }
    }

    // Also build a slightly wider closed lung mask (`r=3`) ONLY for subpleural nodule search,
    // excluding the very bottom 2 diaphragmatic-sulcus slices so diaphragm domes never cause false positives!
    let nodule_lung_env: Vec<u8> = (0..nz)
        .into_par_iter()
        .flat_map_iter(|z| {
            if z <= lung_z_min + 2 || z >= lung_z_max {
                return vec![0u8; plane];
            }
            let s = &lung_air[z * plane..(z + 1) * plane];
            let b = &body_mask[z * plane..(z + 1) * plane];
            let h = &hu_grid[z * plane..(z + 1) * plane];
            let closed = close_and_fill_lung_slice(s, b, h, nx, ny, 3);
            erode_2d(&closed, nx, ny, 1)
        })
        .collect();

    // ── Step 6: Lush Branching Pulmonary Vascular Tree & 3D Pulmonary Nodule Detection ──
    // Using MAX-pooled HU preserves thin 1.5mm distal pulmonary arteries/veins against -850 HU air!
    let mut dense_vessels = vec![0u8; total];
    let mut dense_nodule_cand = vec![0u8; total];
    for i in 0..total {
        if airways[i] != 0 || clean_bone[i] != 0 {
            continue;
        }
        let h_max = hu_max[i];
        let h_avg = hu_grid[i];
        if inner_lung_2[i] != 0 && h_max > -565 {
            dense_vessels[i] = 1;
        }
        if nodule_lung_env[i] != 0 && h_avg > -300 {
            dense_nodule_cand[i] = 1;
        }
    }

    let ext = vol.extent_mm();
    let world_ext = [ext[0], ext[2], ext[1]];
    let max_dim = world_ext[0].max(world_ext[1]).max(world_ext[2]).max(1.0);
    let half_w = [
        0.5 * world_ext[0] / max_dim,
        0.5 * world_ext[1] / max_dim,
        0.5 * world_ext[2] / max_dim,
    ];

    let mut nodules = detect_pulmonary_nodules(
        &hu_grid,
        &dense_nodule_cand,
        &mut labels,
        nx,
        ny,
        nz,
        spacing,
        vox_vol_mm3,
        half_w,
        [lung_x_min, lung_x_max, lung_y_min, lung_y_max, lung_z_min, lung_z_max],
    );

    // Filter pulmonary vascular tree: keep branching trees >= 30 mm³ (preserves lush distal twigs!)
    let clean_vessels = filter_components_min_vol(&dense_vessels, nx, ny, nz, vox_vol_mm3, 30.0);
    for i in 0..total {
        if clean_vessels[i] != 0
            && labels[i] != AnatomyLayer::Nodules as u8
            && labels[i] != AnatomyLayer::Airways as u8
            && labels[i] != AnatomyLayer::Bone as u8
            && labels[i] != AnatomyLayer::Heart as u8
        {
            labels[i] = AnatomyLayer::Vessels as u8;
        }
    }

    nodules.sort_by(|a, b| b.diameter_mm.total_cmp(&a.diameter_mm));
    nodules.truncate(6);
    for (i, n) in nodules.iter_mut().enumerate() {
        n.id = format!("N{:02}", i + 1);
    }

    let (body_region, part_labels, parts) = build_dynamic_parts(
        &hu_grid,
        &mut labels,
        &lung_envelope,
        &nodules,
        nx,
        ny,
        nz,
        spacing,
        midline_norm_x,
        [lung_x_min, lung_x_max, lung_y_min, lung_y_max, lung_z_min, lung_z_max],
    );

    AnatomyAnalysis {
        nx,
        ny,
        nz,
        spacing,
        midline_norm_x,
        body_region,
        labels,
        part_labels,
        parts,
        lung_envelope,
        nodules,
    }
}

/// Auto-detect scan region and dynamically partition present voxels into fine-grained
/// anatomical sub-organs (`1..=63`) so only organs genuinely present in THIS CT's FOV appear.
#[allow(clippy::too_many_arguments)]
fn build_dynamic_parts(
    hu_grid: &[i16],
    labels: &mut [u8],
    lung_envelope: &[u8],
    nodules: &[DetectedNodule],
    nx: usize,
    ny: usize,
    nz: usize,
    spacing: [f32; 3],
    midline_norm_x: f32,
    lung_bbox: [usize; 6],
) -> (BodyRegion, Vec<u8>, Vec<AnatomyPartInfo>) {
    let plane = nx * ny;
    let total = plane * nz;
    let mut part_labels = vec![0u8; total];

    let [lx_min, lx_max, ly_min, ly_max, lz_min, lz_max] = lung_bbox;
    let lung_vox = lung_envelope.iter().filter(|&&v| v != 0).count();
    let vox_vol_mm3 = spacing[0] * spacing[1] * spacing[2];
    let lung_vol_ml = (lung_vox as f32 * vox_vol_mm3) / 1000.0;
    let z_span_mm = nz as f32 * spacing[2];
    let sub_diaph_mm = lz_min as f32 * spacing[2];

    let body_region = if lung_vol_ml >= 450.0 {
        if sub_diaph_mm >= 65.0 || z_span_mm >= 440.0 {
            BodyRegion::ThoraxAbdomen
        } else {
            BodyRegion::Thorax
        }
    } else if z_span_mm <= 240.0 {
        BodyRegion::Head
    } else {
        BodyRegion::Abdomen
    };

    // Fixed semantic part slots (`1..=25`) — only slots with non-zero voxels get exported!
    const P_LUNG_RU: u8 = 1;
    const P_LUNG_RM: u8 = 2;
    const P_LUNG_RL: u8 = 3;
    const P_LUNG_LU: u8 = 4;
    const P_LUNG_LL: u8 = 5;
    const P_VESSEL_R: u8 = 6;
    const P_VESSEL_L: u8 = 7;
    const P_AIRWAY_TRACHEA: u8 = 8;
    const P_AIRWAY_BRONCHI: u8 = 9;
    const P_HEART_CORE: u8 = 10;
    const P_HEART_AORTA: u8 = 11;
    const P_ORGAN_LIVER: u8 = 12;
    const P_ORGAN_SPLEEN: u8 = 13;
    const P_BONE_SPINE: u8 = 14;
    const P_BONE_STERNUM: u8 = 15;
    const P_BONE_RIBS_R: u8 = 16;
    const P_BONE_RIBS_L: u8 = 17;
    const P_BONE_SHOULDER: u8 = 18;
    const P_NODULE_BASE: u8 = 20; // 20..=25 for up to 6 nodules

    let mid_x = (midline_norm_x * nx as f32).clamp(1.0, (nx.saturating_sub(1)) as f32);
    let lz_span = (lz_max.saturating_sub(lz_min)).max(1) as f32;
    let ly_span = (ly_max.saturating_sub(ly_min)).max(1) as f32;
    let lx_span = (lx_max.saturating_sub(lx_min)).max(1) as f32;
    let carina_z = lz_min as f32 + lz_span * 0.62;

    // Detect optional upper-abdomen solid organs (liver/spleen) only when scan extends below lungs
    let check_upper_abdomen = lung_vol_ml >= 450.0 && lz_min >= 8 && sub_diaph_mm >= 30.0;

    let mut counts = [0usize; 64];

    for z in 0..nz {
        let z_off = z * plane;
        let z_lung_frac = ((z as f32 - lz_min as f32) / lz_span).clamp(0.0, 1.0);
        for y in 0..ny {
            let y_off = z_off + y * nx;
            let y_lung_frac = ((y as f32 - ly_min as f32) / ly_span).clamp(0.0, 1.0);
            let y_norm = y as f32 / ny.max(1) as f32;
            for x in 0..nx {
                let idx = y_off + x;
                let lbl = labels[idx];
                let xf = x as f32;
                let is_left = xf >= mid_x;

                let pid = match lbl {
                    1 => {
                        // Lung parenchyma -> 5 anatomical lobes
                        if !is_left {
                            if z_lung_frac >= 0.56 {
                                P_LUNG_RU
                            } else if z_lung_frac >= 0.30 && y_lung_frac <= 0.56 {
                                P_LUNG_RM
                            } else {
                                P_LUNG_RL
                            }
                        } else if z_lung_frac >= 0.48 || (z_lung_frac >= 0.34 && y_lung_frac <= 0.48) {
                            P_LUNG_LU
                        } else {
                            P_LUNG_LL
                        }
                    }
                    2 => {
                        if is_left { P_VESSEL_L } else { P_VESSEL_R }
                    }
                    3 => {
                        if z as f32 >= carina_z && (xf - mid_x).abs() <= lx_span * 0.14 {
                            P_AIRWAY_TRACHEA
                        } else {
                            P_AIRWAY_BRONCHI
                        }
                    }
                    4 => {
                        // Mediastinum: anterior-inferior heart vs posterior/superior aorta & great vessels
                        if z_lung_frac <= 0.56 && y_norm <= 0.56 {
                            P_HEART_CORE
                        } else {
                            P_HEART_AORTA
                        }
                    }
                    5 => {
                        // Thoracic skeleton: spine (posterior midline), sternum (anterior midline),
                        // shoulder girdle (upper superior lateral), left/right ribs
                        let dx_mid = (xf - mid_x).abs();
                        if y_norm >= 0.58 && dx_mid <= lx_span * 0.20 {
                            P_BONE_SPINE
                        } else if y_norm <= 0.34 && dx_mid <= lx_span * 0.15 {
                            P_BONE_STERNUM
                        } else if z_lung_frac >= 0.78 && dx_mid >= lx_span * 0.18 {
                            P_BONE_SHOULDER
                        } else if is_left {
                            P_BONE_RIBS_L
                        } else {
                            P_BONE_RIBS_R
                        }
                    }
                    6 => {
                        // Assign nodule voxel to closest detected nodule center (N01..N06)
                        if nodules.is_empty() {
                            P_NODULE_BASE
                        } else {
                            let nx_f = xf / nx.max(1) as f32;
                            let ny_f = y as f32 / ny.max(1) as f32;
                            let nz_f = z as f32 / nz.max(1) as f32;
                            let mut best_i = 0usize;
                            let mut best_d2 = f32::MAX;
                            for (ni, n) in nodules.iter().enumerate() {
                                let dx = nx_f - n.center_norm[0];
                                let dy = ny_f - n.center_norm[1];
                                let dz = nz_f - n.center_norm[2];
                                let d2 = dx * dx + dy * dy + dz * dz;
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best_i = ni;
                                }
                            }
                            P_NODULE_BASE + (best_i.min(5) as u8)
                        }
                    }
                    0 if check_upper_abdomen && z < lz_min => {
                        // Upper abdominal parenchymal organs within scan FOV (liver on right, spleen on left)
                        // using smooth anatomical ellipsoidal envelopes (never hard box cuts!)
                        let hu = hu_grid[idx];
                        if (25..=115).contains(&hu) {
                            let dz_norm = (lz_min.saturating_sub(z) as f32) / (lz_min.max(1) as f32);
                            let lx_half = (lx_span * 0.5).max(1.0);
                            if !is_left {
                                // Right upper quadrant liver dome
                                let ex = (xf - (mid_x - lx_half * 0.52)) / (lx_half * 0.44);
                                let ey = (y_norm - 0.48) / 0.22;
                                let ez = (dz_norm - 0.45) / 0.48;
                                if ex * ex + ey * ey + ez * ez <= 1.0 {
                                    labels[idx] = AnatomyLayer::Heart as u8;
                                    P_ORGAN_LIVER
                                } else {
                                    0
                                }
                            } else {
                                // Left upper posterior quadrant spleen
                                let ex = (xf - (mid_x + lx_half * 0.58)) / (lx_half * 0.28);
                                let ey = (y_norm - 0.58) / 0.16;
                                let ez = (dz_norm - 0.42) / 0.36;
                                if ex * ex + ey * ey + ez * ez <= 1.0 {
                                    labels[idx] = AnatomyLayer::Heart as u8;
                                    P_ORGAN_SPLEEN
                                } else {
                                    0
                                }
                            }
                        } else {
                            0
                        }
                    }
                    _ => 0,
                };

                // Also tag lung envelope boundary voxels so smooth glass lung mesh picks lobe part_ids!
                let final_pid = if pid != 0 {
                    pid
                } else if lung_envelope[idx] != 0 {
                    if !is_left {
                        if z_lung_frac >= 0.56 {
                            P_LUNG_RU
                        } else if z_lung_frac >= 0.30 && y_lung_frac <= 0.56 {
                            P_LUNG_RM
                        } else {
                            P_LUNG_RL
                        }
                    } else if z_lung_frac >= 0.48 || (z_lung_frac >= 0.34 && y_lung_frac <= 0.48) {
                        P_LUNG_LU
                    } else {
                        P_LUNG_LL
                    }
                } else {
                    0
                };

                if final_pid != 0 {
                    part_labels[idx] = final_pid;
                    counts[final_pid as usize] += 1;
                }
            }
        }
    }

    let catalog: &[(u8, &str, AnatomyLayer, &str, [u8; 3])] = &[
        (P_LUNG_RU, "lung_ru", AnatomyLayer::Lung, "右肺上叶", [117, 201, 238]),
        (P_LUNG_RM, "lung_rm", AnatomyLayer::Lung, "右肺中叶", [102, 186, 232]),
        (P_LUNG_RL, "lung_rl", AnatomyLayer::Lung, "右肺下叶", [86, 174, 240]),
        (P_LUNG_LU, "lung_lu", AnatomyLayer::Lung, "左肺上叶", [130, 210, 244]),
        (P_LUNG_LL, "lung_ll", AnatomyLayer::Lung, "左肺下叶", [96, 182, 236]),
        (P_VESSEL_R, "vessel_r", AnatomyLayer::Vessels, "右肺血管树", [236, 82, 104]),
        (P_VESSEL_L, "vessel_l", AnatomyLayer::Vessels, "左肺血管树", [244, 102, 122]),
        (P_AIRWAY_TRACHEA, "airway_trachea", AnatomyLayer::Airways, "气管与隆突", [242, 236, 226]),
        (P_AIRWAY_BRONCHI, "airway_bronchi", AnatomyLayer::Airways, "支气管树", [224, 232, 242]),
        (P_HEART_CORE, "heart_core", AnatomyLayer::Heart, "心脏轮廓", [214, 88, 114]),
        (P_HEART_AORTA, "heart_aorta", AnatomyLayer::Heart, "主动脉与纵隔大血管", [186, 82, 140]),
        (P_ORGAN_LIVER, "organ_liver", AnatomyLayer::Heart, "肝脏（扫描范围）", [198, 142, 214]),
        (P_ORGAN_SPLEEN, "organ_spleen", AnatomyLayer::Heart, "脾脏（扫描范围）", [176, 124, 206]),
        (P_BONE_SPINE, "bone_spine", AnatomyLayer::Bone, "脊柱椎体", [168, 186, 210]),
        (P_BONE_STERNUM, "bone_sternum", AnatomyLayer::Bone, "胸骨", [156, 176, 202]),
        (P_BONE_RIBS_R, "bone_ribs_r", AnatomyLayer::Bone, "右侧肋骨", [148, 168, 194]),
        (P_BONE_RIBS_L, "bone_ribs_l", AnatomyLayer::Bone, "左侧肋骨", [148, 168, 194]),
        (P_BONE_SHOULDER, "bone_shoulder", AnatomyLayer::Bone, "锁骨与肩胛带", [160, 178, 204]),
    ];

    let mut parts = Vec::new();
    for &(pid, key, group, name_cn, color_rgb) in catalog {
        let vc = counts[pid as usize];
        let min_vox = if pid == P_ORGAN_LIVER || pid == P_ORGAN_SPLEEN {
            400
        } else {
            24
        };
        if vc >= min_vox {
            parts.push(AnatomyPartInfo {
                part_id: pid,
                key: key.to_string(),
                group,
                name_cn: name_cn.to_string(),
                voxel_count: vc,
                default_opacity: if pid == P_ORGAN_LIVER || pid == P_ORGAN_SPLEEN {
                    0.0
                } else {
                    group.default_opacity()
                },
                color_rgb,
            });
        }
    }

    for (ni, n) in nodules.iter().enumerate() {
        let pid = P_NODULE_BASE + (ni.min(5) as u8);
        let vc = counts[pid as usize].max(n.voxel_count);
        if vc > 0 {
            parts.push(AnatomyPartInfo {
                part_id: pid,
                key: format!("nodule_{ni}"),
                group: AnatomyLayer::Nodules,
                name_cn: format!("{} {}", n.id, n.lobe),
                voxel_count: vc,
                default_opacity: 1.0,
                color_rgb: [16, 225, 152],
            });
        }
    }

    (body_region, part_labels, parts)
}

/// Per-slice patient torso mask: border flood-fill exterior air, erode 3px to sever any thin
/// contact with the CT scanner table, keep the largest torso component, and dilate back.
fn compute_patient_body_slice(slice: &[i16], nx: usize, ny: usize) -> Vec<u8> {
    let plane = nx * ny;
    let mut ext = vec![0u8; plane];
    let mut q = VecDeque::with_capacity(nx * 2 + ny * 2);
    let try_push = |x: usize, y: usize, ext: &mut [u8], q: &mut VecDeque<(usize, usize)>| {
        let idx = y * nx + x;
        if ext[idx] == 0 && slice[idx] < -420 {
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

    let mut interior = vec![0u8; plane];
    for i in 0..plane {
        if ext[i] == 0 && slice[i] > -1150 {
            interior[i] = 1;
        }
    }

    // Erode by 3px to completely detach CT scanner table, pillow, and ECG leads
    let eroded = erode_2d(&interior, nx, ny, 3);
    // Keep only the single largest 2D component (the patient's torso)
    let mut visited = vec![0u8; plane];
    let mut best_comp: Vec<usize> = Vec::new();
    let mut comp: Vec<usize> = Vec::new();
    for y in 0..ny {
        for x in 0..nx {
            let start = y * nx + x;
            if eroded[start] == 0 || visited[start] != 0 {
                continue;
            }
            visited[start] = 1;
            comp.clear();
            q.clear();
            q.push_back((x, y));
            while let Some((cx, cy)) = q.pop_front() {
                let cidx = cy * nx + cx;
                comp.push(cidx);
                if cx > 0 && eroded[cidx - 1] != 0 && visited[cidx - 1] == 0 {
                    visited[cidx - 1] = 1;
                    q.push_back((cx - 1, cy));
                }
                if cx + 1 < nx && eroded[cidx + 1] != 0 && visited[cidx + 1] == 0 {
                    visited[cidx + 1] = 1;
                    q.push_back((cx + 1, cy));
                }
                if cy > 0 && eroded[cidx - nx] != 0 && visited[cidx - nx] == 0 {
                    visited[cidx - nx] = 1;
                    q.push_back((cx, cy - 1));
                }
                if cy + 1 < ny && eroded[cidx + nx] != 0 && visited[cidx + nx] == 0 {
                    visited[cidx + nx] = 1;
                    q.push_back((cx, cy + 1));
                }
            }
            if comp.len() > best_comp.len() {
                std::mem::swap(&mut best_comp, &mut comp);
            }
        }
    }

    if best_comp.len() < 120 {
        return interior;
    }
    let mut torso = vec![0u8; plane];
    for &idx in &best_comp {
        torso[idx] = 1;
    }
    let dilated = dilate_2d(&torso, nx, ny, 4);
    let mut out = vec![0u8; plane];
    for i in 0..plane {
        if dilated[i] != 0 && interior[i] != 0 {
            out[i] = 1;
        }
    }
    out
}

/// Keep the primary lung air connected components (1 joined or 2 bilateral lungs), stripping tiny bowel/noise air.
fn keep_lung_components(
    cand: &[u8],
    nx: usize,
    ny: usize,
    nz: usize,
    vox_vol_mm3: f32,
) -> (Vec<u8>, f32) {
    let total = nx * ny * nz;
    let mut visited = vec![0u8; total];
    let mut q = VecDeque::new();
    let mut comps: Vec<(usize, Vec<usize>)> = Vec::new();

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let start = (z * ny + y) * nx + x;
                if cand[start] == 0 || visited[start] != 0 {
                    continue;
                }
                visited[start] = 1;
                let mut voxels = Vec::new();
                q.clear();
                q.push_back((x, y, z));
                while let Some((cx, cy, cz)) = q.pop_front() {
                    let cidx = (cz * ny + cy) * nx + cx;
                    voxels.push(cidx);
                    for_each_6_neighbor(cx, cy, cz, nx, ny, nz, |nx_u, ny_u, nz_u| {
                        let nidx = (nz_u * ny + ny_u) * nx + nx_u;
                        if cand[nidx] != 0 && visited[nidx] == 0 {
                            visited[nidx] = 1;
                            q.push_back((nx_u, ny_u, nz_u));
                        }
                    });
                }
                if voxels.len() >= 120 {
                    comps.push((voxels.len(), voxels));
                }
            }
        }
    }

    comps.sort_by(|a, b| b.0.cmp(&a.0));
    let plane = nx * ny;
    let z_bounds = |voxels: &[usize]| -> (usize, usize) {
        let mut zmin = nz;
        let mut zmax = 0usize;
        for &idx in voxels {
            let z = idx / plane;
            zmin = zmin.min(z);
            zmax = zmax.max(z);
        }
        (zmin, zmax)
    };
    let largest = comps.first().map(|c| c.0).unwrap_or(0);
    let primary_z = comps
        .first()
        .map(|(_, v)| z_bounds(v))
        .unwrap_or((0, nz.saturating_sub(1)));
    let min_keep = ((largest as f32 * 0.14) as usize).max(200);
    let mut out = vec![0u8; total];
    let mut kept_vox = 0usize;
    let mut kept_count = 0usize;
    for (count, voxels) in comps.into_iter() {
        if kept_count >= 2 || count < min_keep {
            break;
        }
        if kept_count > 0 {
            // Secondary lung must overlap primary lung's thoracic Z range (rejects head sinuses & bowel gas!)
            let (zmin, zmax) = z_bounds(&voxels);
            if zmax < primary_z.0 || zmin > primary_z.1 {
                continue;
            }
        }
        kept_count += 1;
        kept_vox += count;
        for idx in voxels {
            out[idx] = 1;
        }
    }
    (out, kept_vox as f32 * vox_vol_mm3)
}

/// Morphologically close & topologically hole-fill one axial lung slice so internal vessels & nodules
/// are smoothly enclosed inside the pleural envelope without bleeding into ribs.
fn close_and_fill_lung_slice(
    lung_air: &[u8],
    body: &[u8],
    hu: &[i16],
    nx: usize,
    ny: usize,
    r: usize,
) -> Vec<u8> {
    let plane = nx * ny;
    let dil = dilate_2d(lung_air, nx, ny, r);
    // Flood-fill outside of `dil` from slice borders -> fills every internal hole (hilar vessels/nodules!)
    let mut outside = vec![0u8; plane];
    let mut q = VecDeque::with_capacity(nx * 2 + ny * 2);
    let try_push = |x: usize, y: usize, outside: &mut [u8], q: &mut VecDeque<(usize, usize)>| {
        let idx = y * nx + x;
        if outside[idx] == 0 && dil[idx] == 0 {
            outside[idx] = 1;
            q.push_back((x, y));
        }
    };
    for x in 0..nx {
        try_push(x, 0, &mut outside, &mut q);
        try_push(x, ny - 1, &mut outside, &mut q);
    }
    for y in 0..ny {
        try_push(0, y, &mut outside, &mut q);
        try_push(nx - 1, y, &mut outside, &mut q);
    }
    while let Some((x, y)) = q.pop_front() {
        if x > 0 {
            try_push(x - 1, y, &mut outside, &mut q);
        }
        if x + 1 < nx {
            try_push(x + 1, y, &mut outside, &mut q);
        }
        if y > 0 {
            try_push(x, y - 1, &mut outside, &mut q);
        }
        if y + 1 < ny {
            try_push(x, y + 1, &mut outside, &mut q);
        }
    }

    let mut filled = vec![0u8; plane];
    for i in 0..plane {
        if outside[i] == 0 {
            filled[i] = 1;
        }
    }
    let eroded = erode_2d(&filled, nx, ny, r);
    let mut out = vec![0u8; plane];
    for i in 0..plane {
        if (eroded[i] != 0 || lung_air[i] != 0) && body[i] != 0 && hu[i] < 260 {
            out[i] = 1;
        }
    }
    out
}

/// Leak-proof trachea + carina + main/lobar bronchial tree via superior midline seeding + min-HU Dijkstra.
#[allow(clippy::too_many_arguments)]
fn segment_tracheobronchial_tree(
    hu_grid: &[i16],
    body_mask: &[u8],
    lung_air: &[u8],
    nx: usize,
    ny: usize,
    nz: usize,
    vox_vol_mm3: f32,
    lung_vol_mm3: f32,
) -> Vec<u8> {
    let plane = nx * ny;
    let total = plane * nz;
    let mut airways = vec![0u8; total];

    // 1. Locate superior midline tracheal air seed anchored to the actual thoracic lung apex
    //    (invariant to full-body head-to-pelvis CTs or tall neck FOVs!)
    let mut lz_min = nz;
    let mut lz_max = 0usize;
    let mut lx_min = nx;
    let mut lx_max = 0usize;
    for z in 0..nz {
        let z_off = z * plane;
        for y in 0..ny {
            let row = z_off + y * nx;
            for x in 0..nx {
                if lung_air[row + x] != 0 {
                    lz_min = lz_min.min(z);
                    lz_max = lz_max.max(z);
                    lx_min = lx_min.min(x);
                    lx_max = lx_max.max(x);
                }
            }
        }
    }
    if lz_max <= lz_min {
        lz_min = 0;
        lz_max = nz.saturating_sub(1);
    }
    let lung_h = (lz_max - lz_min).max(1);
    let cx_ref = if lx_max > lx_min {
        0.5 * (lx_min + lx_max) as f32
    } else {
        nx as f32 * 0.50
    };
    let x_lo = (cx_ref - nx as f32 * 0.12).max(2.0) as usize;
    let x_hi = (cx_ref + nx as f32 * 0.12).min((nx.saturating_sub(2)) as f32) as usize;
    let y_lo = (ny as f32 * 0.24) as usize;
    let y_hi = (ny as f32 * 0.64) as usize;
    let z_search_lo = (lz_min + (lung_h * 72) / 100).min(nz.saturating_sub(1));
    let z_search_hi = (lz_max + 10).min(nz);
    let cy_ref = ny as f32 * 0.44;

    let mut seed: Option<(usize, usize, usize)> = None;
    for z in (z_search_lo..z_search_hi).rev() {
        let z_off = z * plane;
        let mut best: Option<(f32, usize, usize)> = None;
        for y in y_lo..y_hi {
            let row = z_off + y * nx;
            for x in x_lo..x_hi {
                let idx = row + x;
                if body_mask[idx] != 0 && hu_grid[idx] <= -800 {
                    // Require a small 3x3 air core so noise pixels aren't seeded
                    let mut air_nbr = 0usize;
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            let nidx = z_off + ((y as i32 + dy) as usize) * nx + ((x as i32 + dx) as usize);
                            if hu_grid[nidx] <= -740 {
                                air_nbr += 1;
                            }
                        }
                    }
                    if air_nbr >= 5 {
                        let dist = (x as f32 - cx_ref).hypot(y as f32 - cy_ref);
                        if best.map_or(true, |(bd, _, _)| dist < bd) {
                            best = Some((dist, x, y));
                        }
                    }
                }
            }
        }
        if let Some((_, sx, sy)) = best {
            seed = Some((sx, sy, z));
            break;
        }
    }

    let Some((sx, sy, sz)) = seed else {
        return airways;
    };

    // 2. Min-HU-first 3D Dijkstra region growing with strict per-slice area & wall leakage guard
    let max_vol_mm3 = (lung_vol_mm3 * 0.011).clamp(14_000.0, 44_000.0);
    let max_voxels = (max_vol_mm3 / vox_vol_mm3.max(0.1)) as usize;
    let slice_vox_area_mm2 = (vox_vol_mm3 / 1.25).max(0.5);
    let max_slice_vox = ((340.0 / slice_vox_area_mm2).round() as usize).clamp(45, 220);
    let mut slice_counts = vec![0usize; nz];
    let mut visited = vec![0u8; total];
    let mut heap = BinaryHeap::new();
    let start_idx = (sz * ny + sy) * nx + sx;
    visited[start_idx] = 1;
    heap.push(AirwayHeapNode {
        hu: hu_grid[start_idx],
        idx: start_idx,
    });

    let mut grown = 0usize;
    let z_carina_min = lz_min + (lung_h * 34) / 100;
    let mut lumen = vec![0u8; total];

    while let Some(node) = heap.pop() {
        if grown >= max_voxels {
            break;
        }
        let z = node.idx / plane;
        let rem = node.idx % plane;
        let y = rem / nx;
        let x = rem % nx;

        // Prevent downward escape into lower lung alveoli or per-slice parenchymal blowout
        if z < z_carina_min || slice_counts[z] >= max_slice_vox {
            continue;
        }
        let dx_mid = (x as f32 - cx_ref).abs() / (nx as f32);
        // Restrict airways to central mediastinum + main/lobar bronchi corridor (never spill into peripheral lobes)
        if dx_mid > 0.16 {
            continue;
        }
        let max_hu_here = if z > (nz as f32 * 0.66) as usize && dx_mid < 0.09 {
            -750
        } else if dx_mid < 0.12 {
            -870
        } else {
            -915
        };
        if node.hu > max_hu_here {
            continue;
        }

        // Leakage guard: require nearby solid bronchial wall / mediastinal tissue within radius 4
        if dx_mid > 0.08 && z < (nz as f32 * 0.74) as usize {
            let mut wall_hits = 0usize;
            let r = 4isize;
            for oy in [-r, 0, r] {
                for ox in [-r, 0, r] {
                    if ox == 0 && oy == 0 {
                        continue;
                    }
                    let xx = (x as isize + ox).clamp(0, (nx - 1) as isize) as usize;
                    let yy = (y as isize + oy).clamp(0, (ny - 1) as isize) as usize;
                    if hu_grid[z * plane + yy * nx + xx] > -420 {
                        wall_hits += 1;
                    }
                }
            }
            if wall_hits < 2 && lung_air[node.idx] != 0 {
                continue;
            }
        }

        lumen[node.idx] = 1;
        slice_counts[z] += 1;
        grown += 1;

        for_each_6_neighbor(x, y, z, nx, ny, nz, |nx_u, ny_u, nz_u| {
            let nidx = (nz_u * ny + ny_u) * nx + nx_u;
            if visited[nidx] == 0 && body_mask[nidx] != 0 {
                let nhu = hu_grid[nidx];
                if nhu <= -720 {
                    visited[nidx] = 1;
                    heap.push(AirwayHeapNode {
                        hu: nhu,
                        idx: nidx,
                    });
                }
            }
        });
    }

    // 3. Dilate airway lumen by 1 voxel to capture the pearlescent bronchial wall cleanly
    let dilated: Vec<u8> = (0..nz)
        .into_par_iter()
        .flat_map_iter(|z| dilate_2d(&lumen[z * plane..(z + 1) * plane], nx, ny, 1))
        .collect();
    for i in 0..total {
        if dilated[i] != 0 && body_mask[i] != 0 {
            airways[i] = 1;
        }
    }
    airways
}

/// Detect focal 3D pulmonary nodules (both isolated and peripheral vascular-attached solid/subsolid
/// lesions) inside the lungs and mark them as `AnatomyLayer::Nodules`.
#[allow(clippy::too_many_arguments)]
fn detect_pulmonary_nodules(
    hu_grid: &[i16],
    dense_cand: &[u8],
    labels: &mut [u8],
    nx: usize,
    ny: usize,
    nz: usize,
    spacing: [f32; 3],
    vox_vol_mm3: f32,
    half_w: [f32; 3],
    lung_bbox: [usize; 6],
) -> Vec<DetectedNodule> {
    let total = nx * ny * nz;
    let mut visited = vec![0u8; total];
    let mut q = VecDeque::new();
    let mut comp_voxels = Vec::new();
    let mut raw_nodules = Vec::new();

    let mid_x = 0.5 * (lung_bbox[0] + lung_bbox[1]) as f32;
    let lung_w = (lung_bbox[1].saturating_sub(lung_bbox[0]).max(1)) as f32;

    // Pass A: Isolated compact 3D intrapulmonary nodules
    for z in 1..nz.saturating_sub(1) {
        for y in 2..ny.saturating_sub(2) {
            for x in 2..nx.saturating_sub(2) {
                let start = (z * ny + y) * nx + x;
                if dense_cand[start] == 0 || visited[start] != 0 {
                    continue;
                }
                visited[start] = 1;
                q.clear();
                comp_voxels.clear();
                q.push_back((x, y, z));

                let (mut min_x, mut max_x) = (x, x);
                let (mut min_y, mut max_y) = (y, y);
                let (mut min_z, mut max_z) = (z, z);
                let (mut sum_x, mut sum_y, mut sum_z, mut sum_hu) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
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
                    let hu = hu_grid[cidx];
                    sum_hu += hu as f64;
                    if hu > max_hu {
                        max_hu = hu;
                    }
                    for_each_6_neighbor(cx, cy, cz, nx, ny, nz, |nx_u, ny_u, nz_u| {
                        let nidx = (nz_u * ny + ny_u) * nx + nx_u;
                        if dense_cand[nidx] != 0 && visited[nidx] == 0 {
                            visited[nidx] = 1;
                            q.push_back((nx_u, ny_u, nz_u));
                        }
                    });
                }

                let count = comp_voxels.len();
                let vol_mm3 = count as f32 * vox_vol_mm3;
                let eq_diam = (6.0 * vol_mm3 / std::f32::consts::PI).cbrt();
                let span_x = (max_x - min_x + 1) as f32 * spacing[0];
                let span_y = (max_y - min_y + 1) as f32 * spacing[1];
                let span_z = (max_z - min_z + 1) as f32 * spacing[2];
                let max_span = span_x.max(span_y).max(span_z);
                let min_span = span_x.min(span_y).min(span_z).max(0.8);
                let aspect_ratio = max_span / min_span;
                let bbox_vol = (span_x * span_y * span_z).max(1.0);
                let fill_ratio = vol_mm3 / bbox_vol;

                let cx_f = (sum_x / count as f64) as f32;
                let hilar_dist_norm = (cx_f - mid_x).abs() / lung_w;

                // Compact focal nodule: 3.8..28 mm, non-elongated, sufficient solid/subsolid density,
                // outside central mediastinal/hilar trunk
                let is_nodule = count >= 10
                    && (3.8..=28.0).contains(&eq_diam)
                    && aspect_ratio < 2.4
                    && fill_ratio > 0.25
                    && max_span < 32.0
                    && max_hu > -220
                    && hilar_dist_norm > 0.11;

                if is_nodule {
                    for &vidx in &comp_voxels {
                        labels[vidx] = AnatomyLayer::Nodules as u8;
                    }
                    let mx = cx_f / (nx.saturating_sub(1).max(1) as f32);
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
                }
            }
        }
    }

    // Pass B: Vessel-attached & juxtapleural nodule peeling via 3D morphological opening.
    // Eroding the dense intrapulmonary mask by 1 voxel in 3D severs thin 1.5-2.5mm vessel stalks
    // while leaving >= 5.5mm solid spherical nodule cores intact!
    let mut eroded_3d = vec![0u8; total];
    let plane = nx * ny;
    for z in 2..nz.saturating_sub(2) {
        let z_off = z * plane;
        for y in 3..ny.saturating_sub(3) {
            let row = z_off + y * nx;
            for x in 3..nx.saturating_sub(3) {
                let idx = row + x;
                if dense_cand[idx] == 0 || labels[idx] == AnatomyLayer::Nodules as u8 || hu_grid[idx] < -240 {
                    continue;
                }
                if dense_cand[idx - 1] != 0
                    && dense_cand[idx + 1] != 0
                    && dense_cand[idx - nx] != 0
                    && dense_cand[idx + nx] != 0
                    && dense_cand[idx - plane] != 0
                    && dense_cand[idx + plane] != 0
                {
                    eroded_3d[idx] = 1;
                }
            }
        }
    }

    visited.fill(0);
    for z in 2..nz.saturating_sub(2) {
        for y in 3..ny.saturating_sub(3) {
            for x in 3..nx.saturating_sub(3) {
                let start = (z * ny + y) * nx + x;
                if eroded_3d[start] == 0 || visited[start] != 0 {
                    continue;
                }
                visited[start] = 1;
                q.clear();
                comp_voxels.clear();
                q.push_back((x, y, z));

                let (mut min_x, mut max_x) = (x, x);
                let (mut min_y, mut max_y) = (y, y);
                let (mut min_z, mut max_z) = (z, z);
                let (mut sum_x, mut sum_y, mut sum_z, mut sum_hu) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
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
                    let hu = hu_grid[cidx];
                    sum_hu += hu as f64;
                    if hu > max_hu {
                        max_hu = hu;
                    }
                    for_each_6_neighbor(cx, cy, cz, nx, ny, nz, |nx_u, ny_u, nz_u| {
                        let nidx = (nz_u * ny + ny_u) * nx + nx_u;
                        if eroded_3d[nidx] != 0 && visited[nidx] == 0 {
                            visited[nidx] = 1;
                            q.push_back((nx_u, ny_u, nz_u));
                        }
                    });
                }

                let count = comp_voxels.len();
                if count < 6 || count > 260 {
                    continue;
                }
                let span_x = (max_x - min_x + 1) as f32 * spacing[0];
                let span_y = (max_y - min_y + 1) as f32 * spacing[1];
                let span_z = (max_z - min_z + 1) as f32 * spacing[2];
                let max_span = span_x.max(span_y).max(span_z);
                let min_span = span_x.min(span_y).min(span_z).max(0.8);
                let aspect_ratio = max_span / min_span;
                let cx_f = (sum_x / count as f64) as f32;
                let cy_f = (sum_y / count as f64) as f32;
                let cz_f = (sum_z / count as f64) as f32;
                let hilar_dist_norm = (cx_f - mid_x).abs() / lung_w;

                // Keep only strictly peripheral compact spherical cores well outside central hilar vessels
                if aspect_ratio > 1.65 || max_span > 18.0 || hilar_dist_norm < 0.30 || max_hu < -150 {
                    continue;
                }
                let mx = cx_f / (nx.saturating_sub(1).max(1) as f32);
                let my = cy_f / (ny.saturating_sub(1).max(1) as f32);
                let mz = cz_f / (nz.saturating_sub(1).max(1) as f32);

                // Avoid duplicating any Pass A nodule within 10mm
                let dup = raw_nodules.iter().any(|existing| {
                    let dx = (existing.center_norm[0] - mx) * nx as f32 * spacing[0];
                    let dy = (existing.center_norm[1] - my) * ny as f32 * spacing[1];
                    let dz = (existing.center_norm[2] - mz) * nz as f32 * spacing[2];
                    (dx * dx + dy * dy + dz * dz).sqrt() < 10.0
                });
                if dup {
                    continue;
                }

                // Regrow 1-voxel shell back into `dense_cand` for accurate volume & diameter
                let mut regrown = comp_voxels.clone();
                let mut in_reg = vec![false; total];
                for &idx in &comp_voxels {
                    in_reg[idx] = true;
                }
                for &idx in &comp_voxels {
                    let cz = idx / plane;
                    let rem = idx % plane;
                    let cy = rem / nx;
                    let cx = rem % nx;
                    for_each_6_neighbor(cx, cy, cz, nx, ny, nz, |nx_u, ny_u, nz_u| {
                        let nidx = (nz_u * ny + ny_u) * nx + nx_u;
                        if dense_cand[nidx] != 0 && !in_reg[nidx] {
                            in_reg[nidx] = true;
                            regrown.push(nidx);
                        }
                    });
                }
                let vol_mm3 = regrown.len() as f32 * vox_vol_mm3;
                let eq_diam = (6.0 * vol_mm3 / std::f32::consts::PI).cbrt();
                if !(4.5..=26.0).contains(&eq_diam) {
                    continue;
                }
                for &vidx in &regrown {
                    labels[vidx] = AnatomyLayer::Nodules as u8;
                }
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
                    voxel_count: regrown.len(),
                });
            }
        }
    }

    raw_nodules
}

fn filter_components_min_vol(
    mask: &[u8],
    nx: usize,
    ny: usize,
    nz: usize,
    vox_vol_mm3: f32,
    min_vol_mm3: f32,
) -> Vec<u8> {
    let total = nx * ny * nz;
    let min_vox = ((min_vol_mm3 / vox_vol_mm3.max(0.05)).round() as usize).max(4);
    let mut visited = vec![0u8; total];
    let mut out = vec![0u8; total];
    let mut q = VecDeque::new();
    let mut comp = Vec::new();

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let start = (z * ny + y) * nx + x;
                if mask[start] == 0 || visited[start] != 0 {
                    continue;
                }
                visited[start] = 1;
                comp.clear();
                q.clear();
                q.push_back((x, y, z));
                while let Some((cx, cy, cz)) = q.pop_front() {
                    let cidx = (cz * ny + cy) * nx + cx;
                    comp.push(cidx);
                    for_each_6_neighbor(cx, cy, cz, nx, ny, nz, |nx_u, ny_u, nz_u| {
                        let nidx = (nz_u * ny + ny_u) * nx + nx_u;
                        if mask[nidx] != 0 && visited[nidx] == 0 {
                            visited[nidx] = 1;
                            q.push_back((nx_u, ny_u, nz_u));
                        }
                    });
                }
                if comp.len() >= min_vox {
                    for &idx in &comp {
                        out[idx] = 1;
                    }
                }
            }
        }
    }
    out
}

fn keep_largest_component(mask: &[u8], nx: usize, ny: usize, nz: usize) -> Vec<u8> {
    let total = nx * ny * nz;
    let mut visited = vec![0u8; total];
    let mut best = Vec::new();
    let mut comp = Vec::new();
    let mut q = VecDeque::new();

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let start = (z * ny + y) * nx + x;
                if mask[start] == 0 || visited[start] != 0 {
                    continue;
                }
                visited[start] = 1;
                comp.clear();
                q.clear();
                q.push_back((x, y, z));
                while let Some((cx, cy, cz)) = q.pop_front() {
                    let cidx = (cz * ny + cy) * nx + cx;
                    comp.push(cidx);
                    for_each_6_neighbor(cx, cy, cz, nx, ny, nz, |nx_u, ny_u, nz_u| {
                        let nidx = (nz_u * ny + ny_u) * nx + nx_u;
                        if mask[nidx] != 0 && visited[nidx] == 0 {
                            visited[nidx] = 1;
                            q.push_back((nx_u, ny_u, nz_u));
                        }
                    });
                }
                if comp.len() > best.len() {
                    std::mem::swap(&mut best, &mut comp);
                }
            }
        }
    }
    let mut out = vec![0u8; total];
    for idx in best {
        out[idx] = 1;
    }
    out
}

#[inline]
fn for_each_6_neighbor(
    x: usize,
    y: usize,
    z: usize,
    nx: usize,
    ny: usize,
    nz: usize,
    mut f: impl FnMut(usize, usize, usize),
) {
    if x > 0 {
        f(x - 1, y, z);
    }
    if x + 1 < nx {
        f(x + 1, y, z);
    }
    if y > 0 {
        f(x, y - 1, z);
    }
    if y + 1 < ny {
        f(x, y + 1, z);
    }
    if z > 0 {
        f(x, y, z - 1);
    }
    if z + 1 < nz {
        f(x, y, z + 1);
    }
}

/// Fast separable 2D morphological dilation (square structuring element radius `r`).
fn dilate_2d(src: &[u8], nx: usize, ny: usize, r: usize) -> Vec<u8> {
    if r == 0 {
        return src.to_vec();
    }
    let plane = nx * ny;
    let mut h = vec![0u8; plane];
    for y in 0..ny {
        let row = y * nx;
        let mut count = 0usize;
        for x in 0..=r.min(nx - 1) {
            count += (src[row + x] != 0) as usize;
        }
        for x in 0..nx {
            h[row + x] = (count > 0) as u8;
            if x + r + 1 < nx {
                count += (src[row + x + r + 1] != 0) as usize;
            }
            if x >= r {
                count -= (src[row + x - r] != 0) as usize;
            }
        }
    }
    let mut out = vec![0u8; plane];
    for x in 0..nx {
        let mut count = 0usize;
        for y in 0..=r.min(ny - 1) {
            count += (h[y * nx + x] != 0) as usize;
        }
        for y in 0..ny {
            out[y * nx + x] = (count > 0) as u8;
            if y + r + 1 < ny {
                count += (h[(y + r + 1) * nx + x] != 0) as usize;
            }
            if y >= r {
                count -= (h[(y - r) * nx + x] != 0) as usize;
            }
        }
    }
    out
}

/// Fast separable 2D morphological erosion (square structuring element radius `r`).
fn erode_2d(src: &[u8], nx: usize, ny: usize, r: usize) -> Vec<u8> {
    if r == 0 {
        return src.to_vec();
    }
    let plane = nx * ny;
    let mut h = vec![0u8; plane];
    for y in 0..ny {
        let row = y * nx;
        let mut zero_count = 0usize;
        for x in 0..=r.min(nx - 1) {
            zero_count += (src[row + x] == 0) as usize;
        }
        for x in 0..nx {
            let at_border = x < r || x + r >= nx;
            h[row + x] = (!at_border && zero_count == 0) as u8;
            if x + r + 1 < nx {
                zero_count += (src[row + x + r + 1] == 0) as usize;
            }
            if x >= r {
                zero_count -= (src[row + x - r] == 0) as usize;
            }
        }
    }
    let mut out = vec![0u8; plane];
    for x in 0..nx {
        let mut zero_count = 0usize;
        for y in 0..=r.min(ny - 1) {
            zero_count += (h[y * nx + x] == 0) as usize;
        }
        for y in 0..ny {
            let at_border = y < r || y + r >= ny;
            out[y * nx + x] = (!at_border && zero_count == 0) as u8;
            if y + r + 1 < ny {
                zero_count += (h[(y + r + 1) * nx + x] == 0) as usize;
            }
            if y >= r {
                zero_count -= (h[(y - r) * nx + x] == 0) as usize;
            }
        }
    }
    out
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

/// Hit result returned by `pick_surface_ray` when clicking the 3D anatomical viewport.
#[derive(Debug, Clone, Copy)]
pub struct SurfacePickHit {
    pub norm_pos: [f32; 3],
    pub world_pos: [f32; 3],
    pub layer: AnatomyLayer,
}

/// Fast CPU ray-march against `AnatomyAnalysis::labels` for 3D -> 2D reverse click localization.
/// Respects visible layers and optional arbitrary cut plane `dot(cut_plane.xyz, p) + cut_plane.w > 0`.
pub fn pick_surface_ray(
    analysis: &AnatomyAnalysis,
    world_half: [f32; 3],
    ray_origin: [f32; 3],
    ray_dir: [f32; 3],
    visible_layers: [bool; 6],
    cut_plane: [f32; 4],
) -> Option<SurfacePickHit> {
    let dir_len = (ray_dir[0] * ray_dir[0] + ray_dir[1] * ray_dir[1] + ray_dir[2] * ray_dir[2]).sqrt();
    if dir_len < 1e-6 {
        return None;
    }
    let d = [ray_dir[0] / dir_len, ray_dir[1] / dir_len, ray_dir[2] / dir_len];

    // Ray-AABB intersection with [-world_half, +world_half]
    let mut t_min = 0.0f32;
    let mut t_max = 100.0f32;
    for i in 0..3 {
        let min_b = -world_half[i];
        let max_b = world_half[i];
        if d[i].abs() < 1e-6 {
            if ray_origin[i] < min_b || ray_origin[i] > max_b {
                return None;
            }
        } else {
            let inv = 1.0 / d[i];
            let mut t1 = (min_b - ray_origin[i]) * inv;
            let mut t2 = (max_b - ray_origin[i]) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            t_min = t_min.max(t1);
            t_max = t_max.min(t2);
            if t_min > t_max {
                return None;
            }
        }
    }

    let has_cut = (cut_plane[0].abs() + cut_plane[1].abs() + cut_plane[2].abs()) > 1e-4;
    let step = (world_half[0].min(world_half[1]).min(world_half[2]) / 120.0).clamp(0.0025, 0.008);
    let mut t = t_min.max(0.0);
    let nx_f = (analysis.nx.saturating_sub(1).max(1)) as f32;
    let ny_f = (analysis.ny.saturating_sub(1).max(1)) as f32;
    let nz_f = (analysis.nz.saturating_sub(1).max(1)) as f32;
    let plane = analysis.nx * analysis.ny;

    while t <= t_max {
        let wp = [
            ray_origin[0] + d[0] * t,
            ray_origin[1] + d[1] * t,
            ray_origin[2] + d[2] * t,
        ];
        if !has_cut || (cut_plane[0] * wp[0] + cut_plane[1] * wp[1] + cut_plane[2] * wp[2] + cut_plane[3]) <= 0.002 {
            let norm_x = ((wp[0] / world_half[0].max(1e-4)) * 0.5 + 0.5).clamp(0.0, 1.0);
            let norm_z = ((wp[1] / world_half[1].max(1e-4)) * 0.5 + 0.5).clamp(0.0, 1.0);
            let norm_y = (0.5 - (wp[2] / world_half[2].max(1e-4)) * 0.5).clamp(0.0, 1.0);
            let ix = (norm_x * nx_f).round() as usize;
            let iy = (norm_y * ny_f).round() as usize;
            let iz = (norm_z * nz_f).round() as usize;
            let lbl = analysis.labels[iz * plane + iy * analysis.nx + ix];
            if (1..=6).contains(&lbl) {
                let li = (lbl - 1) as usize;
                if visible_layers[li] {
                    return Some(SurfacePickHit {
                        norm_pos: [norm_x, norm_y, norm_z],
                        world_pos: wp,
                        layer: AnatomyLayer::ALL[li],
                    });
                }
            }
        }
        t += step;
    }
    None
}

/// Overlay crisp 2D radiological HUD directly onto a rendered MPR slice buffer:
/// - Exact voxel-projected nodule boundary rings for every detected nodule intersecting this slice
/// - Radiological orientation letters (`R/L/A/P/S/I`)
/// - Dynamic physical mm scale bar (`50 mm` / `20 mm`)
#[allow(clippy::too_many_arguments)]
pub fn overlay_2d_slice_hud(
    rgba: &mut [u8],
    w: u32,
    h: u32,
    plane_kind: u8, // 0 = Axial, 1 = Coronal, 2 = Sagittal
    slice_norm: [f32; 3],
    vol: &Volume3d,
    nodules: &[DetectedNodule],
    selected_nodule: Option<usize>,
    zoom_factor: f32,
) {
    if w < 40 || h < 40 || rgba.len() < (w * h * 4) as usize {
        return;
    }
    let wf = w as f32;
    let hf = h as f32;
    let ext = vol.extent_mm();
    let (dim_u_mm, dim_v_mm, dim_w_mm) = match plane_kind {
        0 => (ext[0], ext[1], ext[2]),
        1 => (ext[0], ext[2], ext[1]),
        _ => (ext[1], ext[2], ext[0]),
    };
    let scale_px_per_mm = (wf / dim_u_mm.max(1.0)).min(hf / dim_v_mm.max(1.0)) * zoom_factor.max(1.0);
    let draw_w = dim_u_mm * scale_px_per_mm;
    let draw_h = dim_v_mm * scale_px_per_mm;
    let ox = (wf - draw_w) * 0.5;
    let oy = (hf - draw_h) * 0.5;

    let mut put = |px: i32, py: i32, col: [u8; 4]| {
        if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
            let i = ((py as u32 * w + px as u32) * 4) as usize;
            let a = col[3] as f32 / 255.0;
            let inv = 1.0 - a;
            rgba[i] = (rgba[i] as f32 * inv + col[0] as f32 * a).round() as u8;
            rgba[i + 1] = (rgba[i + 1] as f32 * inv + col[1] as f32 * a).round() as u8;
            rgba[i + 2] = (rgba[i + 2] as f32 * inv + col[2] as f32 * a).round() as u8;
        }
    };

    // 1. Nodule contour rings on slices intersecting each nodule's 3D sphere
    for (idx, n) in nodules.iter().enumerate() {
        let (u_n, v_n, w_n, cur_w) = match plane_kind {
            0 => (n.center_norm[0], n.center_norm[1], n.center_norm[2], slice_norm[2]),
            1 => (n.center_norm[0], 1.0 - n.center_norm[2], n.center_norm[1], slice_norm[1]),
            _ => (n.center_norm[1], 1.0 - n.center_norm[2], n.center_norm[0], slice_norm[0]),
        };
        let dw_mm = (w_n - cur_w).abs() * dim_w_mm;
        let rad_mm = (n.diameter_mm * 0.5).max(2.2);
        if dw_mm > rad_mm + 1.5 {
            continue;
        }
        let slice_rad_mm = (rad_mm * rad_mm - (dw_mm * 0.75).powi(2)).max(1.5).sqrt();
        let rad_px = (slice_rad_mm * scale_px_per_mm).clamp(5.0, 42.0);
        let cx = ox + u_n * draw_w;
        let cy = oy + v_n * draw_h;
        let is_sel = selected_nodule == Some(idx);
        let col = if is_sel { [255, 190, 92, 240] } else { [16, 225, 152, 210] };
        let steps = (rad_px * 6.0).round().clamp(32.0, 160.0) as usize;
        for s in 0..steps {
            let ang = (s as f32 / steps as f32) * std::f32::consts::TAU;
            let px = (cx + ang.cos() * rad_px).round() as i32;
            let py = (cy + ang.sin() * rad_px).round() as i32;
            put(px, py, col);
            put(px + 1, py, col);
            if is_sel {
                let outer = rad_px + 4.0;
                if (s / 6) % 2 == 0 {
                    let opx = (cx + ang.cos() * outer).round() as i32;
                    let opy = (cy + ang.sin() * outer).round() as i32;
                    put(opx, opy, [255, 208, 128, 170]);
                }
            }
        }
    }

    // 2. Physical mm scale bar at bottom-left (`50 mm` or `20 mm`)
    let bar_mm = if scale_px_per_mm * 50.0 <= wf * 0.34 { 50.0 } else { 20.0 };
    let bar_px = (bar_mm * scale_px_per_mm).round().clamp(18.0, wf * 0.36) as i32;
    let bx0 = 12i32;
    let by0 = h as i32 - 12;
    for x in bx0..=(bx0 + bar_px) {
        put(x, by0, [215, 230, 242, 220]);
        put(x, by0 - 1, [20, 24, 30, 160]);
    }
    for dy in 0..=4 {
        put(bx0, by0 - dy, [215, 230, 242, 220]);
        put(bx0 + bar_px, by0 - dy, [215, 230, 242, 220]);
    }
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

    // Draw subtle surgical emerald circular reticle around the nodule center
    let mid = size as f32 * 0.5;
    let ring_r = (nodule.diameter_mm * 0.5 / vol.spacing[0].max(0.2) / half_span_px * mid)
        .clamp(size as f32 * 0.14, size as f32 * 0.42);
    for oy in 0..size {
        for ox in 0..size {
            let d = ((ox as f32 - mid).hypot(oy as f32 - mid) - ring_r).abs();
            if d < 1.25 {
                let angle = (oy as f32 - mid).atan2(ox as f32 - mid);
                if ((angle * 8.0).sin()) > -0.2 {
                    img.put_pixel(ox, oy, Rgba([16, 215, 148, 255]));
                }
            }
        }
    }
    img
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anatomy_mesh::extract_anatomy_meshes;
    use crate::workspace::MedicalWorkspace;

    #[test]
    fn analyzes_thorax_layers_and_extracts_smooth_meshes() {
        let dir = tempfile::tempdir().unwrap();
        let ws = MedicalWorkspace::new();
        ws.load_demo_phantom(dir.path()).unwrap();
        let (_, vol) = ws.volume_for_series(None).unwrap();
        let analysis = analyze_thorax_anatomy(&vol);
        assert_eq!(analysis.labels.len(), analysis.nx * analysis.ny * analysis.nz);
        assert!(analysis.labels.iter().any(|&l| l == AnatomyLayer::Bone as u8));
        assert!(analysis.labels.iter().any(|&l| l == AnatomyLayer::Lung as u8));
        assert!(
            !analysis.nodules.is_empty(),
            "expected at least 1 pulmonary nodule detected in demo chest CT"
        );
        let meshes = extract_anatomy_meshes(&vol, &analysis);
        assert!(meshes.total_triangles() > 500);
        let zoom = render_nodule_zoom_rgba(&vol, &analysis.nodules[0], 96);
        assert_eq!(zoom.dimensions(), (96, 96));
    }
}
