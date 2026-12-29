use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use dicom_core::{DataElement, PrimitiveValue, VR};
use dicom_dictionary_std::{tags, uids};
use dicom_object::{FileMetaTableBuilder, InMemDicomObject};
use rayon::prelude::*;

/// Generate a realistic, standard-compliant dual-series Chest CT phantom in DICOM Part 10 format.
///
/// Series 1 (`current`): 24 axial slices, 256x256, 1.25mm slice thickness, 1.35mm pixel spacing.
///   Contains thorax soft tissue, bilateral lung fields (-820 HU), mediastinum (+45 HU),
///   aorta (+180 HU), spine/ribs/sternum (+750..+920 HU), trachea (-990 HU),
///   a right upper-lobe pulmonary nodule (~12mm, +35 HU) around slices 10..15,
///   and a small calcified granuloma (+420 HU) in the left lung.
/// Series 2 (`prior`): 24 axial slices matching Z coordinates from 6 months prior,
///   where the right upper-lobe nodule is smaller (~8.5mm), ideal for synchronized comparison.
pub fn generate_demo_chest_ct(dir: &Path) -> Result<PathBuf> {
    let s1_dir = dir.join("series_01_chest_ct_current");
    let s2_dir = dir.join("series_02_chest_ct_prior");
    fs::create_dir_all(&s1_dir)?;
    fs::create_dir_all(&s2_dir)?;

    let study_uid = "1.2.826.0.1.3680043.8.498.20260401.1001";
    let s1_uid = "1.2.826.0.1.3680043.8.498.20260401.1001.1";
    let s2_uid = "1.2.826.0.1.3680043.8.498.20260401.1001.2";

    write_series(
        &s1_dir,
        study_uid,
        s1_uid,
        1,
        "Chest CT Thin 1.25mm (Current)",
        "20260410",
        12.0, // current nodule diameter in mm
    )?;
    write_series(
        &s2_dir,
        study_uid,
        s2_uid,
        2,
        "Chest CT Thin 1.25mm (Prior -6m)",
        "20251010",
        8.5, // prior nodule diameter in mm
    )?;

    Ok(dir.to_path_buf())
}

fn write_series(
    out_dir: &Path,
    study_uid: &str,
    series_uid: &str,
    series_number: i32,
    series_desc: &str,
    study_date: &str,
    nodule_diameter_mm: f64,
) -> Result<()> {
    const ROWS: u16 = 256;
    const COLS: u16 = 256;
    const SLICES: usize = 24;
    const SPACING_MM: f64 = 1.35;
    const THICKNESS_MM: f64 = 1.25;
    const INTERCEPT: f64 = -1024.0;

    let nodule_radius_px = (nodule_diameter_mm * 0.5) / SPACING_MM;

    for slice_idx in 0..SLICES {
        let z_mm = -120.0 + (slice_idx as f64) * THICKNESS_MM * 2.0;
        let z_norm = (slice_idx as f64) / ((SLICES - 1) as f64); // 0..1

        let mut pixel_bytes = Vec::with_capacity((ROWS as usize) * (COLS as usize) * 2);
        for y in 0..ROWS {
            let ny = (y as f64 - 128.0) / 100.0;
            for x in 0..COLS {
                let nx = (x as f64 - 128.0) / 100.0;
                let hu = sample_chest_hu(
                    x as f64,
                    y as f64,
                    nx,
                    ny,
                    z_norm,
                    slice_idx,
                    nodule_radius_px,
                );
                let stored = (hu - INTERCEPT).round().clamp(0.0, 4095.0) as u16;
                pixel_bytes.extend_from_slice(&stored.to_le_bytes());
            }
        }

        let sop_uid = format!("{series_uid}.{}", slice_idx + 1);
        let mut obj = InMemDicomObject::new_empty();

        // Patient / Study / Series metadata
        obj.put(DataElement::new(
            tags::PATIENT_NAME,
            VR::PN,
            PrimitiveValue::from("DEMO^CHEST_PHANTOM"),
        ));
        obj.put(DataElement::new(
            tags::PATIENT_ID,
            VR::LO,
            PrimitiveValue::from("QA-PHANTOM-001"),
        ));
        obj.put(DataElement::new(
            tags::PATIENT_SEX,
            VR::CS,
            PrimitiveValue::from("M"),
        ));
        obj.put(DataElement::new(
            tags::PATIENT_BIRTH_DATE,
            VR::DA,
            PrimitiveValue::from("19780514"),
        ));
        obj.put(DataElement::new(
            tags::INSTITUTION_NAME,
            VR::LO,
            PrimitiveValue::from("QuickAgent Medical Workbench Demo"),
        ));
        obj.put(DataElement::new(
            tags::MODALITY,
            VR::CS,
            PrimitiveValue::from("CT"),
        ));
        obj.put(DataElement::new(
            tags::STUDY_INSTANCE_UID,
            VR::UI,
            PrimitiveValue::from(study_uid),
        ));
        obj.put(DataElement::new(
            tags::SERIES_INSTANCE_UID,
            VR::UI,
            PrimitiveValue::from(series_uid),
        ));
        obj.put(DataElement::new(
            tags::SOP_CLASS_UID,
            VR::UI,
            PrimitiveValue::from(uids::CT_IMAGE_STORAGE),
        ));
        obj.put(DataElement::new(
            tags::SOP_INSTANCE_UID,
            VR::UI,
            PrimitiveValue::from(sop_uid.as_str()),
        ));
        obj.put(DataElement::new(
            tags::STUDY_DATE,
            VR::DA,
            PrimitiveValue::from(study_date),
        ));
        obj.put(DataElement::new(
            tags::STUDY_DESCRIPTION,
            VR::LO,
            PrimitiveValue::from("Thorax High-Resolution CT Phantom"),
        ));
        obj.put(DataElement::new(
            tags::SERIES_DESCRIPTION,
            VR::LO,
            PrimitiveValue::from(series_desc),
        ));
        obj.put(DataElement::new(
            tags::SERIES_NUMBER,
            VR::IS,
            PrimitiveValue::from(series_number.to_string()),
        ));
        obj.put(DataElement::new(
            tags::INSTANCE_NUMBER,
            VR::IS,
            PrimitiveValue::from((slice_idx + 1).to_string()),
        ));

        // Spatial calibration
        obj.put(DataElement::new(
            tags::PIXEL_SPACING,
            VR::DS,
            PrimitiveValue::from(format!("{SPACING_MM:.2}\\{SPACING_MM:.2}")),
        ));
        obj.put(DataElement::new(
            tags::SLICE_THICKNESS,
            VR::DS,
            PrimitiveValue::from(format!("{THICKNESS_MM:.2}")),
        ));
        obj.put(DataElement::new(
            tags::SLICE_LOCATION,
            VR::DS,
            PrimitiveValue::from(format!("{z_mm:.2}")),
        ));
        obj.put(DataElement::new(
            tags::IMAGE_POSITION_PATIENT,
            VR::DS,
            PrimitiveValue::from(format!("-172.8\\-172.8\\{z_mm:.2}")),
        ));
        obj.put(DataElement::new(
            tags::IMAGE_ORIENTATION_PATIENT,
            VR::DS,
            PrimitiveValue::from("1\\0\\0\\0\\1\\0"),
        ));

        // Image pixel module
        obj.put(DataElement::new(
            tags::SAMPLES_PER_PIXEL,
            VR::US,
            PrimitiveValue::from(1u16),
        ));
        obj.put(DataElement::new(
            tags::PHOTOMETRIC_INTERPRETATION,
            VR::CS,
            PrimitiveValue::from("MONOCHROME2"),
        ));
        obj.put(DataElement::new(
            tags::ROWS,
            VR::US,
            PrimitiveValue::from(ROWS),
        ));
        obj.put(DataElement::new(
            tags::COLUMNS,
            VR::US,
            PrimitiveValue::from(COLS),
        ));
        obj.put(DataElement::new(
            tags::BITS_ALLOCATED,
            VR::US,
            PrimitiveValue::from(16u16),
        ));
        obj.put(DataElement::new(
            tags::BITS_STORED,
            VR::US,
            PrimitiveValue::from(12u16),
        ));
        obj.put(DataElement::new(
            tags::HIGH_BIT,
            VR::US,
            PrimitiveValue::from(11u16),
        ));
        obj.put(DataElement::new(
            tags::PIXEL_REPRESENTATION,
            VR::US,
            PrimitiveValue::from(0u16),
        ));
        obj.put(DataElement::new(
            tags::RESCALE_INTERCEPT,
            VR::DS,
            PrimitiveValue::from("-1024"),
        ));
        obj.put(DataElement::new(
            tags::RESCALE_SLOPE,
            VR::DS,
            PrimitiveValue::from("1"),
        ));
        obj.put(DataElement::new(
            tags::WINDOW_CENTER,
            VR::DS,
            PrimitiveValue::from("-600"),
        ));
        obj.put(DataElement::new(
            tags::WINDOW_WIDTH,
            VR::DS,
            PrimitiveValue::from("1500"),
        ));
        obj.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OW,
            PrimitiveValue::U8(pixel_bytes.into()),
        ));

        let file_obj = obj
            .with_meta(
                FileMetaTableBuilder::new()
                    .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
                    .media_storage_sop_class_uid(uids::CT_IMAGE_STORAGE)
                    .media_storage_sop_instance_uid(sop_uid),
            )
            .context("failed to build DICOM file meta table")?;

        let file_path = out_dir.join(format!("slice_{:03}.dcm", slice_idx + 1));
        file_obj
            .write_to_file(&file_path)
            .with_context(|| format!("failed to write synthetic slice {}", file_path.display()))?;
    }

    Ok(())
}

fn sample_chest_hu(
    x: f64,
    y: f64,
    nx: f64,
    ny: f64,
    z_norm: f64,
    slice_idx: usize,
    nodule_radius_px: f64,
) -> f64 {
    // CT table below patient
    if y > 224.0 && y < 236.0 && (x - 128.0).abs() < 92.0 {
        return -150.0;
    }

    // Outer thorax contour (slightly narrower near apex)
    let scale_x = 0.88 + 0.10 * (z_norm * std::f64::consts::PI).sin();
    let scale_y = 0.68 + 0.08 * (z_norm * std::f64::consts::PI).sin();
    let body_r = (nx / scale_x).powi(2) + (ny / scale_y).powi(2);
    if body_r > 1.0 {
        return -1000.0; // outside air
    }

    // Subcutaneous fat ring vs chest wall muscle
    let mut hu = if body_r > 0.82 {
        -95.0 // fat
    } else {
        48.0 // chest wall soft tissue
    };

    // Bilateral lung fields (radiological view: patient's right is image left!)
    let lung_scale = 0.62 + 0.38 * (z_norm * std::f64::consts::PI).sin();
    let rx_r = 0.34 * lung_scale;
    let ry_r = 0.44 * lung_scale;
    let right_lung = ((nx + 0.36) / rx_r).powi(2) + ((ny + 0.03) / ry_r).powi(2);
    let left_lung = ((nx - 0.36) / rx_r).powi(2) + ((ny + 0.03) / ry_r).powi(2);

    let in_lung = right_lung < 1.0 || left_lung < 1.0;
    if in_lung {
        // Subtle bronchovascular markings inside lung parenchyma
        let vessels = ((x * 0.19 + z_norm * 4.0).sin() * (y * 0.21 - z_norm * 3.0).cos()).abs();
        hu = -830.0 + vessels * 75.0;
    }

    // Central mediastinum & heart (larger in lower slices)
    let heart_r = ((nx - 0.08 * z_norm) / (0.24 + 0.10 * z_norm)).powi(2)
        + ((ny + 0.10) / (0.25 + 0.08 * z_norm)).powi(2);
    if heart_r < 1.0 {
        hu = 48.0;
    }

    // Ascending & descending aorta (contrast-enhanced +185 HU)
    let desc_aorta = (x - 139.0).powi(2) + (y - 154.0).powi(2);
    if desc_aorta < 8.5 * 8.5 {
        hu = 185.0;
    }
    let asc_aorta = (x - 120.0).powi(2) + (y - 108.0).powi(2);
    if asc_aorta < 9.5 * 9.5 && z_norm < 0.65 {
        hu = 190.0;
    }

    // Trachea / main carina (airway -990 HU)
    if z_norm < 0.55 {
        let trachea = (x - 128.0).powi(2) + (y - 122.0).powi(2);
        if trachea < 7.0 * 7.0 {
            hu = -990.0;
        }
    }

    // Spine vertebral body (+720 HU cortex, +310 HU trabecular)
    let spine = ((x - 128.0) / 15.0).powi(2) + ((y - 176.0) / 13.0).powi(2);
    if spine < 1.0 {
        hu = if spine > 0.62 { 760.0 } else { 320.0 };
    }
    // Spinal canal
    let canal = (x - 128.0).powi(2) + (y - 190.0).powi(2);
    if canal < 5.5 * 5.5 {
        hu = 15.0;
    }

    // Sternum (+680 HU)
    let sternum = ((x - 128.0) / 11.0).powi(2) + ((y - 68.0) / 4.5).powi(2);
    if sternum < 1.0 {
        hu = 680.0;
    }

    // Bilateral ribs along chest wall (periodic in Z)
    let rib_phase = ((slice_idx as f64 * 0.9).sin()).abs();
    if rib_phase > 0.45 && body_r > 0.62 && body_r < 0.78 {
        let angle = ny.atan2(nx).abs();
        if angle > 0.35 && angle < 2.75 {
            hu = 840.0;
        }
    }

    // Right upper-lobe pulmonary nodule (image left, x=88, y=112, centered on slice 12)
    let dz = (slice_idx as f64 - 12.0) * 1.85;
    let dx = x - 88.0;
    let dy = y - 112.0;
    let dist_3d = (dx * dx + dy * dy + dz * dz).sqrt();
    if dist_3d <= nodule_radius_px {
        // Soft tissue nodule with slight core density gradient (+20..+55 HU)
        let frac = 1.0 - (dist_3d / nodule_radius_px).clamp(0.0, 1.0);
        hu = -120.0 + frac * 175.0;
    }

    // Small calcified granuloma in left lung (x=172, y=132, slices 14..16, +420 HU)
    let gdz = (slice_idx as f64 - 15.0) * 2.0;
    let gd = ((x - 172.0).powi(2) + (y - 132.0).powi(2) + gdz * gdz).sqrt();
    if gd <= 3.2 {
        hu = 420.0;
    }

    // Deterministic gentle quantum mottle noise (+/- 10 HU)
    let hash = ((x as u32).wrapping_mul(374761393)
        ^ (y as u32).wrapping_mul(668265263)
        ^ (slice_idx as u32).wrapping_mul(2147483647))
        .wrapping_mul(1274126177);
    let noise = ((hash >> 24) as f64 / 255.0 - 0.5) * 18.0;
    hu + noise
}

/// Generate a high-detail 96-slice thin-section Thoracic CT phantom (`256x256x96`, `1.25mm` XY / `2.2mm` Z)
/// featuring realistic anatomical structures for 3D Fresnel X-Ray / Exploded View visualization:
/// - Full dome-shaped bilateral lung lobes with cardiac notch & diaphragmatic dome
/// - Trachea -> Carina -> left/right main & lobar bronchial airway tree
/// - 3-level branching bilateral pulmonary vascular tree (60+ 3D vessel branches)
/// - Heart chamber silhouette + ascending/arch/descending aorta
/// - 9 pairs of slanted curved ribs + sternum + bilateral clavicles + thoracic spine with spinous processes
/// - 5 distinct focal pulmonary nodules (N01..N05: 11.1mm, 8.7mm, 7.3mm, 5.6mm, 4.7mm)
pub fn generate_hd_thorax_ct(dir: &Path) -> Result<PathBuf> {
    let s1_dir = dir.join("series_01_hd_thorax_thin");
    fs::create_dir_all(&s1_dir)?;

    const ROWS: u16 = 256;
    const COLS: u16 = 256;
    const SLICES: usize = 96;
    const SPACING_MM: f32 = 1.25;
    const Z_STEP_MM: f32 = 2.20;
    const INTERCEPT: f32 = -1024.0;

    let study_uid = "1.2.826.0.1.3680043.8.498.20261229.2001";
    let series_uid = "1.2.826.0.1.3680043.8.498.20261229.2001.1";

    // Build deterministic 3D vascular & airway segment trees in normalized thorax coordinates:
    // x in [-1, 1] (+X = patient left / image right), y in [-1, 1] (+Y = posterior / image down),
    // z in [0, 1] (0 = inferior diaphragm, 1 = superior thoracic apex).
    let airways = build_airway_tree();
    let vessels = build_pulmonary_vessel_tree();
    let nodules: [([f32; 3], f32, f32); 5] = [
        // ([nx, ny, nz], radius_mm, peak_hu) — placed cleanly in peripheral lung fields away from vessel trunks
        ([-0.46, -0.20, 0.72], 5.8, 65.0),  // N01 右肺上叶 ~11 mm
        ([0.46, -0.18, 0.68], 4.6, 55.0),   // N02 左肺上叶 ~8.7 mm
        ([-0.52, 0.20, 0.38], 3.9, 50.0),   // N03 右肺下叶 ~7.3 mm
        ([0.50, -0.16, 0.50], 3.2, 70.0),   // N04 左肺上叶 ~5.8 mm
        ([0.46, 0.22, 0.30], 2.7, 48.0),    // N05 左肺下叶 ~4.8 mm
    ];

    (0..SLICES).into_par_iter().try_for_each(|slice_idx| -> Result<()> {
        let z_norm = slice_idx as f32 / (SLICES - 1) as f32;
        let z_mm = -210.0 + slice_idx as f32 * Z_STEP_MM;
        let mut pixel_bytes = Vec::with_capacity((ROWS as usize) * (COLS as usize) * 2);

        for y in 0..ROWS {
            let ny = (y as f32 - 128.0) / 112.0;
            for x in 0..COLS {
                let nx = (x as f32 - 128.0) / 112.0;
                let hu = sample_hd_thorax_hu(
                    nx,
                    ny,
                    z_norm,
                    x as u32,
                    y as u32,
                    slice_idx as u32,
                    &airways,
                    &vessels,
                    &nodules,
                );
                let stored = (hu - INTERCEPT).round().clamp(0.0, 4095.0) as u16;
                pixel_bytes.extend_from_slice(&stored.to_le_bytes());
            }
        }

        let sop_uid = format!("{series_uid}.{}", slice_idx + 1);
        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(tags::PATIENT_NAME, VR::PN, PrimitiveValue::from("QUICKDICOM^THORAX_HD")));
        obj.put(DataElement::new(tags::PATIENT_ID, VR::LO, PrimitiveValue::from("QD-THORAX-0068")));
        obj.put(DataElement::new(tags::PATIENT_SEX, VR::CS, PrimitiveValue::from("M")));
        obj.put(DataElement::new(tags::PATIENT_BIRTH_DATE, VR::DA, PrimitiveValue::from("19800315")));
        obj.put(DataElement::new(tags::INSTITUTION_NAME, VR::LO, PrimitiveValue::from("QuickDICOM 3D Thorax Showcase")));
        obj.put(DataElement::new(tags::MODALITY, VR::CS, PrimitiveValue::from("CT")));
        obj.put(DataElement::new(tags::STUDY_INSTANCE_UID, VR::UI, PrimitiveValue::from(study_uid)));
        obj.put(DataElement::new(tags::SERIES_INSTANCE_UID, VR::UI, PrimitiveValue::from(series_uid)));
        obj.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, PrimitiveValue::from(uids::CT_IMAGE_STORAGE)));
        obj.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, PrimitiveValue::from(sop_uid.as_str())));
        obj.put(DataElement::new(tags::STUDY_DATE, VR::DA, PrimitiveValue::from("20261229")));
        obj.put(DataElement::new(tags::STUDY_DESCRIPTION, VR::LO, PrimitiveValue::from("Thorax HRCT 3D Showcase")));
        obj.put(DataElement::new(tags::SERIES_DESCRIPTION, VR::LO, PrimitiveValue::from("Chest Thin 1.25mm (96 Slices)")));
        obj.put(DataElement::new(tags::SERIES_NUMBER, VR::IS, PrimitiveValue::from("1")));
        obj.put(DataElement::new(tags::INSTANCE_NUMBER, VR::IS, PrimitiveValue::from((slice_idx + 1).to_string())));
        obj.put(DataElement::new(tags::PIXEL_SPACING, VR::DS, PrimitiveValue::from(format!("{SPACING_MM:.2}\\{SPACING_MM:.2}"))));
        obj.put(DataElement::new(tags::SLICE_THICKNESS, VR::DS, PrimitiveValue::from(format!("{Z_STEP_MM:.2}"))));
        obj.put(DataElement::new(tags::SLICE_LOCATION, VR::DS, PrimitiveValue::from(format!("{z_mm:.2}"))));
        obj.put(DataElement::new(tags::IMAGE_POSITION_PATIENT, VR::DS, PrimitiveValue::from(format!("-160.0\\-160.0\\{z_mm:.2}"))));
        obj.put(DataElement::new(tags::IMAGE_ORIENTATION_PATIENT, VR::DS, PrimitiveValue::from("1\\0\\0\\0\\1\\0")));
        obj.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(ROWS)));
        obj.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(COLS)));
        obj.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16)));
        obj.put(DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, PrimitiveValue::from("MONOCHROME2")));
        obj.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(16u16)));
        obj.put(DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(12u16)));
        obj.put(DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(11u16)));
        obj.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, PrimitiveValue::from(0u16)));
        obj.put(DataElement::new(tags::RESCALE_INTERCEPT, VR::DS, PrimitiveValue::from("-1024")));
        obj.put(DataElement::new(tags::RESCALE_SLOPE, VR::DS, PrimitiveValue::from("1")));
        obj.put(DataElement::new(tags::WINDOW_CENTER, VR::DS, PrimitiveValue::from("-600")));
        obj.put(DataElement::new(tags::WINDOW_WIDTH, VR::DS, PrimitiveValue::from("1500")));
        obj.put(DataElement::new(tags::PIXEL_DATA, VR::OW, PrimitiveValue::U8(pixel_bytes.into())));

        let file_obj = obj
            .with_meta(
                FileMetaTableBuilder::new()
                    .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
                    .media_storage_sop_class_uid(uids::CT_IMAGE_STORAGE)
                    .media_storage_sop_instance_uid(sop_uid),
            )
            .context("failed to build HD thorax DICOM meta")?;
        file_obj.write_to_file(s1_dir.join(format!("slice_{:03}.dcm", slice_idx + 1)))?;
        Ok(())
    })?;

    Ok(dir.to_path_buf())
}

#[derive(Clone, Copy)]
struct TubeSeg {
    a: [f32; 3],
    b: [f32; 3],
    r_a: f32,
    r_b: f32,
}

fn dist_to_tube(p: [f32; 3], seg: TubeSeg) -> (f32, f32) {
    let ab = [seg.b[0] - seg.a[0], seg.b[1] - seg.a[1], seg.b[2] - seg.a[2]];
    let ap = [p[0] - seg.a[0], p[1] - seg.a[1], p[2] - seg.a[2]];
    let ab_len2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let t = if ab_len2 > 1e-8 {
        ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab_len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cx = seg.a[0] + ab[0] * t;
    let cy = seg.a[1] + ab[1] * t;
    let cz = seg.a[2] + ab[2] * t;
    let dx = p[0] - cx;
    let dy = p[1] - cy;
    let dz = p[2] - cz;
    // Scale Z by 0.72 so normalized tube thickness looks physically isotropic
    let d = (dx * dx + dy * dy + (dz * 0.72) * (dz * 0.72)).sqrt();
    let r = seg.r_a + (seg.r_b - seg.r_a) * t;
    (d, r)
}

fn build_airway_tree() -> Vec<TubeSeg> {
    vec![
        // Trachea (superior apex down to carina at z = 0.64)
        TubeSeg { a: [0.00, -0.02, 0.96], b: [0.00, 0.00, 0.64], r_a: 0.056, r_b: 0.052 },
        // Right main bronchus (steeper, shorter)
        TubeSeg { a: [0.00, 0.00, 0.64], b: [-0.17, 0.02, 0.56], r_a: 0.044, r_b: 0.036 },
        // Right upper, middle, lower lobar bronchi
        TubeSeg { a: [-0.15, 0.02, 0.57], b: [-0.30, -0.02, 0.69], r_a: 0.030, r_b: 0.018 },
        TubeSeg { a: [-0.17, 0.02, 0.56], b: [-0.30, -0.10, 0.44], r_a: 0.028, r_b: 0.016 },
        TubeSeg { a: [-0.17, 0.02, 0.56], b: [-0.28, 0.10, 0.34], r_a: 0.030, r_b: 0.018 },
        // Left main bronchus (longer, slightly more horizontal)
        TubeSeg { a: [0.00, 0.00, 0.64], b: [0.20, 0.03, 0.54], r_a: 0.042, r_b: 0.034 },
        // Left upper & lower lobar bronchi
        TubeSeg { a: [0.19, 0.03, 0.55], b: [0.33, -0.04, 0.68], r_a: 0.028, r_b: 0.017 },
        TubeSeg { a: [0.20, 0.03, 0.54], b: [0.31, 0.10, 0.32], r_a: 0.028, r_b: 0.017 },
    ]
}

fn build_pulmonary_vessel_tree() -> Vec<TubeSeg> {
    let mut segs = Vec::with_capacity(72);
    for side in [-1.0f32, 1.0f32] {
        let hilum = [side * 0.16, -0.02, 0.52];
        // Primary lobar trunks fanning out toward upper, middle, and lower lobes
        let trunks: [([f32; 3], f32); 6] = [
            ([side * 0.34, -0.08, 0.72], 0.024),
            ([side * 0.40, 0.04, 0.64], 0.022),
            ([side * 0.44, -0.12, 0.48], 0.023),
            ([side * 0.42, 0.12, 0.44], 0.022),
            ([side * 0.38, -0.06, 0.28], 0.022),
            ([side * 0.36, 0.16, 0.24], 0.021),
        ];
        for (ti, &(mid, r1)) in trunks.iter().enumerate() {
            segs.push(TubeSeg {
                a: hilum,
                b: mid,
                r_a: 0.034,
                r_b: r1,
            });
            // Secondary & tertiary dichotomous sub-branches for rich organic pulmonary vascular tree
            for b in 0..3 {
                let ang = (ti as f32 * 1.15 + b as f32 * 2.09) as f32;
                let tip = [
                    (mid[0] + side * (0.14 + 0.04 * (b as f32))).clamp(-0.68, 0.68),
                    (mid[1] + ang.sin() * 0.16).clamp(-0.34, 0.34),
                    (mid[2] + (b as f32 - 1.0) * 0.09 + ang.cos() * 0.05).clamp(0.14, 0.84),
                ];
                segs.push(TubeSeg {
                    a: mid,
                    b: tip,
                    r_a: r1 * 0.85,
                    r_b: 0.011,
                });
                // Fine tertiary forks
                for f in [-1.0f32, 1.0f32] {
                    let sub = [
                        (tip[0] + side * 0.08).clamp(-0.72, 0.72),
                        (tip[1] + f * 0.09).clamp(-0.38, 0.38),
                        (tip[2] + f * 0.055).clamp(0.12, 0.86),
                    ];
                    segs.push(TubeSeg {
                        a: tip,
                        b: sub,
                        r_a: 0.011,
                        r_b: 0.0065,
                    });
                }
            }
        }
    }
    segs
}

#[allow(clippy::too_many_arguments)]
fn sample_hd_thorax_hu(
    nx: f32,
    ny: f32,
    z: f32,
    px: u32,
    py: u32,
    pz: u32,
    airways: &[TubeSeg],
    vessels: &[TubeSeg],
    nodules: &[([f32; 3], f32, f32); 5],
) -> f32 {
    // 1. Torso outer envelope (tapers slightly toward shoulders/neck at z > 0.82)
    let taper = 1.0 - 0.24 * ((z - 0.72).max(0.0) / 0.28).powi(2);
    let sx = (0.86 + 0.08 * (z * std::f32::consts::PI).sin()) * taper;
    let sy = (0.64 + 0.06 * (z * std::f32::consts::PI).sin()) * taper;
    let body_r = (nx / sx).powi(2) + (ny / sy).powi(2);
    if body_r > 1.0 {
        return -1000.0;
    }

    let mut hu: f32 = if body_r > 0.84 { -90.0 } else { 42.0 };

    // 2. Bilateral dome-shaped lung fields with cardiac notch on patient's left (+X) & diaphragm dome
    let lung_z = ((z - 0.08) / 0.82).clamp(0.0, 1.0);
    let lung_arch = if z > 0.08 && z < 0.90 {
        (lung_z * std::f32::consts::PI).sin().powf(0.68)
    } else {
        0.0
    };
    let mut in_lung = false;
    if lung_arch > 0.05 {
        let rx_r = 0.36 * lung_arch;
        let ry_r = 0.44 * lung_arch;
        // Slight lateral shift as lungs broaden inferiorly
        let cx_off = 0.34 - 0.06 * (lung_z - 0.5).max(0.0);
        let right_lung = ((nx + cx_off) / rx_r).powi(2) + ((ny - 0.02) / ry_r).powi(2);
        let left_lung = ((nx - cx_off) / (rx_r * 0.95)).powi(2) + ((ny - 0.02) / ry_r).powi(2);
        // Diaphragm dome curvature at bottom
        let diaphragm_cut = z < 0.18 && (nx * nx + ny * ny) < (0.18 - z) * 2.2;
        if !diaphragm_cut && (right_lung < 1.0 || left_lung < 1.0) {
            hu = -825.0;
            in_lung = true;
        }
    }

    // 3. Heart & great vessels (shifted slightly to patient's left +X and anterior -Y)
    let heart_d = ((nx - 0.11) / 0.25).powi(2)
        + ((ny + 0.13) / 0.24).powi(2)
        + ((z - 0.34) / 0.22).powi(2);
    if heart_d < 1.0 {
        hu = 62.0;
        in_lung = false;
    }
    // Descending thoracic aorta & aortic arch
    let desc_aorta = (nx - 0.08).powi(2) + (ny - 0.16).powi(2);
    if desc_aorta < 0.062 * 0.062 && z < 0.72 {
        hu = 175.0;
        in_lung = false;
    }
    let arch_aorta = ((nx - 0.03) / 0.11).powi(2)
        + ((ny - 0.04) / 0.14).powi(2)
        + ((z - 0.72) / 0.065).powi(2);
    if arch_aorta < 1.0 {
        hu = 180.0;
        in_lung = false;
    }

    // 4. Pulmonary vascular tree inside lungs (contrast-enhanced +155 HU)
    let p3 = [nx, ny, z];
    if in_lung {
        let mut min_ratio = 2.0f32;
        for &seg in vessels {
            // Fast Z AABB reject
            let zmin = seg.a[2].min(seg.b[2]) - 0.06;
            let zmax = seg.a[2].max(seg.b[2]) + 0.06;
            if z < zmin || z > zmax {
                continue;
            }
            let (d, r) = dist_to_tube(p3, seg);
            let ratio = d / r.max(1e-4);
            if ratio < min_ratio {
                min_ratio = ratio;
            }
        }
        if min_ratio < 1.0 {
            hu = 155.0 - min_ratio * 45.0;
        }
    }

    // 5. Trachea & Bronchial Airway tree (-985 HU lumen with thin soft-tissue wall)
    for &seg in airways {
        let zmin = seg.a[2].min(seg.b[2]) - 0.08;
        let zmax = seg.a[2].max(seg.b[2]) + 0.08;
        if z < zmin || z > zmax {
            continue;
        }
        let (d, r) = dist_to_tube(p3, seg);
        if d < r {
            hu = -985.0;
        } else if d < r * 1.24 && hu < -400.0 {
            hu = 35.0;
        }
    }

    // 6. Thoracic Skeleton: Spine, Spinous Processes, Sternum, Clavicles, 9 pairs of slanted Ribs
    let spine_body = ((nx) / 0.125).powi(2) + ((ny - 0.34) / 0.105).powi(2);
    if spine_body < 1.0 {
        // Intervertebral discs slightly lower density than cortical bone
        let disc = ((z * 11.0).fract() - 0.5).abs() > 0.42;
        hu = if disc {
            160.0
        } else if spine_body > 0.58 {
            760.0
        } else {
            380.0
        };
    }
    let spinous = ((nx) / 0.042).powi(2) + ((ny - 0.49) / 0.085).powi(2);
    if spinous < 1.0 && ((z * 11.0).fract() - 0.5).abs() < 0.36 {
        hu = 690.0;
    }
    // Sternum (anterior chest wall, z = 0.25..0.84)
    if z > 0.25 && z < 0.84 {
        let stern = (nx / 0.088).powi(2) + ((ny + 0.47 * taper) / 0.036).powi(2);
        if stern < 1.0 {
            hu = 680.0;
        }
    }
    // Bilateral Clavicles near apex (z ~ 0.86..0.92)
    if z > 0.82 && z < 0.95 {
        let clav_y = -0.34 + nx.abs() * 0.18;
        let clav_z = 0.87 + nx.abs() * 0.05;
        let d_clav = ((ny - clav_y).powi(2) + ((z - clav_z) * 0.9).powi(2)).sqrt();
        if d_clav < 0.032 && nx.abs() > 0.06 && nx.abs() < 0.58 {
            hu = 790.0;
        }
    }
    // 9 pairs of realistically slanted anatomical ribs wrapping posterior -> lateral -> anterior
    if body_r > 0.58 && body_r < 0.80 && z > 0.10 && z < 0.86 {
        let angle = ny.atan2(nx).abs(); // 0 = lateral, PI/2 = anterior/posterior
        if angle > 0.22 && angle < 2.90 && !(ny < -0.35 && nx.abs() < 0.12) {
            // Ribs slope downward anteriorly (-ny increases z phase)
            let slanted_z = z - 0.12 * ny;
            let rib_wave = (slanted_z * 9.0 * std::f32::consts::TAU).sin();
            if rib_wave > 0.42 {
                hu = 820.0;
            }
        }
    }

    // 7. Focal Pulmonary Nodules (5 distinct spherical/lobulated nodules cleanly inside lungs)
    if in_lung {
        for &(center, radius_mm, peak_hu) in nodules {
            let dx_mm = (nx - center[0]) * 112.0 * 1.25;
            let dy_mm = (ny - center[1]) * 112.0 * 1.25;
            let dz_mm = (z - center[2]) * 95.0 * 2.20;
            let dist_mm = (dx_mm * dx_mm + dy_mm * dy_mm + dz_mm * dz_mm).sqrt();
            if dist_mm <= radius_mm {
                let frac = 1.0 - (dist_mm / radius_mm).clamp(0.0, 1.0);
                hu = -110.0 + frac.powf(0.55) * (peak_hu + 110.0);
            }
        }
    }

    // Gentle deterministic CT quantum mottle
    let hash = (px.wrapping_mul(374761393)
        ^ py.wrapping_mul(668265263)
        ^ pz.wrapping_mul(2147483647))
        .wrapping_mul(1274126177);
    let noise = ((hash >> 24) as f32 / 255.0 - 0.5) * 14.0;
    hu + noise
}
