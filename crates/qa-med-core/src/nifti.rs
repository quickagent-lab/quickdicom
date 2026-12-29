//! Pure-Rust NIfTI-1 (`.nii` / `.nii.gz`) segmentation mask importer & sidecar ONNX model discovery.
//!
//! Allows QuickDICOM to ingest external AI 3D segmentation masks (such as TotalSegmentator v2
//! `.nii.gz` outputs or custom 1..=6 label volumes) and discover bundled sidecar `.onnx` weights
//! inside `<exe_dir>/models/` without bloating the core portable executable.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use flate2::read::GzDecoder;

use crate::anatomy::{AnatomyAnalysis, AnatomyLayer, DetectedNodule};
use crate::volume3d::Volume3d;

/// Inventory of sidecar AI segmentation models found next to the executable (`models/`).
#[derive(Debug, Clone, Default)]
pub struct SidecarModelInventory {
    pub models_dir: Option<PathBuf>,
    pub onnx_files: Vec<PathBuf>,
    pub remote_segment_url: Option<String>,
}

impl SidecarModelInventory {
    pub fn summary_cn(&self) -> String {
        if !self.onnx_files.is_empty() {
            let names: Vec<String> = self
                .onnx_files
                .iter()
                .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
                .take(3)
                .collect();
            format!("检测到本地 ONNX 权重（{}）", names.join(", "))
        } else if let Some(ref url) = self.remote_segment_url {
            format!("已配置内网精细分割服务（{url}）")
        } else {
            "内置纯 Rust 实时重建（支持导入 TotalSegmentator .nii.gz 掩码或将 .onnx 权重放进同目录 models/）".into()
        }
    }
}

/// Inspect `<exe_dir>/models/` and user config directory for bundled `.onnx` weights or
/// `segment_server.json` (used for optional TotalSegmentator GPU microservice integration).
pub fn discover_sidecar_models() -> SidecarModelInventory {
    let mut inv = SidecarModelInventory::default();
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        dirs.push(parent.join("models"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.join("models"));
    }
    for dir in dirs {
        if !dir.is_dir() {
            continue;
        }
        inv.models_dir = Some(dir.clone());
        if let Ok(entries) = fs::read_dir(&dir) {
            for ent in entries.flatten() {
                let p = ent.path();
                if p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
                {
                    inv.onnx_files.push(p);
                }
            }
        }
        let srv_cfg = dir.join("segment_server.json");
        if let Ok(txt) = fs::read_to_string(&srv_cfg)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt)
            && let Some(url) = val["url"].as_str().map(str::trim).filter(|s| !s.is_empty())
        {
            inv.remote_segment_url = Some(url.to_string());
        }
        if !inv.onnx_files.is_empty() || inv.remote_segment_url.is_some() {
            break;
        }
    }
    inv.onnx_files.sort();
    inv
}

/// Map TotalSegmentator v2 standard integer label IDs (or direct `1..=6` QuickDICOM IDs)
/// into `AnatomyLayer as u8`.
fn map_external_label_to_layer(raw: i32, max_label_seen: i32) -> u8 {
    if raw <= 0 {
        return 0;
    }
    // Direct QuickDICOM 1..=6 label volume
    if max_label_seen <= 6 {
        return (raw as u8).clamp(1, 6);
    }
    // TotalSegmentator v2 standard 117-class thorax IDs:
    // 10..=14: lung lobes (LU, LL, RU, RM, RL)
    // 15: trachea / airway
    // 51..=68: heart & great vessels (heart, aorta, IVC, SVC, pulmonary_vein, brachiocephalic, etc.)
    // 69..=74: pulmonary_artery / iliac / etc.
    // 25..=50, 75..=117: vertebrae, ribs, sternum, clavicula, scapula, humerus
    match raw {
        10..=14 => AnatomyLayer::Lung as u8,
        15 => AnatomyLayer::Airways as u8,
        52 | 53 | 54 | 55 | 56 | 57 | 58 | 62 | 63 => AnatomyLayer::Heart as u8,
        51 | 61 | 64 | 65 | 66 => AnatomyLayer::Vessels as u8,
        25..=50 | 69..=117 => AnatomyLayer::Bone as u8,
        // Nodules / lesions if annotated at high ID (>= 200)
        200..=255 => AnatomyLayer::Nodules as u8,
        _ => AnatomyLayer::Heart as u8,
    }
}

/// Load a `.nii` or `.nii.gz` 3D integer segmentation mask and resample it onto `vol`
/// to produce a drop-in `AnatomyAnalysis` (preserving detected nodules when mask has none).
pub fn import_nifti_segmentation(
    path: &Path,
    vol: &Volume3d,
    fallback_nodules: &[DetectedNodule],
) -> Result<AnatomyAnalysis> {
    let mut raw_bytes = Vec::new();
    let file = File::open(path)
        .with_context(|| format!("无法打开分割掩码文件：{}", path.display()))?;
    let is_gz = path
        .to_string_lossy()
        .to_ascii_lowercase()
        .ends_with(".gz");
    if is_gz {
        let mut dec = GzDecoder::new(file);
        dec.read_to_end(&mut raw_bytes)
            .with_context(|| format!("解压 .nii.gz 失败：{}", path.display()))?;
    } else {
        let mut f = file;
        f.read_to_end(&mut raw_bytes)?;
    }
    if raw_bytes.len() < 348 {
        bail!("无效的 NIfTI 文件（头长度不足 348 字节）");
    }

    let sizeof_hdr_le = i32::from_le_bytes(raw_bytes[0..4].try_into().unwrap());
    let sizeof_hdr_be = i32::from_be_bytes(raw_bytes[0..4].try_into().unwrap());
    let big_endian = if sizeof_hdr_le == 348 {
        false
    } else if sizeof_hdr_be == 348 {
        true
    } else {
        bail!("仅支持标准 NIfTI-1 格式（sizeof_hdr != 348）");
    };

    let read_i16 = |off: usize| -> i16 {
        let b: [u8; 2] = raw_bytes[off..off + 2].try_into().unwrap();
        if big_endian { i16::from_be_bytes(b) } else { i16::from_le_bytes(b) }
    };
    let read_f32 = |off: usize| -> f32 {
        let b: [u8; 4] = raw_bytes[off..off + 4].try_into().unwrap();
        if big_endian { f32::from_be_bytes(b) } else { f32::from_le_bytes(b) }
    };

    let ndim = read_i16(40);
    if ndim < 3 {
        bail!("NIfTI 掩码维度需 >= 3（当前为 {ndim}D）");
    }
    let sx = read_i16(42).max(1) as usize;
    let sy = read_i16(44).max(1) as usize;
    let sz = read_i16(46).max(1) as usize;
    let datatype = read_i16(70);
    let vox_offset = (read_f32(108).round() as usize).max(348);

    if vox_offset >= raw_bytes.len() {
        bail!("NIfTI 像素偏移越界 ({vox_offset} >= {})", raw_bytes.len());
    }
    let payload = &raw_bytes[vox_offset..];
    let src_total = sx.saturating_mul(sy).saturating_mul(sz);

    let mut src_labels = Vec::with_capacity(src_total);
    let mut max_label = 0i32;
    match datatype {
        2 => {
            // DT_UINT8
            if payload.len() < src_total {
                bail!("NIfTI UINT8 数据长度不足");
            }
            for &b in &payload[..src_total] {
                let v = b as i32;
                max_label = max_label.max(v);
                src_labels.push(v);
            }
        }
        4 | 512 => {
            // DT_INT16 / DT_UINT16
            if payload.len() < src_total * 2 {
                bail!("NIfTI 16-bit 数据长度不足");
            }
            for chunk in payload[..src_total * 2].chunks_exact(2) {
                let b: [u8; 2] = chunk.try_into().unwrap();
                let v = if datatype == 4 {
                    (if big_endian { i16::from_be_bytes(b) } else { i16::from_le_bytes(b) }) as i32
                } else {
                    (if big_endian { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) }) as i32
                };
                max_label = max_label.max(v);
                src_labels.push(v);
            }
        }
        8 | 768 => {
            // DT_INT32 / DT_UINT32
            if payload.len() < src_total * 4 {
                bail!("NIfTI 32-bit 数据长度不足");
            }
            for chunk in payload[..src_total * 4].chunks_exact(4) {
                let b: [u8; 4] = chunk.try_into().unwrap();
                let v = if big_endian { i32::from_be_bytes(b) } else { i32::from_le_bytes(b) };
                max_label = max_label.max(v);
                src_labels.push(v);
            }
        }
        16 => {
            // DT_FLOAT32
            if payload.len() < src_total * 4 {
                bail!("NIfTI FLOAT32 数据长度不足");
            }
            for chunk in payload[..src_total * 4].chunks_exact(4) {
                let b: [u8; 4] = chunk.try_into().unwrap();
                let f = if big_endian { f32::from_be_bytes(b) } else { f32::from_le_bytes(b) };
                let v = f.round() as i32;
                max_label = max_label.max(v);
                src_labels.push(v);
            }
        }
        other => bail!("暂不支持的 NIfTI 数据类型代码：{other}"),
    }

    // Resample onto our analysis working grid (`<= 256` XY, matching `analyze_thorax_anatomy`)
    let stride_xy = if vol.nx >= 420 { 2usize } else { 1usize };
    let nx = (vol.nx + stride_xy - 1) / stride_xy;
    let ny = (vol.ny + stride_xy - 1) / stride_xy;
    let nz = vol.nz;
    let spacing = [
        vol.spacing[0] * stride_xy as f32,
        vol.spacing[1] * stride_xy as f32,
        vol.spacing[2],
    ];
    let total = nx * ny * nz;
    let mut labels = vec![0u8; total];
    let mut lung_envelope = vec![0u8; total];

    for z in 0..nz {
        let sz_i = ((z as f32 / (nz.saturating_sub(1).max(1) as f32)) * (sz - 1) as f32)
            .round() as usize;
        for y in 0..ny {
            let sy_i = ((y as f32 / (ny.saturating_sub(1).max(1) as f32)) * (sy - 1) as f32)
                .round() as usize;
            for x in 0..nx {
                let sx_i = ((x as f32 / (nx.saturating_sub(1).max(1) as f32)) * (sx - 1) as f32)
                    .round() as usize;
                let raw = src_labels[(sz_i * sy + sy_i) * sx + sx_i];
                let mapped = map_external_label_to_layer(raw, max_label);
                let dst = (z * ny + y) * nx + x;
                labels[dst] = mapped;
                if mapped == AnatomyLayer::Lung as u8 {
                    lung_envelope[dst] = 1;
                }
            }
        }
    }

    Ok(AnatomyAnalysis {
        nx,
        ny,
        nz,
        spacing,
        midline_norm_x: 0.5,
        labels,
        lung_envelope,
        nodules: fallback_nodules.to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;

    #[test]
    fn imports_gzipped_nifti_totalsegmentator_mask() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("thorax_seg.nii.gz");
        let mut hdr = vec![0u8; 352];
        hdr[0..4].copy_from_slice(&348i32.to_le_bytes());
        hdr[40..42].copy_from_slice(&3i16.to_le_bytes());
        hdr[42..44].copy_from_slice(&8i16.to_le_bytes());
        hdr[44..46].copy_from_slice(&8i16.to_le_bytes());
        hdr[46..48].copy_from_slice(&4i16.to_le_bytes());
        hdr[70..72].copy_from_slice(&2i16.to_le_bytes()); // UINT8
        hdr[108..112].copy_from_slice(&352.0f32.to_le_bytes());

        let mut data = vec![0u8; 8 * 8 * 4];
        data[0] = 10; // TotalSegmentator lung lobe
        data[1] = 15; // trachea
        data[2] = 51; // pulmonary vessel
        data[3] = 28; // rib/bone

        let f = File::create(&path).unwrap();
        let mut enc = GzEncoder::new(f, Compression::fast());
        enc.write_all(&hdr).unwrap();
        enc.write_all(&data).unwrap();
        enc.finish().unwrap();

        let ws = crate::workspace::MedicalWorkspace::new();
        ws.load_demo_phantom(dir.path()).unwrap();
        let (_, vol) = ws.volume_for_series(None).unwrap();
        let analysis = import_nifti_segmentation(&path, &vol, &[]).unwrap();
        assert_eq!(analysis.labels[0], AnatomyLayer::Lung as u8);
        assert!(analysis.labels.iter().any(|&l| l == AnatomyLayer::Airways as u8));
        assert!(analysis.labels.iter().any(|&l| l == AnatomyLayer::Vessels as u8));
        assert!(analysis.labels.iter().any(|&l| l == AnatomyLayer::Bone as u8));
        assert_eq!(analysis.lung_envelope[0], 1);
    }
}
