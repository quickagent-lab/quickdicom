//! Pure-Rust NIfTI-1 (`.nii` / `.nii.gz`) segmentation mask importer & sidecar ONNX model discovery.
//!
//! Allows QuickDICOM to ingest external AI 3D segmentation masks (such as TotalSegmentator v2
//! `.nii.gz` outputs or custom 1..=6 label volumes) and discover bundled sidecar `.onnx` weights
//! inside `<exe_dir>/models/` without bloating the core portable executable.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use flate2::read::GzDecoder;

use crate::anatomy::{AnatomyAnalysis, AnatomyLayer, AnatomyPartInfo, BodyRegion, DetectedNodule};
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

/// Map a TotalSegmentator v2 integer label ID (or 1..=6 QuickDICOM ID) to
/// `(parent_group, key, localized_cn_name, swatch_rgb)`.
fn map_totalsegmentator_organ(
    raw: i32,
    max_label_seen: i32,
) -> Option<(AnatomyLayer, String, String, [u8; 3])> {
    if raw <= 0 {
        return None;
    }
    if max_label_seen <= 6 {
        let layer = match raw {
            1 => AnatomyLayer::Lung,
            2 => AnatomyLayer::Vessels,
            3 => AnatomyLayer::Airways,
            4 => AnatomyLayer::Heart,
            5 => AnatomyLayer::Bone,
            _ => AnatomyLayer::Nodules,
        };
        return Some((
            layer,
            format!("mask_{raw}"),
            layer.label_cn().to_string(),
            layer.color_rgb(),
        ));
    }
    let meta = match raw {
        1 => (AnatomyLayer::Heart, "ts_spleen", "脾脏", [186, 134, 214]),
        2 => (AnatomyLayer::Heart, "ts_kidney_r", "右肾", [198, 136, 198]),
        3 => (AnatomyLayer::Heart, "ts_kidney_l", "左肾", [198, 136, 198]),
        4 => (AnatomyLayer::Heart, "ts_gallbladder", "胆囊", [148, 204, 152]),
        5 => (AnatomyLayer::Heart, "ts_liver", "肝脏", [206, 138, 172]),
        6 => (AnatomyLayer::Heart, "ts_stomach", "胃", [212, 168, 146]),
        7 => (AnatomyLayer::Heart, "ts_pancreas", "胰腺", [214, 184, 132]),
        10 => (AnatomyLayer::Lung, "ts_lung_lu", "左肺上叶", [130, 210, 244]),
        11 => (AnatomyLayer::Lung, "ts_lung_ll", "左肺下叶", [96, 182, 236]),
        12 => (AnatomyLayer::Lung, "ts_lung_ru", "右肺上叶", [117, 201, 238]),
        13 => (AnatomyLayer::Lung, "ts_lung_rm", "右肺中叶", [102, 186, 232]),
        14 => (AnatomyLayer::Lung, "ts_lung_rl", "右肺下叶", [86, 174, 240]),
        15 => (AnatomyLayer::Airways, "ts_esophagus", "食管", [210, 176, 226]),
        16 => (AnatomyLayer::Airways, "ts_trachea", "气管与支气管", [242, 236, 226]),
        17 => (AnatomyLayer::Heart, "ts_thyroid", "甲状腺", [206, 152, 224]),
        25..=50 => (AnatomyLayer::Bone, "ts_spine", "脊柱椎体", [168, 186, 210]),
        51 => (AnatomyLayer::Vessels, "ts_pulmonary_artery", "肺动脉", [236, 82, 104]),
        52 => (AnatomyLayer::Heart, "ts_heart", "心脏", [228, 92, 102]),
        53 => (AnatomyLayer::Heart, "ts_aorta", "主动脉", [234, 102, 118]),
        54..=58 | 62 | 63 => (AnatomyLayer::Heart, "ts_great_vessels", "腔静脉与弓上大血管", [186, 92, 146]),
        59..=61 | 64..=68 => (AnatomyLayer::Vessels, "ts_pulmonary_vein", "肺静脉", [244, 108, 128]),
        69..=74 => (AnatomyLayer::Bone, "ts_shoulder_arms", "锁骨与肩胛肱骨", [160, 178, 204]),
        75..=79 => (AnatomyLayer::Bone, "ts_pelvis", "骨盆与股骨", [164, 182, 208]),
        90..=115 => (AnatomyLayer::Bone, "ts_ribs", "肋骨", [148, 168, 194]),
        116 => (AnatomyLayer::Bone, "ts_sternum", "胸骨", [156, 176, 202]),
        117 => (AnatomyLayer::Bone, "ts_costal_cartilage", "肋软骨", [170, 192, 214]),
        200..=255 => (AnatomyLayer::Nodules, "ts_lesion", "标注病灶", [16, 225, 152]),
        _ => (AnatomyLayer::Heart, "ts_other", "其他器官", [186, 152, 216]),
    };
    Some((meta.0, format!("{}_{raw}", meta.1), meta.2.to_string(), meta.3))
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
    let mut part_labels = vec![0u8; total];
    let mut lung_envelope = vec![0u8; total];

    // Group raw labels by semantic key so e.g. 24 individual ribs aggregate cleanly into one "肋骨" part
    // while distinct organs (5 lung lobes, liver, spleen, aorta, heart, spine, sternum...) stay distinct!
    let mut key_to_pid: BTreeMap<String, (u8, AnatomyLayer, String, [u8; 3], usize)> = BTreeMap::new();
    let mut next_pid = 1u8;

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
                let dst = (z * ny + y) * nx + x;
                if let Some((layer, raw_key, name_cn, color_rgb)) =
                    map_totalsegmentator_organ(raw, max_label)
                {
                    let group_key = raw_key
                        .rsplit_once('_')
                        .filter(|(base, _)| matches!(*base, "ts_ribs" | "ts_spine" | "ts_pelvis" | "ts_shoulder_arms" | "ts_great_vessels" | "ts_pulmonary_vessel"))
                        .map(|(base, _)| base.to_string())
                        .unwrap_or(raw_key);
                    let entry = key_to_pid.entry(group_key).or_insert_with(|| {
                        let pid = next_pid.min(63);
                        if next_pid < 63 {
                            next_pid += 1;
                        }
                        (pid, layer, name_cn, color_rgb, 0)
                    });
                    entry.4 += 1;
                    labels[dst] = layer as u8;
                    part_labels[dst] = entry.0;
                    if layer == AnatomyLayer::Lung {
                        lung_envelope[dst] = 1;
                    }
                }
            }
        }
    }

    let mut parts: Vec<AnatomyPartInfo> = key_to_pid
        .into_iter()
        .map(|(key, (part_id, group, name_cn, color_rgb, voxel_count))| AnatomyPartInfo {
            part_id,
            key,
            group,
            name_cn,
            voxel_count,
            default_opacity: group.default_opacity(),
            color_rgb,
        })
        .collect();
    parts.sort_by_key(|p| (p.group.index(), p.part_id));

    let has_lung = parts.iter().any(|p| p.group == AnatomyLayer::Lung);
    let has_abdomen = parts
        .iter()
        .any(|p| matches!(p.key.as_str(), "ts_liver_5" | "ts_spleen_1" | "ts_kidney_r_2" | "ts_kidney_l_3"));
    let body_region = match (has_lung, has_abdomen) {
        (true, true) => BodyRegion::ThoraxAbdomen,
        (true, false) => BodyRegion::Thorax,
        (false, true) => BodyRegion::Abdomen,
        (false, false) => BodyRegion::General,
    };

    Ok(AnatomyAnalysis {
        nx,
        ny,
        nz,
        spacing,
        midline_norm_x: 0.5,
        body_region,
        labels,
        part_labels,
        parts,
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
        assert_eq!(analysis.parts.len(), 4);
    }
}
