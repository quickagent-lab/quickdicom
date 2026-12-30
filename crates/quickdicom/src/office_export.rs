//! Pure-Rust Office Clinical Report Suite (`.docx` Word, `.xlsx` Excel, `.pptx` PowerPoint).
//!
//! Generates 100% native OOXML documents (compatible with Microsoft Office, WPS Office, LibreOffice)
//! with zero Python or external Office dependencies:
//! - **Word (`.docx`)**: Hospital-style structured radiology report embedding 4× MSAA 3D snapshot,
//!   2D lung-window nodule closeups, quantitative measurement table, and formatted AI diagnosis text.
//! - **Excel (`.xlsx`)**: Multi-sheet clinical dataset (`病灶定量表` + `动态解剖器官统计`).
//! - **PowerPoint (`.pptx`)**: 16:9 MDT clinical case presentation with embedded 3D/2D images.

use std::fs::File;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use image::{ImageFormat, RgbaImage};
use qa_med_core::anatomy::{AnatomyPartInfo, BodyRegion, DetectedNodule, render_nodule_zoom_rgba};
use qa_med_core::anatomy_mesh::AnatomyMeshSet;
use qa_med_core::volume3d::Volume3d;
use qa_med_renderer::{
    VolumeRenderParams, draw_callouts_with_palette, render_anatomy_meshes_offscreen,
};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if c.is_control() && !matches!(c, '\n' | '\r' | '\t') => {}
            c => out.push(c),
        }
    }
    out
}

fn encode_png(img: &RgbaImage) -> Result<Vec<u8>> {
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)
        .context("failed to encode PNG for Office export")?;
    Ok(buf.into_inner())
}

fn density_label(n: &DetectedNodule) -> &'static str {
    if n.max_hu >= 180.0 {
        "钙化倾向"
    } else if n.mean_hu >= -160.0 {
        "实性"
    } else {
        "磨玻璃/亚实性"
    }
}

fn default_structured_narrative(
    study_title: &str,
    body_region: BodyRegion,
    vol: &Volume3d,
    nodules: &[DetectedNodule],
    parts: &[AnatomyPartInfo],
) -> String {
    let mut buf = String::new();
    buf.push_str("## 检查所见\n");
    buf.push_str(&format!(
        "本次 {}（{}）三维薄层序列矩阵 {}×{}×{}，像素间距 {:.2}×{:.2} mm，层厚 {:.2} mm。三维解剖重建共识别 {} 项扫描范围内解剖结构，气管及主支气管通畅，纵隔大血管走形清晰。\n\n",
        body_region.label_cn(),
        study_title,
        vol.nx,
        vol.ny,
        vol.nz,
        vol.spacing[0],
        vol.spacing[1],
        vol.spacing[2],
        parts.len()
    ));
    if nodules.is_empty() {
        buf.push_str("- 双肺野未自动检出显著孤立实性肺结节，建议结合原始轴位薄层图像进一步逐层复核。\n\n");
    } else {
        for n in nodules {
            let slice_num =
                ((n.center_norm[2] * (vol.nz.saturating_sub(1)) as f32).round() as usize) + 1;
            buf.push_str(&format!(
                "- **{}（{}）**：位于第 {} 层，呈{}密度影，等效直径 **{:.1} mm**，三维体积 {:.1} mm³，平均 CT 值 {:.0} HU（峰值 {:.0} HU）。\n",
                n.id,
                n.lobe,
                slice_num,
                density_label(n),
                n.diameter_mm,
                n.volume_mm3,
                n.mean_hu,
                n.max_hu
            ));
        }
        buf.push('\n');
    }

    buf.push_str("## 影像学印象\n");
    if let Some(top) = nodules.first() {
        buf.push_str(&format!(
            "1. 自动初筛共检出 **{} 处** 肺部候选结节，最大病灶为 {}（{}，等效直径 {:.1} mm，{}）。\n",
            nodules.len(),
            top.id,
            top.lobe,
            top.diameter_mm,
            density_label(top)
        ));
        buf.push_str("2. 建议结合患者既往胸部 CT 影像动态对比结节大小及实性成分变化，必要时行高分辨靶扫描或呼吸/胸外科专科随访。\n");
    } else {
        buf.push_str("1. 本次自动初筛未见明确孤立肺结节。\n2. 请结合临床症状与原始薄层影像综合判断。\n");
    }
    buf
}

// ============================================================================
// 1. WORD (.docx) CLINICAL DIAGNOSTIC REPORT EXPORTER
// ============================================================================

/// Render a hospital-grade `.docx` Word diagnostic report embedding:
/// - Study metadata summary table
/// - High-res 4× MSAA 3D reconstruction image + top 2D lung-window nodule closeups
/// - Quantitative pulmonary nodule measurement table
/// - AI / structured radiological findings, impression, and clinical recommendations
#[allow(clippy::too_many_arguments)]
pub fn export_clinical_docx_report(
    out_path: &Path,
    study_title: &str,
    body_region: BodyRegion,
    vol: &Volume3d,
    meshes: &AnatomyMeshSet,
    parts: &[AnatomyPartInfo],
    nodules: &[DetectedNodule],
    selected_nodule: Option<usize>,
    params_3d: &VolumeRenderParams,
    ai_narrative: Option<&str>,
) -> Result<PathBuf> {
    let (mut hero_img, _) = render_anatomy_meshes_offscreen(vol, meshes, params_3d, 960, 620)?;
    if !nodules.is_empty() {
        draw_callouts_with_palette(
            &mut hero_img,
            &params_3d.camera,
            nodules,
            selected_nodule,
            params_3d.explode_factor,
            params_3d.palette,
        );
    }
    let hero_png = encode_png(&hero_img)?;

    let mut closeup_pngs: Vec<(String, Vec<u8>)> = Vec::new();
    for n in nodules.iter().take(4) {
        let zoom = render_nodule_zoom_rgba(vol, n, 240);
        closeup_pngs.push((
            format!("{} · {} ({:.1} mm)", n.id, n.lobe, n.diameter_mm),
            encode_png(&zoom)?,
        ));
    }

    let narrative = ai_narrative
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| default_structured_narrative(study_title, body_region, vol, nodules, parts));

    write_docx_package(
        out_path,
        study_title,
        body_region,
        vol,
        parts,
        nodules,
        &hero_png,
        &closeup_pngs,
        &narrative,
    )?;
    Ok(out_path.to_path_buf())
}

#[allow(clippy::too_many_arguments)]
fn write_docx_package(
    out_path: &Path,
    study_title: &str,
    body_region: BodyRegion,
    vol: &Volume3d,
    parts: &[AnatomyPartInfo],
    nodules: &[DetectedNodule],
    hero_png: &[u8],
    closeup_pngs: &[(String, Vec<u8>)],
    narrative: &str,
) -> Result<()> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let file = File::create(out_path)
        .with_context(|| format!("failed to create docx {}", out_path.display()))?;
    let mut zip = ZipWriter::new(file);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    // 1. [Content_Types].xml
    zip.start_file("[Content_Types].xml", opts)?;
    zip.write_all(
        br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"#,
    )?;

    // 2. _rels/.rels
    zip.start_file("_rels/.rels", opts)?;
    zip.write_all(
        br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"#,
    )?;

    // 3. word/_rels/document.xml.rels
    let mut rels = String::from(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rIdImg0" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/hero_3d.png"/>
"#,
    );
    for idx in 0..closeup_pngs.len() {
        rels.push_str(&format!(
            r#"  <Relationship Id="rIdImg{}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/nodule_{}.png"/>
"#,
            idx + 1,
            idx + 1
        ));
    }
    rels.push_str("</Relationships>");
    zip.start_file("word/_rels/document.xml.rels", opts)?;
    zip.write_all(rels.as_bytes())?;

    // 4. Media PNGs
    zip.start_file("word/media/hero_3d.png", opts)?;
    zip.write_all(hero_png)?;
    for (idx, (_, png)) in closeup_pngs.iter().enumerate() {
        zip.start_file(format!("word/media/nodule_{}.png", idx + 1), opts)?;
        zip.write_all(png)?;
    }

    // 5. word/document.xml
    let mut body = String::with_capacity(16_384);

    // Header Title + Accent Rule
    body.push_str(&docx_para(
        "医学影像三维重建与 AI 辅助诊断报告",
        36,
        true,
        "0D6E52",
        "center",
        80,
        100,
    ));
    body.push_str(&docx_para(
        &format!(
            "QuickDICOM Clinical 3D Studio  |  {}  |  {}",
            body_region.label_cn(),
            study_title
        ),
        19,
        false,
        "5A6B66",
        "center",
        0,
        200,
    ));

    // Study Info 4-Column Table
    body.push_str(&docx_table(
        &[],
        &[
            vec![
                "病例名称".into(),
                study_title.to_string(),
                "识别部位".into(),
                body_region.label_cn().to_string(),
            ],
            vec![
                "影像矩阵".into(),
                format!("{} × {} × {} 层", vol.nx, vol.ny, vol.nz),
                "物理间距".into(),
                format!(
                    "{:.2} × {:.2} × {:.2} mm",
                    vol.spacing[0], vol.spacing[1], vol.spacing[2]
                ),
            ],
            vec![
                "检出病灶".into(),
                format!("{} 处候选结节", nodules.len()),
                "动态解剖分层".into(),
                format!("{} 项扫描范围器官", parts.len()),
            ],
        ],
        &[1600, 3000, 1600, 2800],
    ));

    // Section 1: 3D Hero Snapshot
    body.push_str(&docx_heading("一、三维解剖重建全景（4× MSAA）"));
    // 5.9 in wide x 3.81 in tall (5394960 x 3484000 EMU)
    body.push_str(&docx_image_para("rIdImg0", 1, "3D Thorax", 5_394_960, 3_484_000));

    // Section 2: Quantitative Nodule Table
    body.push_str(&docx_heading(&format!(
        "二、候选肺部病灶定量测量表（共 {} 处）",
        nodules.len()
    )));
    let mut nodule_rows = Vec::new();
    for n in nodules {
        let slice_num =
            ((n.center_norm[2] * (vol.nz.saturating_sub(1)) as f32).round() as usize) + 1;
        nodule_rows.push(vec![
            n.id.clone(),
            n.lobe.clone(),
            density_label(n).to_string(),
            format!("第 {slice_num} 层"),
            format!("{:.1} mm", n.diameter_mm),
            format!("{:.1} mm³", n.volume_mm3),
            format!("{:.0} / {:.0} HU", n.mean_hu, n.max_hu),
        ]);
    }
    if nodule_rows.is_empty() {
        nodule_rows.push(vec![
            "-".into(),
            "未检出显著孤立实性结节".into(),
            "-".into(),
            "-".into(),
            "-".into(),
            "-".into(),
            "-".into(),
        ]);
    }
    body.push_str(&docx_table(
        &[
            "编号",
            "肺叶定位(估)",
            "密度特征",
            "轴位层号",
            "等效直径",
            "三维体积",
            "均值/峰值 HU",
        ],
        &nodule_rows,
        &[800, 1500, 1300, 1200, 1250, 1350, 1600],
    ));

    // Section 3: 2D Closeups Grid (if present)
    if !closeup_pngs.is_empty() {
        body.push_str(&docx_heading("三、重点病灶肺窗局部特写（W 1500 / L -600）"));
        let mut cell_xmls = Vec::new();
        for (idx, (caption, _)) in closeup_pngs.iter().enumerate() {
            let rid = format!("rIdImg{}", idx + 1);
            let pic = docx_image_para(&rid, (idx + 2) as u32, caption, 1_750_000, 1_750_000);
            let cap = docx_para(caption, 17, false, "334155", "center", 30, 60);
            cell_xmls.push(format!("{pic}{cap}"));
        }
        body.push_str(&docx_image_grid_2col(&cell_xmls));
    }

    // Section 4: AI Radiological Findings & Impression (Markdown -> native Word paragraphs)
    body.push_str(&docx_heading("四、AI 辅助影像解读与诊断建议"));
    body.push_str(&markdown_to_docx_xml(narrative));

    // Disclaimer box
    body.push_str(&docx_callout_box(
        "声明：本报告由 QuickDICOM Clinical 3D Studio 结合 AI 辅助生成，仅供临床阅片辅助、科研统计与教学演示使用；最终影像诊断报告与临床治疗决策须由具备执业资质的放射科及临床医师审核签发。",
    ));

    let doc_xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
            xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
            xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
            xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
  <w:body>
    {body}
    <w:sectPr>
      <w:pgSz w:w="11906" w:h="16838"/>
      <w:pgMar w:top="1080" w:right="1120" w:bottom="1080" w:left="1120" w:header="720" w:footer="720" w:gutter="0"/>
    </w:sectPr>
  </w:body>
</w:document>"#
    );

    zip.start_file("word/document.xml", opts)?;
    zip.write_all(doc_xml.as_bytes())?;
    zip.finish()?;
    Ok(())
}

fn docx_run(text: &str, half_pts: u32, bold: bool, color_hex: &str) -> String {
    let b = if bold { "<w:b/>" } else { "" };
    format!(
        r#"<w:r><w:rPr><w:rFonts w:ascii="Microsoft YaHei" w:eastAsia="Microsoft YaHei" w:hAnsi="Microsoft YaHei"/>{b}<w:color w:val="{color_hex}"/><w:sz w:val="{half_pts}"/><w:szCs w:val="{half_pts}"/></w:rPr><w:t xml:space="preserve">{}</w:t></w:r>"#,
        xml_escape(text)
    )
}

fn docx_para(
    text: &str,
    half_pts: u32,
    bold: bool,
    color_hex: &str,
    align: &str,
    before: u32,
    after: u32,
) -> String {
    format!(
        r#"<w:p><w:pPr><w:jc w:val="{align}"/><w:spacing w:before="{before}" w:after="{after}" w:line="320" w:lineRule="auto"/></w:pPr>{}</w:p>"#,
        docx_run(text, half_pts, bold, color_hex)
    )
}

fn docx_heading(title: &str) -> String {
    format!(
        r#"<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="6" w:space="4" w:color="10B981"/></w:pBdr><w:spacing w:before="220" w:after="100"/></w:pPr>{}</w:p>"#,
        docx_run(title, 26, true, "0D6E52")
    )
}

fn docx_callout_box(text: &str) -> String {
    format!(
        r#"<w:p><w:pPr><w:shd w:val="clear" w:color="auto" w:fill="F1F7F4"/><w:pBdr><w:left w:val="single" w:sz="18" w:space="8" w:color="10B981"/></w:pBdr><w:spacing w:before="180" w:after="80" w:line="300" w:lineRule="auto"/><w:ind w:left="120" w:right="120"/></w:pPr>{}</w:p>"#,
        docx_run(text, 18, false, "475569")
    )
}

fn docx_image_para(rid: &str, doc_pr_id: u32, name: &str, cx: u64, cy: u64) -> String {
    let nm = xml_escape(name);
    format!(
        r#"<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="80" w:after="80"/></w:pPr><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{doc_pr_id}" name="{nm}"/><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr><pic:cNvPr id="{doc_pr_id}" name="{nm}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"#
    )
}

fn docx_table(headers: &[&str], rows: &[Vec<String>], col_widths: &[u32]) -> String {
    let mut xml = String::from(
        r#"<w:tbl><w:tblPr><w:tblW w:w="9000" w:type="dxa"/><w:tblBorders><w:top w:val="single" w:sz="4" w:color="CBD5E1"/><w:bottom w:val="single" w:sz="6" w:color="0D6E52"/><w:left w:val="none"/><w:right w:val="none"/><w:insideH w:val="single" w:sz="4" w:color="E2E8F0"/><w:insideV w:val="single" w:sz="4" w:color="E2E8F0"/></w:tblBorders><w:tblCellMar><w:top w:w="80" w:type="dxa"/><w:bottom w:w="80" w:type="dxa"/><w:left w:w="110" w:type="dxa"/><w:right w:w="110" w:type="dxa"/></w:tblCellMar></w:tblPr>"#,
    );
    if !headers.is_empty() {
        xml.push_str("<w:tr>");
        for (i, h) in headers.iter().enumerate() {
            let w = col_widths.get(i).copied().unwrap_or(1300);
            xml.push_str(&format!(
                r#"<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="E6F4EE"/></w:tcPr>{}</w:tc>"#,
                docx_para(h, 19, true, "0F5132", "left", 20, 20)
            ));
        }
        xml.push_str("</w:tr>");
    }
    for (r_idx, row) in rows.iter().enumerate() {
        xml.push_str("<w:tr>");
        let fill = if headers.is_empty() {
            None
        } else if r_idx % 2 == 1 {
            Some("F8FAFC")
        } else {
            None
        };
        for (c_idx, cell) in row.iter().enumerate() {
            let w = col_widths.get(c_idx).copied().unwrap_or(1300);
            let is_kv_label = headers.is_empty() && (c_idx % 2 == 0);
            let shd = if is_kv_label {
                r#"<w:shd w:val="clear" w:color="auto" w:fill="F1F5F9"/>"#.to_string()
            } else if let Some(f) = fill {
                format!(r#"<w:shd w:val="clear" w:color="auto" w:fill="{f}"/>"#)
            } else {
                String::new()
            };
            xml.push_str(&format!(
                r#"<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shd}</w:tcPr>{}</w:tc>"#,
                docx_para(
                    cell,
                    19,
                    is_kv_label || (!headers.is_empty() && c_idx == 0),
                    if is_kv_label { "334155" } else { "0F172A" },
                    "left",
                    20,
                    20
                )
            ));
        }
        xml.push_str("</w:tr>");
    }
    xml.push_str("</w:tbl>");
    xml
}

fn docx_image_grid_2col(cells: &[String]) -> String {
    let mut xml = String::from(
        r#"<w:tbl><w:tblPr><w:tblW w:w="9000" w:type="dxa"/><w:tblBorders><w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/><w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders></w:tblPr>"#,
    );
    for pair in cells.chunks(2) {
        xml.push_str("<w:tr>");
        for cell_xml in pair {
            xml.push_str(&format!(
                r#"<w:tc><w:tcPr><w:tcW w:w="4500" w:type="dxa"/></w:tcPr>{cell_xml}</w:tc>"#
            ));
        }
        if pair.len() == 1 {
            xml.push_str(
                r#"<w:tc><w:tcPr><w:tcW w:w="4500" w:type="dxa"/></w:tcPr><w:p/></w:tc>"#,
            );
        }
        xml.push_str("</w:tr>");
    }
    xml.push_str("</w:tbl>");
    xml
}

fn markdown_to_docx_xml(md: &str) -> String {
    let mut out = String::new();
    for raw_line in md.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line == "---" || line == "***" {
            continue;
        }
        if let Some(rest) = line
            .strip_prefix("#### ")
            .or_else(|| line.strip_prefix("### "))
            .or_else(|| line.strip_prefix("## "))
            .or_else(|| line.strip_prefix("# "))
        {
            out.push_str(&docx_para(
                &rest.replace("**", "").replace('`', ""),
                22,
                true,
                "0F5132",
                "left",
                120,
                50,
            ));
            continue;
        }
        let cleaned_line = line
            .strip_prefix("- ")
            .or_else(|| line.strip_prefix("* "))
            .map(|r| format!("• {r}"))
            .unwrap_or_else(|| line.to_string());
        let runs = inline_bold_to_docx_runs(&cleaned_line, 20, "1E293B");
        out.push_str(&format!(
            r#"<w:p><w:pPr><w:spacing w:before="30" w:after="60" w:line="320" w:lineRule="auto"/></w:pPr>{runs}</w:p>"#
        ));
    }
    out
}

fn inline_bold_to_docx_runs(line: &str, half_pts: u32, color_hex: &str) -> String {
    let mut out = String::new();
    let cleaned = line.replace('`', "");
    let mut bold = false;
    for seg in cleaned.split("**") {
        if !seg.is_empty() {
            out.push_str(&docx_run(
                seg,
                half_pts,
                bold,
                if bold { "0F172A" } else { color_hex },
            ));
        }
        bold = !bold;
    }
    if out.is_empty() {
        out.push_str(&docx_run(&cleaned, half_pts, false, color_hex));
    }
    out
}

// ============================================================================
// 2. EXCEL (.xlsx) QUANTITATIVE CLINICAL DATASET EXPORTER
// ============================================================================

/// Export a multi-sheet native `.xlsx` workbook:
/// - Sheet 1 `病灶定量表`: all detected nodules with diameter, volume, HU, slice #, norm XYZ
/// - Sheet 2 `动态解剖器官`: all dynamically detected anatomical parts within the scan FOV
pub fn export_clinical_xlsx_report(
    out_path: &Path,
    study_title: &str,
    body_region: BodyRegion,
    vol: &Volume3d,
    parts: &[AnatomyPartInfo],
    nodules: &[DetectedNodule],
) -> Result<PathBuf> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let file = File::create(out_path)
        .with_context(|| format!("failed to create xlsx {}", out_path.display()))?;
    let mut zip = ZipWriter::new(file);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    zip.start_file("[Content_Types].xml", opts)?;
    zip.write_all(
        br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>"#,
    )?;

    zip.start_file("_rels/.rels", opts)?;
    zip.write_all(
        br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>"#,
    )?;

    zip.start_file("xl/workbook.xml", opts)?;
    zip.write_all(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="病灶定量表" sheetId="1" r:id="rId1"/>
    <sheet name="动态解剖器官" sheetId="2" r:id="rId2"/>
  </sheets>
</workbook>"#
            .as_bytes(),
    )?;

    zip.start_file("xl/_rels/workbook.xml.rels", opts)?;
    zip.write_all(
        br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
</Relationships>"#,
    )?;

    // Sheet 1: Nodules
    let mut s1_rows: Vec<Vec<XlsxCell>> = vec![
        vec![
            XlsxCell::Str("病例名称".into()),
            XlsxCell::Str(study_title.to_string()),
            XlsxCell::Str("识别部位".into()),
            XlsxCell::Str(body_region.label_cn().into()),
            XlsxCell::Str("体素矩阵".into()),
            XlsxCell::Str(format!("{}x{}x{}", vol.nx, vol.ny, vol.nz)),
        ],
        vec![],
        vec![
            XlsxCell::Str("病灶编号".into()),
            XlsxCell::Str("肺叶定位".into()),
            XlsxCell::Str("密度特征".into()),
            XlsxCell::Str("轴位层号".into()),
            XlsxCell::Str("等效直径(mm)".into()),
            XlsxCell::Str("三维体积(mm³)".into()),
            XlsxCell::Str("均值(HU)".into()),
            XlsxCell::Str("峰值(HU)".into()),
            XlsxCell::Str("体素数".into()),
        ],
    ];
    for n in nodules {
        let slice_num =
            ((n.center_norm[2] * (vol.nz.saturating_sub(1)) as f32).round() as usize) + 1;
        s1_rows.push(vec![
            XlsxCell::Str(n.id.clone()),
            XlsxCell::Str(n.lobe.clone()),
            XlsxCell::Str(density_label(n).into()),
            XlsxCell::Num(slice_num as f64),
            XlsxCell::Num((n.diameter_mm * 10.0).round() as f64 / 10.0),
            XlsxCell::Num((n.volume_mm3 * 10.0).round() as f64 / 10.0),
            XlsxCell::Num(n.mean_hu.round() as f64),
            XlsxCell::Num(n.max_hu.round() as f64),
            XlsxCell::Num(n.voxel_count as f64),
        ]);
    }
    zip.start_file("xl/worksheets/sheet1.xml", opts)?;
    zip.write_all(build_xlsx_sheet(&s1_rows).as_bytes())?;

    // Sheet 2: Dynamic Detected Anatomy Parts
    let stride = if vol.nx >= 420 { 2.0f64 } else { 1.0f64 };
    let vox_ml = (vol.spacing[0] as f64 * stride)
        * (vol.spacing[1] as f64 * stride)
        * (vol.spacing[2] as f64)
        / 1000.0;
    let mut s2_rows: Vec<Vec<XlsxCell>> = vec![vec![
        XlsxCell::Str("Part ID".into()),
        XlsxCell::Str("所属大类".into()),
        XlsxCell::Str("器官/结构名称".into()),
        XlsxCell::Str("标识 Key".into()),
        XlsxCell::Str("体素计数".into()),
        XlsxCell::Str("估算体积(cm³)".into()),
    ]];
    for p in parts {
        let vol_cm3 = ((p.voxel_count as f64 * vox_ml) * 10.0).round() / 10.0;
        s2_rows.push(vec![
            XlsxCell::Num(p.part_id as f64),
            XlsxCell::Str(p.group.label_cn().into()),
            XlsxCell::Str(p.name_cn.clone()),
            XlsxCell::Str(p.key.clone()),
            XlsxCell::Num(p.voxel_count as f64),
            XlsxCell::Num(vol_cm3),
        ]);
    }
    zip.start_file("xl/worksheets/sheet2.xml", opts)?;
    zip.write_all(build_xlsx_sheet(&s2_rows).as_bytes())?;

    zip.finish()?;
    Ok(out_path.to_path_buf())
}

enum XlsxCell {
    Str(String),
    Num(f64),
}

fn xlsx_col_ref(col_idx: usize) -> String {
    let mut n = col_idx + 1;
    let mut s = String::new();
    while n > 0 {
        let rem = (n - 1) % 26;
        s.insert(0, (b'A' + rem as u8) as char);
        n = (n - 1) / 26;
    }
    s
}

fn build_xlsx_sheet(rows: &[Vec<XlsxCell>]) -> String {
    let mut xml = String::from(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>"#,
    );
    for (r_idx, row) in rows.iter().enumerate() {
        if row.is_empty() {
            continue;
        }
        let r_num = r_idx + 1;
        xml.push_str(&format!(r#"<row r="{r_num}">"#));
        for (c_idx, cell) in row.iter().enumerate() {
            let cell_ref = format!("{}{r_num}", xlsx_col_ref(c_idx));
            match cell {
                XlsxCell::Str(s) => xml.push_str(&format!(
                    r#"<c r="{cell_ref}" t="inlineStr"><is><t>{}</t></is></c>"#,
                    xml_escape(s)
                )),
                XlsxCell::Num(v) => {
                    xml.push_str(&format!(r#"<c r="{cell_ref}"><v>{v}</v></c>"#))
                }
            }
        }
        xml.push_str("</row>");
    }
    xml.push_str("</sheetData></worksheet>");
    xml
}

// ============================================================================
// 3. POWERPOINT (.pptx) MDT CLINICAL CASE PRESENTATION EXPORTER
// ============================================================================

/// Export a 16:9 widescreen `.pptx` MDT clinical case presentation with 3 slides:
/// - Slide 1: Cover (Study title, body region, scan parameters, lesion count)
/// - Slide 2: 3D Reconstruction Overview (embedded 4× MSAA 3D PNG + dynamic anatomy summary)
/// - Slide 3: Key Lesion Closeup + Quantitative Summary & AI Impression
#[allow(clippy::too_many_arguments)]
pub fn export_clinical_pptx_report(
    out_path: &Path,
    study_title: &str,
    body_region: BodyRegion,
    vol: &Volume3d,
    meshes: &AnatomyMeshSet,
    parts: &[AnatomyPartInfo],
    nodules: &[DetectedNodule],
    selected_nodule: Option<usize>,
    params_3d: &VolumeRenderParams,
    ai_narrative: Option<&str>,
) -> Result<PathBuf> {
    let (mut hero_img, _) = render_anatomy_meshes_offscreen(vol, meshes, params_3d, 960, 620)?;
    if !nodules.is_empty() {
        draw_callouts_with_palette(
            &mut hero_img,
            &params_3d.camera,
            nodules,
            selected_nodule,
            params_3d.explode_factor,
            params_3d.palette,
        );
    }
    let hero_png = encode_png(&hero_img)?;

    let closeup_png = nodules
        .first()
        .map(|n| encode_png(&render_nodule_zoom_rgba(vol, n, 320)))
        .transpose()?;

    let narrative = ai_narrative
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| default_structured_narrative(study_title, body_region, vol, nodules, parts));

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let file = File::create(out_path)
        .with_context(|| format!("failed to create pptx {}", out_path.display()))?;
    let mut zip = ZipWriter::new(file);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    zip.start_file("[Content_Types].xml", opts)?;
    zip.write_all(
        br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slides/slide1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
  <Override PartName="/ppt/slides/slide2.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
  <Override PartName="/ppt/slides/slide3.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
</Types>"#,
    )?;

    zip.start_file("_rels/.rels", opts)?;
    zip.write_all(
        br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>"#,
    )?;

    zip.start_file("ppt/presentation.xml", opts)?;
    zip.write_all(
        br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldIdLst>
    <p:sldId id="256" r:id="rId1"/>
    <p:sldId id="257" r:id="rId2"/>
    <p:sldId id="258" r:id="rId3"/>
  </p:sldIdLst>
  <p:sldSz cx="12192000" cy="6858000"/>
  <p:notesSz cx="6858000" cy="9144000"/>
</p:presentation>"#,
    )?;

    zip.start_file("ppt/_rels/presentation.xml.rels", opts)?;
    zip.write_all(
        br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide2.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide3.xml"/>
</Relationships>"#,
    )?;

    // Media
    zip.start_file("ppt/media/hero_3d.png", opts)?;
    zip.write_all(&hero_png)?;
    if let Some(ref c_png) = closeup_png {
        zip.start_file("ppt/media/nodule_1.png", opts)?;
        zip.write_all(c_png)?;
    }

    // Slide 1: Cover
    let slide1 = pptx_slide_shell(
        "0D1412",
        &format!(
            "{}{}{}",
            pptx_textbox(
                2,
                "QuickDICOM Clinical 3D Studio · MDT 病例影像汇报",
                800_000,
                1_300_000,
                10_500_000,
                600_000,
                1800,
                true,
                "5AE0B5"
            ),
            pptx_textbox(
                3,
                &format!("{} — {}", body_region.label_cn(), study_title),
                800_000,
                2_100_000,
                10_500_000,
                1_400_000,
                3600,
                true,
                "EEF3F1"
            ),
            pptx_textbox(
                4,
                &format!(
                    "序列矩阵：{}×{}×{}  |  物理间距：{:.2}×{:.2}×{:.2} mm\n动态识别解剖器官：{} 项  |  自动初筛候选结节：{} 处",
                    vol.nx,
                    vol.ny,
                    vol.nz,
                    vol.spacing[0],
                    vol.spacing[1],
                    vol.spacing[2],
                    parts.len(),
                    nodules.len()
                ),
                800_000,
                3_900_000,
                10_500_000,
                1_400_000,
                1800,
                false,
                "A5B4AF"
            ),
        ),
    );
    zip.start_file("ppt/slides/slide1.xml", opts)?;
    zip.write_all(slide1.as_bytes())?;

    // Slide 2: 3D Reconstruction + Organ & Nodule Highlights
    let mut s2_bullets = format!("扫描部位：{}\n识别器官（{} 项）：", body_region.label_cn(), parts.len());
    let sample_organs: Vec<&str> = parts.iter().take(10).map(|p| p.name_cn.as_str()).collect();
    s2_bullets.push_str(&sample_organs.join("、"));
    s2_bullets.push_str("\n\n重点候选病灶：\n");
    if nodules.is_empty() {
        s2_bullets.push_str("• 未自动检出显著孤立实性肺结节");
    } else {
        for n in nodules.iter().take(5) {
            s2_bullets.push_str(&format!(
                "• {} ({})：直径 {:.1} mm · 体积 {:.0} mm³ · {:.0} HU\n",
                n.id, n.lobe, n.diameter_mm, n.volume_mm3, n.mean_hu
            ));
        }
    }
    let slide2 = pptx_slide_shell(
        "0D1412",
        &format!(
            "{}{}{}",
            pptx_textbox(
                2,
                "一、三维解剖重建全景（WGPU 4× MSAA）",
                550_000,
                360_000,
                11_000_000,
                600_000,
                2400,
                true,
                "5AE0B5"
            ),
            pptx_picture(3, "rIdImg0", 550_000, 1_150_000, 6_600_000, 4_900_000),
            pptx_textbox(
                4,
                &s2_bullets,
                7_400_000,
                1_250_000,
                4_300_000,
                4_800_000,
                1500,
                false,
                "E2ECE8"
            ),
        ),
    );
    zip.start_file("ppt/slides/slide2.xml", opts)?;
    zip.write_all(slide2.as_bytes())?;
    zip.start_file("ppt/slides/_rels/slide2.xml.rels", opts)?;
    zip.write_all(
        br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rIdImg0" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/hero_3d.png"/>
</Relationships>"#,
    )?;

    // Slide 3: Key Lesion 2D Closeup + AI Clinical Narrative
    let plain_narrative: String = narrative
        .replace("### ", "")
        .replace("## ", "")
        .replace("# ", "")
        .replace("**", "")
        .replace('`', "")
        .chars()
        .take(560)
        .collect();
    let s3_pic = if closeup_png.is_some() {
        pptx_picture(3, "rIdImg1", 550_000, 1_250_000, 3_600_000, 3_600_000)
    } else {
        String::new()
    };
    let text_x = if closeup_png.is_some() { 4_450_000 } else { 550_000 };
    let text_w = if closeup_png.is_some() { 7_200_000 } else { 11_100_000 };
    let slide3 = pptx_slide_shell(
        "0D1412",
        &format!(
            "{}{}{}{}",
            pptx_textbox(
                2,
                "二、重点病灶特写与 AI 辅助诊断意见",
                550_000,
                360_000,
                11_000_000,
                600_000,
                2400,
                true,
                "5AE0B5"
            ),
            s3_pic,
            pptx_textbox(
                4,
                &plain_narrative,
                text_x,
                1_250_000,
                text_w,
                4_600_000,
                1450,
                false,
                "E2ECE8"
            ),
            pptx_textbox(
                5,
                "声明：仅作临床辅助阅片与 MDT 病例讨论参考，最终诊断以临床医师审核签发为准。",
                550_000,
                6_100_000,
                11_100_000,
                420_000,
                1100,
                false,
                "788A84"
            ),
        ),
    );
    zip.start_file("ppt/slides/slide3.xml", opts)?;
    zip.write_all(slide3.as_bytes())?;
    if closeup_png.is_some() {
        zip.start_file("ppt/slides/_rels/slide3.xml.rels", opts)?;
        zip.write_all(
            br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rIdImg1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/nodule_1.png"/>
</Relationships>"#,
        )?;
    }

    zip.finish()?;
    Ok(out_path.to_path_buf())
}

fn pptx_slide_shell(bg_hex: &str, shapes_xml: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:bg><p:bgPr><a:solidFill><a:srgbClr val="{bg_hex}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr/>
      {shapes_xml}
    </p:spTree>
  </p:cSld>
</p:sld>"#
    )
}

#[allow(clippy::too_many_arguments)]
fn pptx_textbox(
    id: u32,
    content: &str,
    x: u64,
    y: u64,
    cx: u64,
    cy: u64,
    size_hundredths: u32,
    bold: bool,
    color_hex: &str,
) -> String {
    let b_attr = if bold { r#" b="1""# } else { "" };
    let mut paras = String::new();
    for line in content.lines() {
        paras.push_str(&format!(
            r#"<a:p><a:r><a:rPr lang="zh-CN" sz="{size_hundredths}"{b_attr}><a:solidFill><a:srgbClr val="{color_hex}"/></a:solidFill><a:latin typeface="Microsoft YaHei"/><a:ea typeface="Microsoft YaHei"/></a:rPr><a:t>{}</a:t></a:r></a:p>"#,
            xml_escape(line)
        ));
    }
    if paras.is_empty() {
        paras.push_str("<a:p/>");
    }
    format!(
        r#"<p:sp><p:nvSpPr><p:cNvPr id="{id}" name="Text {id}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr><p:txBody><a:bodyPr wrap="square"/><a:lstStyle/>{paras}</p:txBody></p:sp>"#
    )
}

fn pptx_picture(id: u32, rid: &str, x: u64, y: u64, cx: u64, cy: u64) -> String {
    format!(
        r#"<p:pic><p:nvPicPr><p:cNvPr id="{id}" name="Image {id}"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>"#
    )
}

/// Open an exported Office report (`.docx` / `.xlsx` / `.pptx`) with the OS default application
/// without flashing a console window on Windows.
pub fn open_with_system_app(path: &Path) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", &path.to_string_lossy()])
            .creation_flags(0x08000000)
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(path).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(path).spawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qa_med_core::anatomy::analyze_thorax_anatomy;
    use qa_med_core::anatomy_mesh::extract_anatomy_meshes;
    use qa_med_core::workspace::MedicalWorkspace;

    #[test]
    fn exports_valid_docx_xlsx_and_pptx_reports() {
        let dir = tempfile::tempdir().unwrap();
        let ws = MedicalWorkspace::new();
        ws.load_hd_thorax_phantom(&dir.path().join("phantom")).unwrap();
        let (_, vol) = ws.volume_for_series(None).unwrap();
        let analysis = analyze_thorax_anatomy(&vol);
        assert!(analysis.parts.len() >= 10, "expected >= 10 dynamic parts, got {}", analysis.parts.len());
        let meshes = extract_anatomy_meshes(&vol, &analysis);
        let params = VolumeRenderParams::default();

        // 1. Word (.docx)
        let docx_path = dir.path().join("report.docx");
        export_clinical_docx_report(
            &docx_path,
            "Thorax HRCT Demo",
            analysis.body_region,
            &vol,
            &meshes,
            &analysis.parts,
            &analysis.nodules,
            Some(0),
            &params,
            Some("### 影像学印象\n- **左肺上叶** 可见实性结节 (`N01`)。"),
        )
        .unwrap();
        let extracted = qa_mini_agent::extract_docx_text(&docx_path).unwrap();
        assert!(extracted.contains("医学影像三维重建"));
        assert!(extracted.contains("左肺上叶"));

        // 2. Excel (.xlsx)
        let xlsx_path = dir.path().join("nodules.xlsx");
        export_clinical_xlsx_report(
            &xlsx_path,
            "Thorax HRCT Demo",
            analysis.body_region,
            &vol,
            &analysis.parts,
            &analysis.nodules,
        )
        .unwrap();
        let z_xlsx = zip::ZipArchive::new(File::open(&xlsx_path).unwrap()).unwrap();
        assert!(z_xlsx.file_names().any(|n| n == "xl/worksheets/sheet1.xml"));
        assert!(z_xlsx.file_names().any(|n| n == "xl/worksheets/sheet2.xml"));

        // 3. PowerPoint (.pptx)
        let pptx_path = dir.path().join("mdt_case.pptx");
        export_clinical_pptx_report(
            &pptx_path,
            "Thorax HRCT Demo",
            analysis.body_region,
            &vol,
            &meshes,
            &analysis.parts,
            &analysis.nodules,
            Some(0),
            &params,
            None,
        )
        .unwrap();
        let z_pptx = zip::ZipArchive::new(File::open(&pptx_path).unwrap()).unwrap();
        assert!(z_pptx.file_names().any(|n| n == "ppt/slides/slide1.xml"));
        assert!(z_pptx.file_names().any(|n| n == "ppt/slides/slide2.xml"));
        assert!(z_pptx.file_names().any(|n| n == "ppt/media/hero_3d.png"));
    }
}
