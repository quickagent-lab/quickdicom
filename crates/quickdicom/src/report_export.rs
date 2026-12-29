//! Self-contained HTML/Print-PDF clinical imaging report exporter.
//!
//! Generates a single standalone HTML file embedding:
//! - High-resolution WGPU 4x MSAA 3D thorax reconstruction snapshot with callouts
//! - Quantitative pulmonary nodule measurement table (ID, lobe, slice #, equivalent diameter, volume, HU)
//! - Individual 2D lung-window zoomed closeup thumbnails for every detected nodule
//! - Optional latest Mini QuickAgent clinical narrative
//! - Print-friendly `@media print` CSS for instant browser Save-to-PDF

use std::io::Cursor;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use base64::Engine;
use image::{ImageFormat, RgbaImage};
use qa_med_core::anatomy::{DetectedNodule, render_nodule_zoom_rgba};
use qa_med_core::anatomy_mesh::AnatomyMeshSet;
use qa_med_core::volume3d::Volume3d;
use qa_med_renderer::{
    VolumeRenderParams, draw_callouts_with_palette, render_anatomy_meshes_offscreen,
};

fn png_data_uri(img: &RgbaImage) -> Result<String> {
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)
        .context("failed to encode report PNG")?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(buf.into_inner());
    Ok(format!("data:image/png;base64,{b64}"))
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Export a standalone HTML report (ready for viewing or Print -> PDF) and return its path.
#[allow(clippy::too_many_arguments)]
pub fn export_clinical_html_report(
    out_path: &Path,
    study_title: &str,
    vol: &Volume3d,
    meshes: &AnatomyMeshSet,
    nodules: &[DetectedNodule],
    selected_nodule: Option<usize>,
    params_3d: &VolumeRenderParams,
    ai_narrative: Option<&str>,
) -> Result<PathBuf> {
    let (mut hero_img, _) =
        render_anatomy_meshes_offscreen(vol, meshes, params_3d, 960, 680)?;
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
    let hero_uri = png_data_uri(&hero_img)?;

    let mut rows_html = String::new();
    let mut gallery_html = String::new();
    for n in nodules {
        let slice_num = ((n.center_norm[2] * (vol.nz.saturating_sub(1)) as f32).round() as usize) + 1;
        let density = if n.max_hu >= 180.0 {
            "钙化倾向"
        } else if n.mean_hu >= -160.0 {
            "实性"
        } else {
            "磨玻璃/亚实性"
        };
        rows_html.push_str(&format!(
            "<tr><td><span class='badge'>{}</span></td><td>{}</td><td>{density}</td><td>第 {slice_num} / {} 层</td><td><strong>{:.1} mm</strong></td><td>{:.1} mm³</td><td>{:.0} / {:.0} HU</td></tr>\n",
            escape_html(&n.id),
            escape_html(&n.lobe),
            vol.nz,
            n.diameter_mm,
            n.volume_mm3,
            n.mean_hu,
            n.max_hu
        ));

        let zoom = render_nodule_zoom_rgba(vol, n, 180);
        let zoom_uri = png_data_uri(&zoom)?;
        gallery_html.push_str(&format!(
            "<div class='card'><img src='{zoom_uri}' alt='{}'/><div class='meta'><b>{} · {}</b><div>等效直径 {:.1} mm · 体积 {:.1} mm³</div><div>均值 {:.0} HU · 峰值 {:.0} HU · 第 {slice_num} 层</div></div></div>\n",
            escape_html(&n.id),
            escape_html(&n.id),
            escape_html(&n.lobe),
            n.diameter_mm,
            n.volume_mm3,
            n.mean_hu,
            n.max_hu
        ));
    }

    if nodules.is_empty() {
        rows_html.push_str("<tr><td colspan='7' style='text-align:center;color:#94a3b8'>本次自动初筛未检出显著孤立实性结节，请结合原始薄层 CT 逐层复核。</td></tr>");
    }

    let ai_section = if let Some(txt) = ai_narrative.map(str::trim).filter(|s| !s.is_empty()) {
        format!(
            "<section><h2>四、Mini QuickAgent 辅助解读</h2><div class='narrative'>{}</div></section>",
            escape_html(txt).replace('\n', "<br/>")
        )
    } else {
        String::new()
    };

    let html = format!(
        r#"<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>QuickDICOM 胸部 CT 三维重建与病灶定量报告</title>
<style>
  :root {{ --bg:#0b0d10; --card:#141820; --fg:#e8eef5; --muted:#94a3b8; --accent:#10b981; --border:rgba(255,255,255,0.1); }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:28px; background:var(--bg); color:var(--fg); font-family:"Microsoft YaHei UI","PingFang SC","Noto Sans CJK SC",sans-serif; line-height:1.6; }}
  .wrap {{ max-width:980px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; border-bottom:2px solid var(--accent); padding-bottom:14px; margin-bottom:22px; }}
  h1 {{ margin:0; font-size:22px; letter-spacing:0.4px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-top:4px; }}
  .btn {{ background:var(--accent); color:#071410; border:none; border-radius:7px; padding:8px 16px; font-weight:600; cursor:pointer; font-size:13px; }}
  section {{ margin-bottom:22px; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 18px; }}
  h2 {{ margin:0 0 12px 0; font-size:15px; color:#6ee7b7; }}
  .hero {{ width:100%; border-radius:10px; border:1px solid var(--border); display:block; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:500; }}
  .badge {{ display:inline-block; background:rgba(16,185,129,0.2); color:#6ee7b7; border:1px solid rgba(16,185,129,0.5); border-radius:5px; padding:1px 7px; font-weight:600; font-size:12px; }}
  .gallery {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(260px, 1fr)); gap:12px; }}
  .card {{ display:flex; gap:12px; align-items:center; background:#0d1016; border:1px solid var(--border); border-radius:9px; padding:10px; }}
  .card img {{ width:86px; height:86px; border-radius:7px; border:1px solid rgba(16,185,129,0.45); flex-shrink:0; }}
  .card .meta {{ font-size:12px; color:var(--muted); }}
  .card .meta b {{ color:var(--fg); font-size:13px; display:block; margin-bottom:3px; }}
  .narrative {{ font-size:13.5px; color:#dbe5f0; background:#0d1016; border-radius:8px; padding:12px 14px; border:1px solid var(--border); }}
  footer {{ font-size:12px; color:var(--muted); text-align:center; padding-top:8px; }}
  @media print {{
    body {{ background:#fff; color:#111; padding:10px; }}
    .btn {{ display:none; }}
    section, .card, .narrative {{ background:#fff; border-color:#cbd5e1; color:#111; }}
    h2 {{ color:#047857; }}
    .sub, th, .card .meta, footer {{ color:#475569; }}
    .card .meta b {{ color:#0f172a; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>QuickDICOM · 胸部 CT 三维重建与病灶定量报告</h1>
      <div class="sub">病例：{} &nbsp;|&nbsp; 矩阵：{}×{}×{} &nbsp;|&nbsp; 像素间距：{:.2}×{:.2} mm &nbsp;|&nbsp; 层厚：{:.2} mm</div>
    </div>
    <button class="btn" onclick="window.print()">打印 / 导出 PDF</button>
  </header>

  <section>
    <h2>一、三维解剖重建全景（WGPU 4× MSAA）</h2>
    <img class="hero" src="{hero_uri}" alt="3D Thorax Reconstruction"/>
  </section>

  <section>
    <h2>二、自动检出肺部候选病灶定量表（共 {} 处）</h2>
    <table>
      <thead><tr><th>编号</th><th>肺叶定位(估)</th><th>密度倾向</th><th>轴位层号</th><th>等效直径</th><th>三维体积</th><th>均值 / 峰值 HU</th></tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
  </section>

  <section>
    <h2>三、病灶局部肺窗特写（W 1500 / L -600）</h2>
    <div class="gallery">{gallery_html}</div>
  </section>

  {ai_section}

  <footer>QuickDICOM Clinical 3D Studio 生成 · 仅供辅助阅片、科研与教学演示，未经临床医师审核签发，不得直接用于临床诊疗决策。</footer>
</div>
</body>
</html>
"#,
        escape_html(study_title),
        vol.nx,
        vol.ny,
        vol.nz,
        vol.spacing[0],
        vol.spacing[1],
        vol.spacing[2],
        nodules.len(),
    );

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_path, html)?;
    Ok(out_path.to_path_buf())
}

/// Open the exported HTML report in the OS default browser without flashing a console window on Windows.
pub fn open_in_default_browser(path: &Path) {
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
