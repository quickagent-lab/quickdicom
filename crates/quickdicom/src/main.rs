//! QuickDICOM — Pure-Rust DICOM medical imaging CLI, WGPU 3D volume renderer,
//! Surface Nets STL/GLB exporter bridged to Quick3D, standalone Iced GUI viewer, and AI MCP server.

#[allow(dead_code)]
mod domain_agent;
mod mcp;
#[cfg(feature = "gui")]
mod gui;
#[cfg(feature = "gui")]
mod gui_ai;
#[cfg(feature = "gui")]
mod gui_panels;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use clap::{Parser, Subcommand};
use qa_3d_core::{ExportBackground, PathTraceOptions, render_pathtrace};
use qa_med_core::anatomy::analyze_thorax_anatomy;
use qa_med_core::anatomy_mesh::extract_anatomy_meshes;
use qa_med_core::isosurface::{
    IsosurfaceOptions, IsosurfacePreset, build_quick3d_scene, export_mesh_stl_binary,
    export_volume_mesh, extract_isosurface,
};
use qa_med_core::model::Volume3dPreset;
use qa_med_core::workspace::MedicalWorkspace;
use qa_med_renderer::{
    VolumeRenderParams, VolumeVisualMode, draw_callouts_onto_image,
    render_anatomy_meshes_offscreen, render_volume_offscreen,
};
use serde_json::json;

#[derive(Parser)]
#[command(
    name = "quickdicom",
    version,
    about = "Pure-Rust DICOM viewer, WGPU 3D volume renderer & Surface Nets STL/GLB exporter bridged to Quick3D (CLI + MCP + GUI)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a complete showcase demo using a real DICOM CT directory or the built-in HD Thorax phantom:
    /// generates 4x MSAA Fresnel X-Ray, Exploded View, Realistic PBR, Nebula, Quad MPR+3D & Quick3D path-traced bone.
    Demo {
        /// Optional DICOM file/directory path (defaults to built-in 96-slice HD Thorax phantom).
        #[arg(long)]
        input: Option<String>,
        /// Output directory for generated showcase assets.
        #[arg(long, default_value = "assets/showcase")]
        out: PathBuf,
        /// Optional render width/height for 3D images.
        #[arg(long, default_value_t = 960)]
        size: u32,
    },
    /// Inspect study/series metadata, physical voxel spacing, and HU statistics.
    Info {
        /// Path to a DICOM file/directory, or `demo` for the built-in Chest CT phantom.
        input: String,
    },
    /// Render diagnostic views (`quad`, `3d`, `slices`, `windows`) to PNG.
    Render {
        /// Path to a DICOM file/directory, or `demo`.
        input: String,
        /// Capture mode: `quad` | `3d` | `slices` | `windows`.
        #[arg(long, default_value = "quad")]
        mode: String,
        /// 3D transfer function preset: `bone` | `thorax` | `vessels` | `airways` | `soft_tissue` | `skin`.
        #[arg(long, default_value = "bone")]
        preset: String,
        /// 3D camera yaw angle in degrees.
        #[arg(long, default_value_t = -26.0)]
        yaw: f32,
        /// 3D camera pitch angle in degrees.
        #[arg(long, default_value_t = 14.0)]
        pitch: f32,
        /// Front clipping plane depth (`0.0` .. `0.9`).
        #[arg(long, default_value_t = 0.0)]
        clip: f32,
        /// Output PNG file path.
        #[arg(long, short)]
        out: PathBuf,
        /// Output tile / frame size in pixels.
        #[arg(long, default_value_t = 640)]
        size: u32,
    },
    /// Extract a watertight 3D isosurface mesh (Surface Nets) and export to `.stl`, `.glb`, or `.obj`.
    ExportMesh {
        /// Path to a DICOM file/directory, or `demo`.
        input: String,
        /// Clinical preset (`bone` | `vessels` | `soft_tissue` | `skin`).
        #[arg(long, default_value = "bone")]
        preset: String,
        /// Optional custom Hounsfield Unit threshold (overrides preset threshold).
        #[arg(long)]
        threshold_hu: Option<f32>,
        /// Voxel sampling stride (`1` = full resolution, `2` = fast preview).
        #[arg(long, default_value_t = 1)]
        stride: usize,
        /// Volume-preserving Taubin smoothing iterations.
        #[arg(long, default_value_t = 4)]
        smooth: u32,
        /// Output mesh file (`.stl`, `.glb`, or `.obj`).
        #[arg(long, short)]
        out: PathBuf,
        /// Optional path to also render the extracted mesh via Quick3D BVH path tracer.
        #[arg(long)]
        pathtrace_out: Option<PathBuf>,
    },
    /// De-identify / anonymize a DICOM study into a clean PHI-stripped ZIP archive.
    Anonymize {
        /// Path to a DICOM file/directory, or `demo`.
        input: String,
        /// Output anonymized `.zip` path.
        #[arg(long, short)]
        out: PathBuf,
    },
    /// Start the JSON-RPC 2.0 stdio MCP server for Claude Code, Cursor, Codex, and QuickAgent.
    Mcp,
    /// Launch the native Iced + WGPU interactive 3D DICOM workbench (requires `--features gui`).
    Viewer {
        /// Optional DICOM file/directory path (defaults to built-in Chest CT demo phantom).
        input: Option<String>,
    },
    /// Render a zero-window offscreen WGPU screenshot of the full Iced Clinical Studio UI (`--features gui`).
    Screenshot {
        /// Optional DICOM file/directory path.
        #[arg(long)]
        input: Option<String>,
        /// Active right drawer tab: `findings` | `layers` | `assistant` | `settings`.
        #[arg(long, default_value = "assistant")]
        tab: String,
        /// Output PNG path.
        #[arg(long, short)]
        out: PathBuf,
        #[arg(long, default_value_t = 1440)]
        width: u32,
        #[arg(long, default_value_t = 900)]
        height: u32,
    },
}

fn load_workspace(input: &str) -> Result<MedicalWorkspace> {
    let ws = MedicalWorkspace::new();
    if input.eq_ignore_ascii_case("demo") {
        let dir = std::env::temp_dir().join("quickdicom_demo_phantom");
        ws.load_demo_phantom(&dir)?;
    } else {
        ws.open_path(Path::new(input))?;
    }
    Ok(ws)
}

fn parse_3d_preset(name: &str) -> Volume3dPreset {
    match name.trim().to_ascii_lowercase().as_str() {
        "thorax" | "chest" | "lung" => Volume3dPreset::Thorax,
        "vessels" | "angio" => Volume3dPreset::Vessels,
        "airways" | "trachea" => Volume3dPreset::Airways,
        "soft" | "soft_tissue" => Volume3dPreset::SoftTissue,
        "skin" | "body" => Volume3dPreset::Skin,
        _ => Volume3dPreset::Bone,
    }
}

fn run_demo(input: Option<&str>, out_dir: &Path, size: u32) -> Result<()> {
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create {}", out_dir.display()))?;

    let ws = MedicalWorkspace::new();
    let t0 = std::time::Instant::now();
    if let Some(path) = input {
        ws.open_path(Path::new(path))?;
    } else {
        let cache_dir = std::env::temp_dir().join("quickdicom_hd_thorax_showcase");
        ws.load_hd_thorax_phantom(&cache_dir)?;
    }

    let (_, vol) = ws
        .volume_for_series(None)
        .ok_or_else(|| anyhow!("thorax volume missing"))?;
    let t_load = t0.elapsed();

    let t1 = std::time::Instant::now();
    let analysis = analyze_thorax_anatomy(&vol);
    let t_seg = t1.elapsed();

    let t2 = std::time::Instant::now();
    let meshes = extract_anatomy_meshes(&vol, &analysis);
    let t_mesh = t2.elapsed();

    println!(
        "CT Volume {}x{}x{} (spacing {:.2}x{:.2}x{:.2} mm) | load={:.2}s seg={:.2}s mesh={:.2}s",
        vol.nx,
        vol.ny,
        vol.nz,
        vol.spacing[0],
        vol.spacing[1],
        vol.spacing[2],
        t_load.as_secs_f32(),
        t_seg.as_secs_f32(),
        t_mesh.as_secs_f32()
    );
    for (i, l) in qa_med_core::anatomy::AnatomyLayer::ALL.iter().enumerate() {
        println!(
            "  Layer {} ({}): {} verts, {} tris",
            i + 1,
            l.label_cn(),
            meshes.layers[i].positions.len(),
            meshes.layers[i].triangle_count()
        );
    }
    println!("Detected {} focal pulmonary nodules:", analysis.nodules.len());
    for n in &analysis.nodules {
        println!(
            "  {} {} | diam={:.1} mm | vol={:.1} mm³ | mean={:.0} HU | max={:.0} HU | norm=({:.2},{:.2},{:.2})",
            n.id,
            n.lobe,
            n.diameter_mm,
            n.volume_mm3,
            n.mean_hu,
            n.max_hu,
            n.center_norm[0],
            n.center_norm[1],
            n.center_norm[2]
        );
    }

    // 1. 4x MSAA Fresnel X-Ray Multi-Layer Thorax + 3D Nodule Callouts
    let mut xray_params = VolumeRenderParams::default();
    xray_params.visual_mode = VolumeVisualMode::XRay;
    xray_params.camera.yaw_deg = -6.0;
    xray_params.camera.pitch_deg = 5.0;
    xray_params.camera.distance = 1.68;
    xray_params.focus_world = analysis.nodules.first().map(|n| n.world_pos);
    let (mut xray_img, backend) =
        render_anatomy_meshes_offscreen(&vol, &meshes, &xray_params, size, size)?;
    draw_callouts_onto_image(
        &mut xray_img,
        &xray_params.camera,
        &analysis.nodules,
        Some(0),
        0.0,
    );
    let xray_path = out_dir.join("thorax_xray_annotated.png");
    xray_img.save(&xray_path)?;
    println!(
        "[1/5] 4x MSAA Fresnel X-Ray Thorax ({backend}, {size}x{size}): {}",
        xray_path.display()
    );

    // 2. Exploded View ("结构拆解") + Synchronized Axial CT Slice Plane ("切面联动")
    let mut exploded_params = xray_params;
    exploded_params.explode_factor = 0.52;
    exploded_params.show_slice_planes = true;
    exploded_params.slice_norm = analysis
        .nodules
        .first()
        .map(|n| n.center_norm)
        .unwrap_or([0.5, 0.5, 0.55]);
    exploded_params.camera.yaw_deg = -22.0;
    exploded_params.camera.pitch_deg = 12.0;
    exploded_params.camera.distance = 2.02;
    let (mut exploded_img, _) =
        render_anatomy_meshes_offscreen(&vol, &meshes, &exploded_params, size, size)?;
    draw_callouts_onto_image(
        &mut exploded_img,
        &exploded_params.camera,
        &analysis.nodules,
        Some(0),
        exploded_params.explode_factor,
    );
    let exploded_path = out_dir.join("thorax_exploded_layers.png");
    exploded_img.save(&exploded_path)?;
    println!(
        "[2/5] 4x MSAA Exploded Anatomy + Slice Plane ({backend}, {size}x{size}): {}",
        exploded_path.display()
    );

    // 3. Realistic Studio PBR Mode ("写实模式")
    let mut realistic_params = xray_params;
    realistic_params.visual_mode = VolumeVisualMode::Realistic;
    realistic_params.camera.yaw_deg = -18.0;
    realistic_params.camera.pitch_deg = 8.0;
    realistic_params.camera.distance = 1.72;
    let (realistic_img, _) =
        render_anatomy_meshes_offscreen(&vol, &meshes, &realistic_params, size, size)?;
    let realistic_path = out_dir.join("thorax_realistic_3d.png");
    realistic_img.save(&realistic_path)?;
    println!(
        "[3/5] 4x MSAA Realistic Studio PBR ({backend}, {size}x{size}): {}",
        realistic_path.display()
    );

    // 4. Nebula Holographic Luminous Mode ("星云模式")
    let mut nebula_params = xray_params;
    nebula_params.visual_mode = VolumeVisualMode::Nebula;
    nebula_params.camera.yaw_deg = 14.0;
    nebula_params.camera.pitch_deg = 7.0;
    nebula_params.camera.distance = 1.72;
    let (nebula_img, _) =
        render_anatomy_meshes_offscreen(&vol, &meshes, &nebula_params, size, size)?;
    let nebula_path = out_dir.join("thorax_nebula_3d.png");
    nebula_img.save(&nebula_path)?;
    println!(
        "[4/5] 4x MSAA Nebula Hologram ({backend}, {size}x{size}): {}",
        nebula_path.display()
    );

    // 5. Quad 2x2 Radiological MPR + 3D View (Lung Window on real CT!)
    ws.apply_action(json!({ "action": "set_mpr", "quad_mpr_3d": true }))?;
    ws.apply_action(json!({ "action": "set_window", "preset": "lung", "apply_all": true }))?;
    if let Some(n0) = analysis.nodules.first() {
        ws.apply_action(json!({
            "action": "set_mpr",
            "crosshair_norm": [n0.center_norm[0], n0.center_norm[1], n0.center_norm[2]],
        }))?;
    }
    ws.apply_action(json!({
        "action": "set_3d",
        "viewport": 3,
        "preset": "bone",
        "yaw_deg": -20.0,
        "pitch_deg": 10.0,
        "clip": 0.0,
    }))?;
    let (quad_png, qw, qh, summary) = ws.render_ai_capture_png("layout", None, None, 480)?;
    let quad_path = out_dir.join("quad_mpr_3d.png");
    std::fs::write(&quad_path, &quad_png)?;
    println!("[5/5] Quad MPR+3D ({qw}x{qh}): {} — {summary}", quad_path.display());

    // Keep Surface Nets bone mesh export when running on built-in demo
    if input.is_none() {
        let (mesh, stats) = extract_isosurface(
            &vol,
            IsosurfaceOptions {
                threshold_hu: IsosurfacePreset::BONE.threshold_hu,
                stride: 2,
                smooth_iterations: 5,
                unit_scale: 0.01,
                center_at_origin: true,
            },
        )?;
        let (mesh_mm, _) = extract_isosurface(
            &vol,
            IsosurfaceOptions {
                threshold_hu: IsosurfacePreset::BONE.threshold_hu,
                stride: 2,
                smooth_iterations: 5,
                unit_scale: 1.0,
                center_at_origin: true,
            },
        )?;
        export_mesh_stl_binary(&mesh_mm, &out_dir.join("bone_cage.stl"))?;
        let scene =
            build_quick3d_scene("QuickDICOM HD Rib Cage -> Quick3D", mesh, IsosurfacePreset::BONE);
        qa_3d_core::export_scene_glb(&scene, &out_dir.join("bone_cage.glb"))?;
        let pt_out = render_pathtrace(
            &scene,
            PathTraceOptions {
                width: size.min(640),
                height: (size.min(640) * 3 / 4).max(256),
                samples: 12,
                max_bounces: 4,
                seed: 42,
                denoise: true,
                background: ExportBackground::Sky,
            },
            None,
        )?;
        pt_out.write_png(&out_dir.join("quick3d_bone_pathtrace.png"))?;
        println!(
            "  + Quick3D Path-Traced Bone ({} verts, {} tris)",
            stats.vertex_count, stats.triangle_count
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Demo { input, out, size } => run_demo(input.as_deref(), &out, size),
        Commands::Info { input } => {
            let ws = load_workspace(&input)?;
            let snap = ws.snapshot();
            println!("{}", serde_json::to_string_pretty(&snap)?);
            Ok(())
        }
        Commands::Render {
            input,
            mode,
            preset,
            yaw,
            pitch,
            clip,
            out,
            size,
        } => {
            let ws = load_workspace(&input)?;
            if let Some(parent) = out.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            match mode.trim().to_ascii_lowercase().as_str() {
                "3d" | "volume" => {
                    let (_, vol) = ws
                        .volume_for_series(None)
                        .ok_or_else(|| anyhow!("no 3D DICOM volume available"))?;
                    let mut params = VolumeRenderParams::default();
                    params.preset = parse_3d_preset(&preset);
                    params.camera.yaw_deg = yaw;
                    params.camera.pitch_deg = pitch;
                    params.clip_depth = clip;
                    let (img, backend) = render_volume_offscreen(&vol, &params, size, size)?;
                    img.save(&out)?;
                    println!("Rendered 3D volume ({backend}) -> {}", out.display());
                }
                "quad" | "layout" => {
                    ws.apply_action(json!({ "action": "set_mpr", "quad_mpr_3d": true }))?;
                    ws.apply_action(json!({
                        "action": "set_3d",
                        "viewport": 3,
                        "preset": preset,
                        "yaw_deg": yaw,
                        "pitch_deg": pitch,
                        "clip": clip,
                    }))?;
                    let (png, w, h, summary) =
                        ws.render_ai_capture_png("layout", None, None, size.min(768))?;
                    std::fs::write(&out, png)?;
                    println!("Rendered Quad MPR+3D ({w}x{h}) -> {} ({summary})", out.display());
                }
                other => {
                    let (png, w, h, summary) =
                        ws.render_ai_capture_png(other, None, None, size.min(768))?;
                    std::fs::write(&out, png)?;
                    println!("Rendered {other} ({w}x{h}) -> {} ({summary})", out.display());
                }
            }
            Ok(())
        }
        Commands::ExportMesh {
            input,
            preset,
            threshold_hu,
            stride,
            smooth,
            out,
            pathtrace_out,
        } => {
            let ws = load_workspace(&input)?;
            let (_, vol) = ws
                .volume_for_series(None)
                .ok_or_else(|| anyhow!("no 3D DICOM volume available"))?;
            let preset_spec =
                IsosurfacePreset::from_name(&preset).unwrap_or(IsosurfacePreset::BONE);
            let opts = IsosurfaceOptions {
                threshold_hu: threshold_hu.unwrap_or(preset_spec.threshold_hu),
                stride: stride.max(1),
                smooth_iterations: smooth,
                unit_scale: 1.0,
                center_at_origin: true,
            };
            let stats = export_volume_mesh(&vol, preset_spec, opts, &out)?;
            println!(
                "Exported {} ({} verts, {} tris, {:.1} mm²)",
                out.display(),
                stats.vertex_count,
                stats.triangle_count,
                stats.surface_area_mm2
            );
            if let Some(pt_path) = pathtrace_out {
                let (mesh, _) = extract_isosurface(
                    &vol,
                    IsosurfaceOptions {
                        unit_scale: 0.01,
                        ..opts
                    },
                )?;
                let scene = build_quick3d_scene("QuickDICOM Export", mesh, preset_spec);
                let out_img = render_pathtrace(
                    &scene,
                    PathTraceOptions {
                        width: 640,
                        height: 480,
                        samples: 12,
                        max_bounces: 4,
                        seed: 42,
                        denoise: true,
                        background: ExportBackground::Sky,
                    },
                    None,
                )?;
                out_img.write_png(&pt_path)?;
                println!("Path-traced preview via Quick3D -> {}", pt_path.display());
            }
            Ok(())
        }
        Commands::Anonymize { input, out } => {
            let ws = load_workspace(&input)?;
            let res = ws.apply_action(json!({
                "action": "anonymize_export",
                "output_path": out.to_string_lossy(),
            }))?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Commands::Mcp => mcp::run_stdio_mcp(),
        Commands::Viewer { input } => {
            #[cfg(feature = "gui")]
            {
                gui::run_viewer(input.as_deref())
            }
            #[cfg(not(feature = "gui"))]
            {
                let _ = input;
                anyhow::bail!(
                    "GUI viewer requires the `gui` feature. Run with:\n  cargo run --features gui -p quickdicom -- viewer"
                );
            }
        }
        Commands::Screenshot {
            input,
            tab,
            out,
            width,
            height,
        } => {
            #[cfg(feature = "gui")]
            {
                gui::capture_headless_ui_screenshot(input.as_deref(), &tab, &out, width, height)?;
                println!(
                    "Rendered headless UI screenshot ({width}x{height}, tab={tab}) -> {}",
                    out.display()
                );
                Ok(())
            }
            #[cfg(not(feature = "gui"))]
            {
                let _ = (input, tab, out, width, height);
                anyhow::bail!("UI screenshot requires `--features gui`");
            }
        }
    }
}
