<div align="center">

# QuickDICOM

**纯 Rust · 零 VTK/ITK · WGPU 实时 3D 医疗影像工作台、Surface Nets 骨骼重建与 AI MCP 引擎**

**Pure-Rust, Zero-VTK/ITK DICOM Viewer, WGPU Real-Time 3D Volume Renderer, Surface Nets STL/GLB Exporter & AI MCP Server**

[![Rust](https://img.shields.io/badge/Rust-100%25_Pure_Rust-000000?logo=rust)](https://www.rust-lang.org/)
[![WGPU](https://img.shields.io/badge/WGPU-3D_Texture_Raymarch-1D9E75)](https://wgpu.rs/)
[![Quick3D](https://img.shields.io/badge/Bridge-Quick3D_v0.2.0-2E81FF)](https://github.com/quickagent-lab/quick3d)
[![MCP](https://img.shields.io/badge/Protocol-MCP_Stdio-7C3AED)](https://modelcontextprotocol.io/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE)

> **Research & Engineering Notice / 免责声明**
> For research, education, and software development only — **not cleared as a clinical diagnostic medical device (FDA / CE / NMPA)**.
> 仅用于科研、教学、算法验证与辅助阅片软件开发，不替代执业医师的最终临床诊断。

</div>

---

## Visual Showcase · 实机渲染效果

All images below were generated directly by `cargo run --release -p quickdicom -- demo` from the built-in synthetic Chest CT phantom (zero external DICOM files required):

| 2×2 Quad MPR + 3D Volume (`quad_mpr_3d.png`) | WGPU 3D Texture Bone (`wgpu_bone_3d.png`) |
| :---: | :---: |
| ![Quad MPR 3D](assets/showcase/quad_mpr_3d.png) | ![WGPU Bone 3D](assets/showcase/wgpu_bone_3d.png) |

| WGPU 3D Thorax + Front Clip (`wgpu_thorax_clip.png`) | Surface Nets Mesh → Quick3D Path Tracing (`quick3d_bone_pathtrace.png`) |
| :---: | :---: |
| ![WGPU Thorax Clip](assets/showcase/wgpu_thorax_clip.png) | ![Quick3D Path-Traced Bone](assets/showcase/quick3d_bone_pathtrace.png) |

---

## Why QuickDICOM? · 核心亮点

Traditional open-source medical imaging stacks (3D Slicer, VTK, ITK, OHIF) require multi-gigabyte C++/Python/Node toolchains. **QuickDICOM** compiles into a single dependency-free Rust binary while sharing 3D camera, navigation, and path-tracing primitives with **[Quick3D](https://github.com/quickagent-lab/quick3d)**:

- **100% Pure-Rust DICOM Core (`qa-med-core`)**
  - Standard DICOM Part 10, directories, DICOMDIR, multi-frame & JPEG2000 decoding (`dicom-object` / `dicom-pixeldata`).
  - True 16-bit calibrated **Hounsfield Unit (HU)** pixel pipeline, clinical WL/WW presets (`lung`, `mediastinum`, `bone`, `brain`, `liver`, `angio`), pseudo-color LUTs, and real physical millimeter measurements (`ruler`, `RECIST`, `ROI ellipse/polygon`, `angle/Cobb`).
  - Orthogonal **MPR (Axial / Coronal / Sagittal)** with thick-slab **MIP / MinIP / Average** & synchronized 3D crosshairs.
  - One-click **PHI De-identification / Anonymization** exporting clean `.zip` archives.
- **WGPU 27 Real-Time 3D Texture Volume Renderer (`qa-med-renderer`)**
  - Uploads HU volumes once into a hardware-interpolated **3D GPU texture** (`TextureDimension::D3`) with instant 1D Transfer Function LUT swapping (`bone`, `thorax`, `vessels`, `airways`, `soft_tissue`, `skin`), Blinn-Phong + rim clinical lighting, interleaved gradient noise jitter, and interactive front clip planes.
  - Automatic CPU `rayon` fallback for headless GPU-less cloud servers and CI pipelines.
- **Surface Nets Isosurface Reconstruction → Quick3D Bridge**
  - Extracts watertight, Taubin-smoothed triangle meshes at any HU threshold (`qa_3d_core::MeshData`).
  - Exports **Binary STL** (exact physical millimeters for 3D-printed surgical guides), **GLB**, and **OBJ+MTL** directly compatible with **Quick3D** (for WGSL/BVH path tracing & implant clearance collision linting).
- **Shared Studio 3D Controls (`qa-med-iced` + `qa-3d-iced`)**
  - Directly reuses `qa-3d-core::Camera3D` and `qa-3d-iced`'s **Orientation Cube** configured with clinical radiological anatomical labels (**`A / P / L / R / S / I`**), 3D Gizmo handles, and progressive idle refinement.
- **Embedded Mini QuickAgent (`qa-mini-agent`)**
  - In-process domain-only AI companion scoped strictly to QuickDICOM's medical imaging tools (zero shell / arbitrary filesystem tools), sharing live `MedicalWorkspace` state so every AI windowing / MPR / 3D / STL action updates the viewport instantaneously.
  - Built-in **⚙ Model Settings** modal supporting:
    - **Built-in Company Intranet DeepSeek** (configurable via compile-time `QA_BUILTIN_DEEPSEEK_URL` / `QA_BUILTIN_DEEPSEEK_KEY` / `QA_BUILTIN_DEEPSEEK_MODEL`, sidecar `ai_preset.json` next to the binary, or one-click import from an existing local QuickAgent `providers.yml` — zero secrets hardcoded in source!)
    - One-click switching to **DeepSeek Official API**, **Local Ollama (offline hospital intranet)**, or any **OpenAI-compatible endpoint**, with connectivity test and local persistence.
- **Native AI MCP Server (`quickdicom mcp`)**
  - 10 JSON-RPC 2.0 stdio tools ready for **Claude Code**, **Cursor**, **Codex**, and **[QuickAgent](https://github.com/quickagent-lab/quickagent)**, returning embedded PNG captures directly to multimodal models.

---

## Architecture · 架构复用关系

```text
quick3d (v0.2.0)
 ├── qa-3d-core       ──► Camera3D, StandardView, MeshData, GLB/OBJ export, BVH Path Tracer
 ├── qa-3d-renderer   ──► WGPU 27 PBR / WGSL rendering primitives
 └── qa-3d-iced       ──► OrientationCube (Studio & Anatomical A/P/L/R/S/I), Gizmo, ProgressiveRefineState
        ▲
        │ (zero code duplication)
        │
quickdicom
 ├── crates/qa-med-core       ──► DICOM IO, 16-bit HU, MPR/MIP, Measurements, PHI Anonymize, Surface Nets
 ├── crates/qa-med-renderer   ──► WGPU 27 3D-Texture Ray Marching + CPU rayon fallback
 ├── crates/qa-med-iced       ──► Native Iced WGPU 3D Medical Viewport (A/P/L/R/S/I cube & Orbit/Pan/Zoom)
 └── crates/quickdicom        ──► Single binary: CLI · MCP Server · Optional Standalone GUI (`--features gui`)
```

---

## Quick Start · 快速上手

### 1. Run the Zero-Data Demo (Built-in Chest CT Phantom)

```bash
cargo run --release -p quickdicom -- demo --out ./demo_out
```

Generates `quad_mpr_3d.png`, `wgpu_bone_3d.png`, `wgpu_thorax_clip.png`, `bone_cage.stl`, `bone_cage.glb`, and `quick3d_bone_pathtrace.png`.

### 2. CLI Commands on Real DICOM Directories

```bash
# Inspect studies, series, physical voxel spacing & default WL/WW
quickdicom info /path/to/dicom_dir

# Render 2x2 Quad MPR+3D or WGPU 3D volume directly to PNG
quickdicom render /path/to/dicom_dir --mode quad --preset thorax --out preview.png
quickdicom render /path/to/dicom_dir --mode 3d --preset bone --yaw -30 --pitch 15 --clip 0.2 --out bone_3d.png

# Extract watertight bone/vessel mesh to STL (mm) or GLB + optional Quick3D path-traced render
quickdicom export-mesh /path/to/dicom_dir --preset bone --out bone.stl --pathtrace-out bone_pt.png

# Strip patient PHI tags into an anonymized ZIP archive
quickdicom anonymize /path/to/dicom_dir --out anonymized_study.zip
```

### 3. Launch Native Desktop 3D Viewer + Embedded Mini QuickAgent (`--features gui`)

```bash
cargo run --release --features gui -p quickdicom -- viewer
# Or open a local DICOM directory:
cargo run --release --features gui -p quickdicom -- viewer /path/to/dicom_dir

# Optional: build an internal company edition with pre-wired intranet DeepSeek defaults
QA_BUILTIN_DEEPSEEK_URL="http://<intranet-host>/v1" \
QA_BUILTIN_DEEPSEEK_MODEL="deepseek-chat" \
cargo build --release --features gui -p quickdicom
```

Alternatively, place a sidecar `ai_preset.json` beside the executable or click **⚙ 模型设置** in the top bar to switch models, import DeepSeek from an existing QuickAgent installation, or test connectivity.

Controls match Quick3D Studio: **LMB** Orbit (3D) / Drag Crosshair Sync (MPR) · **RMB** Window/Level (2D) or Pan (3D) · **MMB** Pan · **Wheel** Slice/Zoom · Click any face on the **A/P/L/R/S/I** Anatomical Cube to snap to exact orthographic standard views.

### 4. Connect as an MCP Server (Claude Code / Cursor / Codex / QuickAgent)

```json
{
  "mcpServers": {
    "quickdicom": {
      "command": "quickdicom",
      "args": ["mcp"]
    }
  }
}
```

Available MCP tools: `dicom_open`, `dicom_state`, `dicom_set_window`, `dicom_set_mpr`, `dicom_set_3d`, `dicom_probe_hu`, `dicom_measure`, `dicom_capture`, `dicom_export_mesh`, `dicom_anonymize`.

---

## Part of the QuickAgent Lab Ecosystem

| Repository | Focus |
| :--- | :--- |
| **[quickagent](https://github.com/quickagent-lab/quickagent)** | 100% Rust AI-native desktop workspace, resumable JS-VM & executable Blueprint KG |
| **[quick3d](https://github.com/quickagent-lab/quick3d)** | Pure-Rust, zero-Blender AI 3D modeling & WGSL GPU path tracer |
| **[quickoffice](https://github.com/quickagent-lab/quickoffice)** | Pure-Rust Word / Excel / PPT / PDF creation & Typst export engine |
| **[quickdicom](https://github.com/quickagent-lab/quickdicom)** | Pure-Rust DICOM viewer, WGPU 3D volume renderer & Surface Nets STL/GLB exporter |
| **[hermitCrab](https://github.com/quickagent-lab/hermitCrab)** | Non-Transformer 780KB algebraic operator reasoning brain (~2.8ms CPU) |

## License

Apache-2.0 — see [LICENSE](LICENSE).
