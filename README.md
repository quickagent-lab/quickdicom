<div align="center">

# QuickDICOM

**纯 Rust · 零 VTK/ITK · WGPU 实时 3D 医疗影像工作台、Surface Nets 骨骼重建与 AI MCP 引擎**

**Pure-Rust, Zero-VTK/ITK DICOM Viewer, WGPU Real-Time 3D Volume Renderer, Surface Nets STL/GLB Exporter & AI MCP Server**

[![Rust](https://img.shields.io/badge/Rust-100%25_Pure_Rust-000000?logo=rust)](https://www.rust-lang.org/)
[![WGPU](https://img.shields.io/badge/WGPU-4x_MSAA_Fresnel_Mesh-1D9E75)](https://wgpu.rs/)
[![Quick3D](https://img.shields.io/badge/Bridge-Quick3D_v0.2.0-2E81FF)](https://github.com/quickagent-lab/quick3d)
[![MCP](https://img.shields.io/badge/Protocol-MCP_Stdio-7C3AED)](https://modelcontextprotocol.io/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE)

> **Research & Engineering Notice / 免责声明**
> For research, education, and software development only — **not cleared as a clinical diagnostic medical device (FDA / CE / NMPA)**.
> 仅用于科研、教学、算法验证与辅助阅片软件开发，不替代执业医师的最终临床诊断。

<br/>

<img src="assets/showcase/ui_mini_agent.png" alt="QuickDICOM Clinical 3D Studio + Embedded Mini QuickAgent" width="100%" />

<sub><b>QuickDICOM Clinical 3D Studio + Embedded Mini QuickAgent</b> — 真实 <code>LIDC-IDRI-0068</code> (<code>512×512×261</code>) 纯 Rust 原生 Iced + WGPU 4× MSAA 工作台：左侧 3 联 MPR 切片栈 · 中央临床珊瑚 3D 胸廓与 6 图层快切 · 右侧独立 AI 助手（支持图片 / Word / PDF / 影像目录上传与自动扫描打开病例）。</sub>

</div>

---

## Desktop Clinical Studio · 病灶检出与局部特写工作台

<p align="center">
  <img src="assets/showcase/ui_clinical_studio.png" alt="QuickDICOM Clinical Findings & Nodule Closeup Workbench" width="100%" />
</p>

<sub>切换右侧「病灶检出」标签：纯 Rust 自动检出孤立肺结节、标注密度特征与三维体积，并联动底部翡翠准星局部肺窗特写与「一键让 Mini QuickAgent 解读」；「解剖分层」标签内置临床解剖组合预设与 6 层独立透明度精调。</sub>

---

## Visual Showcase · 真实 `LIDC-IDRI-0068` (`512×512×261`) 纯 Rust 实机渲染

All images below were reconstructed **100% in Pure Rust (< 0.9 s end-to-end)** directly from raw public **TCIA `LIDC-IDRI-0068`** (`512×512×261`, `1.25 mm` contrast chest CT) DICOMs — **zero Python, zero TotalSegmentator, zero pre-baked GLTF models**:
- `0.18 s` DICOM decode → `0.35 s` 6-layer thoracic segmentation & automatic 3D nodule detection → `0.35 s` parallel Surface Nets + Taubin smoothing (`2.17M` smooth triangles) → **WGPU 27 Hardware 4× MSAA** real-time rendering.

| Fresnel X-Ray Multi-Layer · Clinical Coral (`透视 · 临床珊瑚色板`) | Exploded Anatomy + Emerald CT Slice Plane (`结构拆解 + 切面联动`) |
| :---: | :---: |
| ![Thorax X-Ray Annotated](assets/showcase/thorax_xray_annotated.png) | ![Thorax Exploded Layers](assets/showcase/thorax_exploded_layers.png) |

| Realistic Anatomical Studio PBR (`解剖写实 · 4× MSAA`) | Nebula Holographic Starlight (`全息星云 · 4× MSAA`) |
| :---: | :---: |
| ![Thorax Realistic 3D](assets/showcase/thorax_realistic_3d.png) | ![Thorax Nebula 3D](assets/showcase/thorax_nebula_3d.png) |

| Synchronized 2×2 Radiological MPR + 3D (`512×512×261` 肺窗四联) | Surface Nets Skeleton → Quick3D BVH Path Tracing (`骨骼重建 → Quick3D 光追`) |
| :---: | :---: |
| ![Quad MPR 3D](assets/showcase/quad_mpr_3d.png) | ![Quick3D Path-Traced Skeleton](assets/showcase/quick3d_bone_pathtrace.png) |

<sub>CT sample data: Public TCIA / NCI IDC **LIDC-IDRI-0068** (`512×512×261`, `1.25 mm`, CC BY 3.0 — Armato et al., *Medical Physics* 2011; Clark et al., *JDI* 2013). Raw DICOMs are not bundled in this repository; run `quickdicom demo` for the built-in zero-data HD phantom or `quickdicom demo --input /path/to/dicom_dir` on any local chest CT.</sub>

---

## Why QuickDICOM? · 核心亮点

Traditional open-source medical imaging stacks (3D Slicer, VTK, ITK, OHIF) require multi-gigabyte C++/Python/Node toolchains. **QuickDICOM** compiles into a single dependency-free Rust binary while sharing 3D camera, navigation, and path-tracing primitives with **[Quick3D](https://github.com/quickagent-lab/quick3d)**:

- **100% Pure-Rust DICOM Core (`qa-med-core`)**
  - Standard DICOM Part 10, directories, DICOMDIR, multi-frame & JPEG2000 decoding (`dicom-object` / `dicom-pixeldata`).
  - True 16-bit calibrated **Hounsfield Unit (HU)** pixel pipeline, clinical WL/WW presets (`lung`, `mediastinum`, `bone`, `brain`, `liver`, `angio`), pseudo-color LUTs, and real physical millimeter measurements (`ruler`, `RECIST`, `ROI ellipse/polygon`, `angle/Cobb`).
  - Orthogonal **MPR (Axial / Coronal / Sagittal)** with thick-slab **MIP / MinIP / Average** & synchronized 3D crosshairs.
  - One-click **PHI De-identification / Anonymization** exporting clean `.zip` archives.
- **WGPU 27 Hardware 4× MSAA Multi-Layer Smooth Mesh Renderer (`qa-med-renderer` + `qa-med-core::anatomy_mesh`)**
  - Pure-Rust real-CT thoracic segmentation (`qa-med-core::anatomy`) strips the CT scanner table automatically, extracts a smooth closed pleural envelope, leak-proof trachea/main bronchi, MAX-pooled fine branching pulmonary vasculature, organic mediastinal heart, thoracic skeleton, and focal 3D pulmonary nodules — then runs parallel flat-array Surface Nets + volume-preserving Taubin smoothing (`~0.85 s` total on `512×512×261` CT).
  - **3 Real-Time 4× MSAA Visual Modes**: **透视 (Fresnel X-Ray Glass)** with crystal-clear ice-blue lung lobes, glowing turquoise vascular coral & golden nodules; **写实 (Anatomical Studio PBR)**; and **星云 (Nebula Hologram)** — with zero-rebuild GPU vertex-shader **Exploded View (`结构拆解`)**, live textured 3D **Axial CT Slice Plane (`切面联动`)**, and **3D Nodule Callout Pins**.
  - Keeps full `R16Float` 3D-texture volume ray-marching + CPU `rayon` fallback for headless GPU-less cloud servers and CI pipelines.
- **QuickDICOM Clinical 3D Studio UI (`quickdicom viewer`, Obsidian Graphite + Surgical Emerald)**
  - **Left (`304px`)**: Equal-width vertical **3-Slice Radiological MPR Film Strip** (`Axial / Coronal / Sagittal`) with lung/mediastinum/bone window presets, live crosshair drag, and WL/WW undo/reset.
  - **Center (`Fill`)**: Expansive **4× MSAA 3D Stage** featuring a centered floating **Mode + 3D Palette** switcher (**`临床珊瑚` · `翡翠显微` · `冰蓝经典`**), shared `qa-3d-iced` **`A / P / L / R / S / I`** Anatomical Orientation Cube, bottom **6-layer quick-toggle colored chips**, Exploded View slider, live CT slice plane & STL export.
  - **Right (`328px`)**: Unified **3-Tab Smart Inspector Drawer** (**`病灶检出`** with density tags, lung-window closeup & one-click AI lesion explain · **`解剖分层`** with clinical combo presets & per-layer sliders · **`AI 助手`** powered by the embedded **Mini QuickAgent**).
- **Surface Nets Isosurface Reconstruction → Quick3D Bridge**
  - Extracts watertight, Taubin-smoothed triangle meshes at any HU threshold (`qa_3d_core::MeshData`).
  - Exports **Binary STL** (exact physical millimeters for 3D-printed surgical guides), **GLB**, and **OBJ+MTL** directly compatible with **Quick3D** (for WGSL/BVH path tracing & implant clearance collision linting).
- **Shared Studio 3D Controls (`qa-med-iced` + `qa-3d-iced`)**
  - Directly reuses `qa-3d-core::Camera3D` and `qa-3d-iced`'s **Orientation Cube** configured with clinical radiological anatomical labels (**`A / P / L / R / S / I`**), 3D Gizmo handles, and progressive idle refinement.
- **Embedded Mini QuickAgent (`qa-mini-agent`)**
  - In-process domain-only AI companion scoped strictly to QuickDICOM's 13 medical imaging tools (zero shell / arbitrary file write tools), sharing live `MedicalWorkspace` state so every AI windowing / MPR / 3D / folder-open action updates the viewport instantaneously.
  - **Image, Document & Imaging-Folder Attachments**: Click **`+ 图/文档`** or **`+ 影像目录`** in the AI composer to attach `.png/.jpg/.webp` report screenshots (sent as OpenAI multimodal `image_url` when vision is enabled), `.docx/.pdf/.txt/.md/.csv/.json` prior medical reports (pure-Rust text extraction), or local DICOM/ZIP folders.
  - **Safe Folder Discovery → Auto-Open**: Ask Mini QuickAgent to scan a local folder (`dicom_browse_folder`), locate a matching patient CT series, automatically open it in the live 3D/MPR workbench (`dicom_open`), and cross-reference findings with prior report documents (`medical_read_document`).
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
 ├── crates/qa-med-renderer   ──► WGPU 27 R16Float 3D-Texture Ray Marching (4x RGSS SSAA) + CPU fallback
 ├── crates/qa-med-iced       ──► Native Iced WGPU 3D Medical Viewport (A/P/L/R/S/I cube & Orbit/Pan/Zoom)
 ├── crates/qa-mini-agent     ──► Reusable embeddable Mini QuickAgent (domain-only tools + Model Settings)
 └── crates/quickdicom        ──► Single binary: CLI · MCP Server · Standalone AI Desktop GUI (`--features gui`)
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

## Building with Embedded Mini QuickAgent · 内置 Mini QuickAgent 打包与私域模型指南

`QuickDICOM` ships with an in-process, domain-scoped **Mini QuickAgent** (`crates/qa-mini-agent`) that controls **only** QuickDICOM's medical imaging tools (zero shell / arbitrary filesystem access) and refreshes the 2D MPR & WGPU 3D viewports in real time.

### A. Build an Internal / Hospital Edition with Pre-Wired Intranet Model (Zero Hardcoded Secrets)

Never commit private intranet URLs or API keys into source code. Inject them cleanly at compile time:

**Linux / macOS (bash):**
```bash
QA_BUILTIN_DEEPSEEK_URL="http://<company-or-hospital-intranet>/v1" \
QA_BUILTIN_DEEPSEEK_KEY="<optional-api-key>" \
QA_BUILTIN_DEEPSEEK_MODEL="deepseek-chat" \
cargo build --release --features gui -p quickdicom
```

**Windows (PowerShell):**
```powershell
$env:QA_BUILTIN_DEEPSEEK_URL = "http://<company-or-hospital-intranet>/v1"
$env:QA_BUILTIN_DEEPSEEK_KEY = "<optional-api-key>"
$env:QA_BUILTIN_DEEPSEEK_MODEL = "deepseek-chat"
cargo build --release --features gui -p quickdicom
```

The resulting single executable (`target/release/quickdicom` or `quickdicom.exe`) opens with the internal model ready out of the box — colleagues just double-click and start chatting. If opened outside the intranet, Mini QuickAgent detects the private endpoint and prompts the user to switch via **⚙ 模型设置**.

### B. Portable Sidecar Config (`ai_preset.json`, No Recompile Needed)

Place an `ai_preset.json` file beside the `quickdicom` binary (ideal for distributing green packages across different departments/hospitals):

```json
{
  "preset": "builtin_company_deep_seek",
  "display_name": "内置 DeepSeek (公司内网)",
  "base_url": "http://10.x.x.x:8000/v1",
  "api_key": "",
  "model": "deepseek-chat",
  "enable_vision": false,
  "max_tokens": 4096,
  "temperature": 0.2,
  "intranet_only": true
}
```

### C. Model Configuration Resolution Order

| Priority | Source | Notes |
| :---: | :--- | :--- |
| 1 | User-saved `mini_agent.json` | Saved by **⚙ 模型设置** (`~/.config/quickdicom/mini_agent.json` on Linux, `%APPDATA%\quickdicom\mini_agent.json` on Windows, `~/Library/Application Support/quickdicom/mini_agent.json` on macOS) |
| 2 | Runtime env overrides | `QA_MINI_BASE_URL`, `QA_MINI_API_KEY`, `QA_MINI_MODEL` |
| 3 | Sidecar `ai_preset.json` | Placed next to the executable or working directory |
| 4 | Compile-time built-in env | `QA_BUILTIN_DEEPSEEK_URL`, `QA_BUILTIN_DEEPSEEK_KEY`, `QA_BUILTIN_DEEPSEEK_MODEL` |
| 5 | Existing QuickAgent install | Auto-imports DeepSeek from local QuickAgent `providers.yml` (also triggerable via one-click button in **⚙ 模型设置**) |
| 6 | Default presets | Switchable in UI between Company DeepSeek, DeepSeek Official, Local Ollama (`http://127.0.0.1:11434/v1`), OpenAI-compatible, or Custom |

### D. Reuse `qa-mini-agent` in Your Own Vertical Rust App

Any Rust application (3D, CAD, Office, Audio, Scientific UI) can embed the same Mini QuickAgent in ~20 lines by implementing `qa_mini_agent::MiniAgentDomain`:

```rust
use anyhow::Result;
use qa_mini_agent::{MiniAgentDomain, ToolOutput};
use serde_json::{Value, json};

struct MyAppDomain { /* Arc<MyAppState> */ }

impl MiniAgentDomain for MyAppDomain {
    fn domain_name(&self) -> &str { "MyApp AI Assistant" }
    fn system_prompt(&self) -> String { "You control MyApp strictly through its safe domain tools.".into() }
    fn tool_definitions(&self) -> Vec<Value> {
        vec![json!({
            "name": "my_tool",
            "description": "Mutate live MyApp state",
            "inputSchema": { "type": "object", "properties": {} }
        })]
    }
    fn execute_tool(&self, name: &str, args: Value) -> Result<ToolOutput> {
        // Mutate shared state in-process; return mutated_state = true so the UI refreshes immediately
        Ok(ToolOutput::text_only(format!("Executed {name} with {args}"), true))
    }
}
```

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
