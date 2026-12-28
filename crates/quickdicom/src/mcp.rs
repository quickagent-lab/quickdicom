//! JSON-RPC 2.0 stdio MCP Server for QuickDICOM.
//! Lets Claude Code, Cursor, Codex, and QuickAgent control DICOM viewing, MPR/MIP,
//! WGPU 3D volume rendering, HU/mm measurements, PHI anonymization, and Surface Nets STL/GLB export.

use std::io::{self, BufRead, Write};
use std::path::Path;

use anyhow::Result;
use base64::Engine;
use qa_med_core::workspace::MedicalWorkspace;
use serde_json::{Value, json};

pub fn run_stdio_mcp() -> Result<()> {
    let ws = MedicalWorkspace::new();
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                writeln!(stdout, "{}", serde_json::to_string(&err)?)?;
                stdout.flush()?;
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req["method"].as_str().unwrap_or("");
        if id.is_none() {
            // Notification (e.g. notifications/initialized) — no response required
            continue;
        }
        let id = id.unwrap();

        let response = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": {
                        "name": "quickdicom",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }),
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tool_definitions() }
            }),
            "tools/call" => {
                let name = req["params"]["name"].as_str().unwrap_or("");
                let args = req["params"]
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                match dispatch_tool(&ws, name, args) {
                    Ok(content) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "content": content, "isError": false }
                    }),
                    Err(e) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": format!("Error: {e}") }],
                            "isError": true
                        }
                    }),
                }
            }
            other => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("Method not found: {other}") }
            }),
        };

        writeln!(stdout, "{}", serde_json::to_string(&response)?)?;
        stdout.flush()?;
    }
    Ok(())
}

fn dispatch_tool(ws: &MedicalWorkspace, name: &str, mut args: Value) -> Result<Vec<Value>> {
    match name {
        "dicom_open" => {
            if args["demo"].as_bool().unwrap_or(false)
                || args["path"]
                    .as_str()
                    .is_some_and(|p| p.eq_ignore_ascii_case("demo"))
            {
                let dir = std::env::temp_dir().join("quickdicom_mcp_demo");
                let snap = ws.load_demo_phantom(&dir)?;
                Ok(vec![text_json(&snap)])
            } else {
                let path = args["path"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("missing `path` or `demo: true`"))?;
                let append = args["append"].as_bool().unwrap_or(false);
                let snap = ws.open_path_with_mode(Path::new(path), append)?;
                Ok(vec![text_json(&snap)])
            }
        }
        "dicom_state" => Ok(vec![text_json(&ws.snapshot())]),
        "dicom_set_window" => {
            args["action"] = json!("set_window");
            Ok(vec![text_json(&ws.apply_action(args)?)])
        }
        "dicom_set_mpr" => {
            args["action"] = json!("set_mpr");
            Ok(vec![text_json(&ws.apply_action(args)?)])
        }
        "dicom_set_3d" => {
            args["action"] = json!("set_3d");
            Ok(vec![text_json(&ws.apply_action(args)?)])
        }
        "dicom_probe_hu" => {
            args["action"] = json!("probe_hu");
            Ok(vec![text_json(&ws.apply_action(args)?)])
        }
        "dicom_measure" => {
            args["action"] = json!("measure");
            Ok(vec![text_json(&ws.apply_action(args)?)])
        }
        "dicom_capture" => {
            let mode = args["mode"].as_str().unwrap_or("layout");
            let vp = args["viewport"].as_u64().map(|v| v as usize);
            let tile = args["tile_size"].as_u64().unwrap_or(448) as u32;
            let (png, w, h, summary) = ws.render_ai_capture_png(mode, vp, None, tile)?;
            let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
            Ok(vec![
                json!({ "type": "text", "text": format!("{summary} ({w}x{h})") }),
                json!({ "type": "image", "data": b64, "mimeType": "image/png" }),
            ])
        }
        "dicom_export_mesh" => {
            args["action"] = json!("export_mesh");
            Ok(vec![text_json(&ws.apply_action(args)?)])
        }
        "dicom_anonymize" => {
            args["action"] = json!("anonymize_export");
            Ok(vec![text_json(&ws.apply_action(args)?)])
        }
        other => anyhow::bail!("Unknown QuickDICOM tool: {other}"),
    }
}

fn text_json<T: serde::Serialize>(v: &T) -> Value {
    json!({
        "type": "text",
        "text": serde_json::to_string_pretty(v).unwrap_or_else(|_| "{}".into())
    })
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "dicom_open",
            "description": "Open a local DICOM file/directory or load the built-in synthetic dual-timepoint Chest CT phantom (`demo: true`).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Local DICOM file or directory path" },
                    "demo": { "type": "boolean", "description": "Load built-in synthetic Chest CT phantom" },
                    "append": { "type": "boolean", "description": "Append to loaded studies instead of replacing" }
                }
            }
        },
        {
            "name": "dicom_state",
            "description": "Get loaded DICOM studies, series metadata, physical voxel spacing, viewport states, and measurements.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "dicom_set_window",
            "description": "Set clinical window level/width (WL/WW) or apply preset (`lung`, `mediastinum`, `bone`, `brain`, `liver`, `angio`).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "viewport": { "type": "integer" },
                    "preset": { "type": "string" },
                    "wc": { "type": "number" },
                    "ww": { "type": "number" }
                }
            }
        },
        {
            "name": "dicom_set_mpr",
            "description": "Configure orthogonal MPR (Axial/Coronal/Sagittal) or switch to classic 2x2 Quad MPR+3D mode (`quad_mpr_3d: true`).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "quad_mpr_3d": { "type": "boolean" },
                    "viewport": { "type": "integer" },
                    "view_mode": { "type": "string", "enum": ["axial", "coronal", "sagittal", "volume_3d"] }
                }
            }
        },
        {
            "name": "dicom_set_3d",
            "description": "Control 3D volume rendering preset (`bone`, `thorax`, `vessels`, `airways`, `soft_tissue`, `skin`), camera yaw/pitch, and clip plane depth.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "viewport": { "type": "integer" },
                    "preset": { "type": "string" },
                    "yaw_deg": { "type": "number" },
                    "pitch_deg": { "type": "number" },
                    "clip": { "type": "number" }
                }
            }
        },
        {
            "name": "dicom_probe_hu",
            "description": "Sample exact calibrated Hounsfield Unit (HU) at normalized coordinates `(x, y)` in `[0, 1]`.",
            "inputSchema": {
                "type": "object",
                "required": ["x", "y"],
                "properties": {
                    "viewport": { "type": "integer" },
                    "x": { "type": "number" },
                    "y": { "type": "number" }
                }
            }
        },
        {
            "name": "dicom_measure",
            "description": "Add quantitative measurements (`ruler`, `recist`, `roi_ellipse`, `angle`) in real physical mm and HU statistics.",
            "inputSchema": {
                "type": "object",
                "required": ["kind", "points"],
                "properties": {
                    "viewport": { "type": "integer" },
                    "kind": { "type": "string" },
                    "points": { "type": "array" },
                    "label": { "type": "string" }
                }
            }
        },
        {
            "name": "dicom_capture",
            "description": "Render and return an embedded PNG image (`layout`, `viewport`, `windows`, or `slices` contact sheet) for multimodal visual inspection.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": { "type": "string", "enum": ["layout", "viewport", "windows", "slices"] },
                    "viewport": { "type": "integer" },
                    "tile_size": { "type": "integer" }
                }
            }
        },
        {
            "name": "dicom_export_mesh",
            "description": "Extract a watertight 3D isosurface mesh (Surface Nets) at a clinical HU threshold and export to `.stl` (3D printing), `.glb`, or `.obj` (Quick3D compatible).",
            "inputSchema": {
                "type": "object",
                "required": ["output_path"],
                "properties": {
                    "output_path": { "type": "string" },
                    "preset": { "type": "string", "enum": ["bone", "vessels", "soft_tissue", "skin"] },
                    "threshold_hu": { "type": "number" },
                    "stride": { "type": "integer" },
                    "smooth_iterations": { "type": "integer" }
                }
            }
        },
        {
            "name": "dicom_anonymize",
            "description": "De-identify loaded DICOM series by stripping patient PHI tags and exporting a clean ZIP archive.",
            "inputSchema": {
                "type": "object",
                "required": ["output_path"],
                "properties": {
                    "output_path": { "type": "string" }
                }
            }
        }
    ])
}
