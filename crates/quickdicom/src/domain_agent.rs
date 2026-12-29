//! Domain adapter binding `qa-mini-agent` strictly to QuickDICOM's in-process `MedicalWorkspace`.
//! Zero shell / arbitrary file / unrelated tools — dedicated purely to radiological viewing & 3D reconstruction.

use std::sync::Arc;

use anyhow::Result;
use qa_med_core::workspace::MedicalWorkspace;
use qa_mini_agent::{MiniAgentDomain, ToolOutput};
use serde_json::{Value, json};

pub struct MedicalMiniDomain {
    pub workspace: Arc<MedicalWorkspace>,
}

impl MedicalMiniDomain {
    pub fn new(workspace: Arc<MedicalWorkspace>) -> Self {
        Self { workspace }
    }
}

impl MiniAgentDomain for MedicalMiniDomain {
    fn domain_name(&self) -> &str {
        "QuickDICOM 医疗影像助手"
    }

    fn system_prompt(&self) -> String {
        "你是内置于 QuickDICOM 医疗影像工作台的专属 AI 辅助阅片助手（Mini QuickAgent）。\n\
         你的职责是严格使用提供的医疗影像工具帮助用户完成：排片布局切换、窗宽窗位调窗、MPR/3D 容积重建与剖切、\
         HU 密度探测、毫米级定量测距/ROI 统计、骨骼/血管 3D 网格重建导出（STL/GLB）以及隐私脱敏。\n\
         重要原则：\n\
         1. 每次修改视口、调窗、切换四联 MPR+3D 或 3D 预设时，直接调用工具执行，界面会实时同步刷新。\n\
         2. 回答简洁专业，用中文汇报关键参数（窗宽/窗位、层号、HU 值、毫米尺寸或导出路径）。\n\
         3. 仅用于科研、教学与辅助阅片，严禁替代执业医师下达最终临床诊断结论。"
            .to_string()
    }

    fn tool_definitions(&self) -> Vec<Value> {
        vec![
            json!({
                "name": "dicom_state",
                "description": "获取当前已载入的 DICOM 病例列表、序列参数、像素物理间距、各视口窗宽窗位和 3D 状态。",
                "inputSchema": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "dicom_set_window",
                "description": "切换临床窗位预设（lung/mediastinum/bone/brain/abdomen/soft_tissue/vessel/default/auto）或精确设置窗宽窗位。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "viewport": { "type": "integer", "description": "视口编号 0..3，默认当前激活视口" },
                        "preset": { "type": "string", "description": "预设名称：lung, mediastinum, bone, brain, abdomen, vessel, default, auto" },
                        "window_center": { "type": "number" },
                        "window_width": { "type": "number" },
                        "apply_all": { "type": "boolean" }
                    }
                }
            }),
            json!({
                "name": "dicom_set_mpr",
                "description": "一键开启经典 2x2 四联 MPR+3D（quad_mpr_3d: true）或切换单个视口的切面模式（axial/coronal/sagittal/volume3d）与十字定位点。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "quad_mpr_3d": { "type": "boolean" },
                        "viewport": { "type": "integer" },
                        "view_mode": { "type": "string", "enum": ["axial", "coronal", "sagittal", "volume3d"] },
                        "show_crosshair": { "type": "boolean" },
                        "crosshair_norm": {
                            "type": "array",
                            "items": { "type": "number" },
                            "description": "归一化三维十字线坐标 [x, y, z]，范围 0..1"
                        }
                    }
                }
            }),
            json!({
                "name": "dicom_set_layout",
                "description": "切换视口排片布局：1x1, 1x2, 2x1, 2x2。",
                "inputSchema": {
                    "type": "object",
                    "required": ["layout"],
                    "properties": {
                        "layout": { "type": "string", "enum": ["1x1", "1x2", "2x1", "2x2"] }
                    }
                }
            }),
            json!({
                "name": "dicom_set_3d",
                "description": "设置 3D 容积渲染预设（bone/thorax/vessels/airways/soft_tissue/skin）、相机角度（yaw_deg/pitch_deg）和前壁裁剪深度（clip: 0..0.85）。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "viewport": { "type": "integer" },
                        "preset": { "type": "string", "enum": ["bone", "thorax", "vessels", "airways", "soft_tissue", "skin"] },
                        "yaw_deg": { "type": "number" },
                        "pitch_deg": { "type": "number" },
                        "clip": { "type": "number" },
                        "reset": { "type": "boolean" }
                    }
                }
            }),
            json!({
                "name": "dicom_goto_slice",
                "description": "跳转到指定层号（1-based slice）或按 delta 翻层。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "viewport": { "type": "integer" },
                        "slice": { "type": "integer" },
                        "delta": { "type": "integer" }
                    }
                }
            }),
            json!({
                "name": "dicom_reset_view",
                "description": "重置指定视口的缩放、平移、旋转、LUT 及默认灰度窗宽窗位。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "viewport": { "type": "integer" }
                    }
                }
            }),
            json!({
                "name": "dicom_probe_hu",
                "description": "探测当前切片指定像素或归一化坐标处的真实 calibrated HU 值。",
                "inputSchema": {
                    "type": "object",
                    "required": ["x", "y"],
                    "properties": {
                        "viewport": { "type": "integer" },
                        "x": { "type": "number" },
                        "y": { "type": "number" }
                    }
                }
            }),
            json!({
                "name": "dicom_capture",
                "description": "截取当前视口或四联/多窗位拼图用于视觉分析（mode: layout | viewport | windows | slices）。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "mode": { "type": "string", "enum": ["layout", "viewport", "windows", "slices"] },
                        "viewport": { "type": "integer" }
                    }
                }
            }),
            json!({
                "name": "dicom_export_mesh",
                "description": "基于 Surface Nets 从当前 CT 体积提取三维等值面网格，导出为 .stl（3D打印毫米级）、.glb 或 .obj。",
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
            }),
        ]
    }

    fn execute_tool(&self, name: &str, mut args: Value) -> Result<ToolOutput> {
        let ws = &self.workspace;
        match name {
            "dicom_state" => {
                let snap = ws.snapshot();
                Ok(ToolOutput::text_only(serde_json::to_string_pretty(&snap)?, false))
            }
            "dicom_set_window" => {
                args["action"] = json!("set_window");
                let res = ws.apply_action(args)?;
                Ok(ToolOutput::text_only(serde_json::to_string(&res)?, true))
            }
            "dicom_set_mpr" => {
                args["action"] = json!("set_mpr");
                let res = ws.apply_action(args)?;
                Ok(ToolOutput::text_only(serde_json::to_string(&res)?, true))
            }
            "dicom_set_layout" => {
                args["action"] = json!("set_layout");
                let res = ws.apply_action(args)?;
                Ok(ToolOutput::text_only(serde_json::to_string(&res)?, true))
            }
            "dicom_set_3d" => {
                args["action"] = json!("set_3d");
                let res = ws.apply_action(args)?;
                Ok(ToolOutput::text_only(serde_json::to_string(&res)?, true))
            }
            "dicom_goto_slice" => {
                args["action"] = json!("goto_slice");
                let res = ws.apply_action(args)?;
                Ok(ToolOutput::text_only(serde_json::to_string(&res)?, true))
            }
            "dicom_reset_view" => {
                args["action"] = json!("set_transform");
                args["reset"] = json!(true);
                let res = ws.apply_action(args)?;
                Ok(ToolOutput::text_only(serde_json::to_string(&res)?, true))
            }
            "dicom_probe_hu" => {
                args["action"] = json!("probe_hu");
                let res = ws.apply_action(args)?;
                Ok(ToolOutput::text_only(serde_json::to_string(&res)?, true))
            }
            "dicom_capture" => {
                let mode = args["mode"].as_str().unwrap_or("layout");
                let vp = args["viewport"].as_u64().map(|v| v as usize);
                let (png, w, h, summary) = ws.render_ai_capture_png(mode, vp, None, 448)?;
                Ok(ToolOutput {
                    text: format!("已捕获 {summary} ({w}x{h})"),
                    image_png: Some(png),
                    mutated_state: false,
                })
            }
            "dicom_export_mesh" => {
                args["action"] = json!("export_mesh");
                let res = ws.apply_action(args)?;
                Ok(ToolOutput::text_only(serde_json::to_string_pretty(&res)?, false))
            }
            other => anyhow::bail!("未知 QuickDICOM 工具：{other}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mini_domain_executes_medical_tools_and_mutates_live_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let ws = Arc::new(MedicalWorkspace::new());
        ws.load_demo_phantom(dir.path()).unwrap();
        let domain = MedicalMiniDomain::new(Arc::clone(&ws));
        assert_eq!(domain.tool_definitions().len(), 10);

        let r1 = domain
            .execute_tool("dicom_set_mpr", json!({ "quad_mpr_3d": true }))
            .unwrap();
        assert!(r1.mutated_state);
        assert_eq!(ws.snapshot().layout, qa_med_core::model::LayoutMode::Grid2x2);

        let r2 = domain
            .execute_tool("dicom_set_window", json!({ "preset": "lung", "apply_all": true }))
            .unwrap();
        assert!(r2.mutated_state);
        assert!((ws.snapshot().viewports[0].window_center - (-600.0)).abs() < 1e-3);

        let stl_path = dir.path().join("agent_bone.stl");
        let r3 = domain
            .execute_tool(
                "dicom_export_mesh",
                json!({ "preset": "bone", "stride": 2, "output_path": stl_path.to_string_lossy() }),
            )
            .unwrap();
        assert!(!r3.mutated_state);
        assert!(stl_path.is_file());
    }
}
