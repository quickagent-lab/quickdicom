//! Domain adapter binding `qa-mini-agent` strictly to QuickDICOM's in-process `MedicalWorkspace`.
//! Zero shell / arbitrary file write tools — dedicated purely to radiological folder browsing,
//! auto-opening DICOM studies, reading medical reports/images, MPR/3D viewing & STL export.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, bail};
use qa_med_core::workspace::MedicalWorkspace;
use qa_mini_agent::{
    AttachmentKind, MiniAgentDomain, ToolOutput, display_clean_path, has_dicom_magic,
    load_attachment_from_path, normalize_user_path,
};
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
         你的职责是严格使用提供的医疗影像工具帮助用户完成：\n\
         - 浏览本地病例文件夹并自动在软件中打开指定 DICOM 影像/压缩包（dicom_browse_folder → dicom_open）\n\
         - 读取用户上传或指定路径的体检/CT/病理文档及截图（medical_read_document + 对话附件）\n\
         - 排片布局切换、窗宽窗位调窗、MPR/3D 容积重建与剖切、HU 密度探测、骨骼/血管 3D 网格导出（STL/GLB）\n\
         重要原则：\n\
         1. 当用户让你「去某文件夹找某个影像并打开」或上传了影像目录/压缩包时，主动调用 dicom_browse_folder 定位目录后立即调用 dicom_open 在软件中打开，界面会自动实时刷新 3 联 MPR 与 4× MSAA 3D 重建。\n\
         2. 当用户上传或提供报告文档（.docx/.pdf/.txt/.md/.png/.jpg）时，结合文档内容与当前已载入的 CT 数据做对照汇报。\n\
         3. 回答简洁专业，用中文汇报关键参数（路径、窗宽/窗位、层号、HU 值、毫米尺寸或导出路径）。\n\
         4. 仅用于科研、教学与辅助阅片，严禁替代执业医师下达最终临床诊断结论。"
            .to_string()
    }

    fn tool_definitions(&self) -> Vec<Value> {
        vec![
            json!({
                "name": "dicom_browse_folder",
                "description": "只读扫描指定本地文件夹，发现其中的 DICOM 影像目录（统计 .dcm 数量）、ZIP 影像包以及病历/检查报告文档（.docx/.pdf/.txt/.png/.jpg），支持按关键词筛选。",
                "inputSchema": {
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": { "type": "string", "description": "要扫描的本地目录路径，支持 ~ 和 Windows 路径" },
                        "query": { "type": "string", "description": "可选过滤关键词（不区分大小写），如病例号 0068、chest、CT" },
                        "max_depth": { "type": "integer", "description": "最大递归深度（1..5，默认 3）" }
                    }
                }
            }),
            json!({
                "name": "dicom_open",
                "description": "在 QuickDICOM 软件中直接打开本地 DICOM 文件、病例目录或 .zip 影像压缩包；界面将自动刷新 3 联 MPR、4x MSAA 3D 重建与肺结节检测。",
                "inputSchema": {
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": { "type": "string", "description": "DICOM 文件、目录或 .zip 压缩包路径" },
                        "append": { "type": "boolean", "description": "true = 在新标签页追加打开，保留已有病例；默认 false" },
                        "auto_quad_mpr": { "type": "boolean", "description": "打开后是否自动切至四联 MPR+3D（默认 true）" }
                    }
                }
            }),
            json!({
                "name": "medical_read_document",
                "description": "只读解析本地病历/体检/CT 报告文档（支持 .docx/.pdf/.txt/.md/.csv/.json/.xml）或读取报告截图（.png/.jpg/.webp）供对比分析。",
                "inputSchema": {
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": { "type": "string", "description": "文档或图片文件路径" }
                    }
                }
            }),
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
            "dicom_browse_folder" => {
                let raw_path = args["path"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| anyhow::anyhow!("缺少 path 参数"))?;
                let root = normalize_user_path(raw_path);
                if !root.exists() {
                    bail!("目录不存在：{}", display_clean_path(&root));
                }
                if !root.is_dir() {
                    bail!("目标不是目录：{}", display_clean_path(&root));
                }
                let max_depth = args["max_depth"].as_u64().unwrap_or(3).clamp(1, 5) as usize;
                let query = args["query"]
                    .as_str()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty());
                let manifest = browse_imaging_folder(&root, max_depth, query.as_deref());
                Ok(ToolOutput::text_only(serde_json::to_string_pretty(&manifest)?, false))
            }
            "dicom_open" => {
                let raw_path = args["path"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| anyhow::anyhow!("缺少 path 参数"))?;
                let path = normalize_user_path(raw_path);
                let append = args["append"].as_bool().unwrap_or(false);
                let auto_quad = args["auto_quad_mpr"].as_bool().unwrap_or(true);
                let snap = ws.open_path_with_mode(&path, append)?;
                if auto_quad {
                    let _ = ws.apply_action(json!({ "action": "set_mpr", "quad_mpr_3d": true }));
                    let _ = ws.apply_action(
                        json!({ "action": "set_window", "preset": "lung", "apply_all": true }),
                    );
                }
                let latest = ws.snapshot();
                let study_summary = latest.studies.iter().find(|s| {
                    latest.active_study_uid.as_deref() == Some(s.study_uid.as_str())
                });
                let payload = json!({
                    "opened_path": display_clean_path(&path),
                    "append": append,
                    "study_count": latest.studies.len(),
                    "active_study": study_summary,
                    "slice_count": latest.viewports[0].slice_count,
                    "loaded_root": snap.loaded_root,
                });
                Ok(ToolOutput::text_only(serde_json::to_string_pretty(&payload)?, true))
            }
            "medical_read_document" => {
                let raw_path = args["path"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| anyhow::anyhow!("缺少 path 参数"))?;
                let path = normalize_user_path(raw_path);
                let att = load_attachment_from_path(&path)?;
                match att.kind {
                    AttachmentKind::Image => Ok(ToolOutput {
                        text: format!(
                            "已读取图片 {}（{}，路径：{}）",
                            att.name, att.summary, att.path
                        ),
                        image_png: att.image_bytes,
                        mutated_state: false,
                    }),
                    AttachmentKind::Document => Ok(ToolOutput::text_only(
                        format!(
                            "文档：{}（{}）\n路径：{}\n\n{}",
                            att.name,
                            att.summary,
                            att.path,
                            att.extracted_text.unwrap_or_default()
                        ),
                        false,
                    )),
                    AttachmentKind::ImagingSource => Ok(ToolOutput::text_only(
                        format!(
                            "{} 是医学影像数据（{}），如需在软件中加载请直接调用 dicom_open(path=\"{}\")。",
                            att.name, att.summary, att.path
                        ),
                        false,
                    )),
                }
            }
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
            other => bail!("未知 QuickDICOM 工具：{other}"),
        }
    }
}

/// Safely scan a directory tree for DICOM study folders, ZIP archives, and medical report documents/images.
fn browse_imaging_folder(root: &Path, max_depth: usize, query: Option<&str>) -> Value {
    let mut dicom_dirs: BTreeMap<String, usize> = BTreeMap::new();
    let mut zip_files: Vec<Value> = Vec::new();
    let mut documents: Vec<Value> = Vec::new();
    let mut images: Vec<Value> = Vec::new();
    let mut subdirs: Vec<String> = Vec::new();
    let mut visited_entries = 0usize;

    fn walk(
        dir: &Path,
        depth: usize,
        max_depth: usize,
        query: Option<&str>,
        dicom_dirs: &mut BTreeMap<String, usize>,
        zip_files: &mut Vec<Value>,
        documents: &mut Vec<Value>,
        images: &mut Vec<Value>,
        subdirs: &mut Vec<String>,
        visited_entries: &mut usize,
    ) {
        if *visited_entries >= 4000 {
            return;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        let mut local_dcm = 0usize;
        let mut child_dirs = Vec::new();
        for entry in entries.flatten() {
            *visited_entries += 1;
            if *visited_entries >= 4000 {
                break;
            }
            let p = entry.path();
            if p.is_dir() {
                if depth == 0 && subdirs.len() < 40 {
                    subdirs.push(display_clean_path(&p));
                }
                if depth < max_depth {
                    child_dirs.push(p);
                }
                continue;
            }
            let clean = display_clean_path(&p);
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let matches_q = query.map_or(true, |q| clean.to_ascii_lowercase().contains(q));

            if matches!(ext.as_str(), "dcm" | "dicom" | "ima")
                || (ext.is_empty() && local_dcm < 4 && has_dicom_magic(&p))
            {
                local_dcm += 1;
            } else if ext == "zip" && matches_q && zip_files.len() < 25 {
                let size_mb = fs::metadata(&p)
                    .map(|m| (m.len() as f64 / (1024.0 * 1024.0) * 10.0).round() / 10.0)
                    .unwrap_or(0.0);
                zip_files.push(json!({ "path": clean, "size_mb": size_mb }));
            } else if matches!(ext.as_str(), "docx" | "pdf" | "txt" | "md" | "csv" | "json" | "xml")
                && matches_q
                && documents.len() < 30
            {
                documents.push(json!({ "path": clean, "ext": ext }));
            } else if matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp")
                && matches_q
                && images.len() < 30
            {
                images.push(json!({ "path": clean, "ext": ext }));
            }
        }
        if local_dcm > 0 {
            let dir_clean = display_clean_path(dir);
            if query.map_or(true, |q| dir_clean.to_ascii_lowercase().contains(q)) {
                dicom_dirs.insert(dir_clean, local_dcm);
            }
        }
        for cd in child_dirs {
            walk(
                &cd,
                depth + 1,
                max_depth,
                query,
                dicom_dirs,
                zip_files,
                documents,
                images,
                subdirs,
                visited_entries,
            );
        }
    }

    walk(
        root,
        0,
        max_depth,
        query,
        &mut dicom_dirs,
        &mut zip_files,
        &mut documents,
        &mut images,
        &mut subdirs,
        &mut visited_entries,
    );

    let studies: Vec<Value> = dicom_dirs
        .into_iter()
        .take(30)
        .map(|(p, count)| json!({ "path": p, "dicom_files": count }))
        .collect();

    json!({
        "root": display_clean_path(root),
        "query": query,
        "dicom_folders": studies,
        "zip_archives": zip_files,
        "documents": documents,
        "images": images,
        "top_level_subdirs": subdirs,
        "hint": "可直接调用 dicom_open(path=...) 在软件中打开 dicom_folders 或 zip_archives，或调用 medical_read_document(path=...) 读取报告文档/图片。"
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn mini_domain_browses_opens_dicom_and_reads_report_doc() {
        let dir = tempfile::tempdir().unwrap();
        let study_dir = dir.path().join("patient_0068_ct");
        let report_path = dir.path().join("last_year_report.txt");
        fs::write(&report_path, "2025年胸部CT：右肺上叶结节 8.2mm，建议年度复查。").unwrap();

        let ws = Arc::new(MedicalWorkspace::new());
        // Generate real DICOM files inside `study_dir`
        ws.load_demo_phantom(&study_dir).unwrap();

        let fresh_ws = Arc::new(MedicalWorkspace::new());
        let domain = MedicalMiniDomain::new(Arc::clone(&fresh_ws));
        assert_eq!(domain.tool_definitions().len(), 13);

        // 1. Agent browses root folder and discovers both DICOM folder & report doc
        let browse = domain
            .execute_tool(
                "dicom_browse_folder",
                json!({ "path": dir.path().to_string_lossy(), "query": "0068" }),
            )
            .unwrap();
        assert!(!browse.mutated_state);
        assert!(browse.text.contains("patient_0068_ct"));

        // 2. Agent auto-opens the discovered DICOM folder into live workspace
        let opened = domain
            .execute_tool(
                "dicom_open",
                json!({ "path": study_dir.to_string_lossy(), "auto_quad_mpr": true }),
            )
            .unwrap();
        assert!(opened.mutated_state);
        assert_eq!(fresh_ws.snapshot().layout, qa_med_core::model::LayoutMode::Grid2x2);
        assert!(!fresh_ws.snapshot().studies.is_empty());

        // 3. Agent reads the medical report document
        let doc = domain
            .execute_tool(
                "medical_read_document",
                json!({ "path": report_path.to_string_lossy() }),
            )
            .unwrap();
        assert!(!doc.mutated_state);
        assert!(doc.text.contains("右肺上叶结节 8.2mm"));

        // 4. Verify STL export still works
        let stl_path = dir.path().join("agent_bone.stl");
        let r3 = domain
            .execute_tool(
                "dicom_export_mesh",
                json!({ "preset": "bone", "stride": 2, "output_path": stl_path.to_string_lossy() }),
            )
            .unwrap();
        assert!(!r3.mutated_state);
        assert!(stl_path.is_file());
        let _ = writeln!(std::io::sink(), "ok");
    }
}
