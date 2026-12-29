//! Standalone native Iced + WGPU 3D Thoracic DICOM Workbench (`quickdicom viewer`):
//! - Flagship 3-column layout: Left (Nodule Findings + 6 Anatomical Layers), Center (WGPU 3D Stage:
//!   Fresnel X-Ray / Realistic / Nebula + Exploded View + 3D Nodule Callouts + A/P/L/R/S/I Cube),
//!   Right (1-Large-2-Small MPR + Nodule Closeup Card) + Collapsible Mini QuickAgent + Model Settings.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, anyhow};
use iced::mouse;
use iced::widget::canvas::{self, Action as CanvasAction, Canvas, Event as CanvasEvent, Frame, Geometry};
use iced::widget::{button, column, container, image, row, slider, space, stack, text};
use iced::{Alignment, Background, Border, Color, Element, Length, Point, Rectangle, Renderer, Task, Theme};
use qa_3d_core::StandardView;
use qa_med_core::anatomy::{
    DetectedNodule, analyze_thorax_anatomy, render_nodule_zoom_rgba,
};
use qa_med_core::anatomy_mesh::{AnatomyMeshSet, extract_anatomy_meshes};
use qa_med_core::isosurface::{IsosurfaceOptions, IsosurfacePreset, export_volume_mesh};
use qa_med_core::model::{LayoutMode, ViewMode, Volume3dPreset, WorkspaceSnapshot};
use qa_med_core::volume3d::Volume3d;
use qa_med_core::workspace::MedicalWorkspace;
use qa_med_iced::{VolumeViewportEvent, VolumeViewportWidget, volume_3d_view};
use qa_med_renderer::{VolumeRenderParams, VolumeVisualMode};
use qa_mini_agent::{
    AgentTurnOutcome, ChatMessage, ChatRole, MiniModelConfig, ModelPresetKind,
    import_deepseek_from_quickagent, load_model_config, run_agent_turn, save_model_config,
    test_model_connection,
};
use serde_json::json;

use crate::domain_agent::MedicalMiniDomain;
use crate::gui_ai::{MiniAiUiState, icon_pill_btn, view_ai_sidebar, view_model_settings_modal};
use crate::gui_panels::{view_left_anatomy_panel, view_nodule_closeup_card};

const APP_ID: &str = "quickdicom";

#[derive(Debug, Clone)]
pub enum Msg {
    // Workspace / Study
    LoadDemo,
    PickFolder(bool),
    FolderPicked { path: Option<PathBuf>, append: bool },
    SwitchStudy(String),
    CloseStudy(String),
    SetThreeColumnMode(bool),
    SetWindowPreset(&'static str),
    ResetActiveViewport,
    Undo,
    // Anatomy Layers & Nodules
    SelectNodule(usize),
    SetLayerOpacity(usize, f32),
    ToggleLayerVisible(usize),
    ShowAllLayers,
    SetVisualMode(VolumeVisualMode),
    SetExplodeFactor(f32),
    ToggleSlicePlanes,
    ToggleCallouts,
    GenerateAiReport,
    // 2D / MPR interactive viewport
    StepSlice { viewport: usize, delta: i32 },
    DragCrosshair { viewport: usize, norm_x: f64, norm_y: f64 },
    DragWindow { viewport: usize, delta_w: f64, delta_c: f64, record_undo: bool },
    DragPan { viewport: usize, dx: f64, dy: f64 },
    SelectViewport(usize),
    // WGPU 3D viewport
    Viewport3d(VolumeViewportEvent),
    Set3dPreset(Volume3dPreset),
    Set3dClip(f32),
    ToggleOrtho,
    Reset3dView,
    ExportStl,
    // Embedded Mini QuickAgent
    ToggleAiSidebar,
    AiInputChanged(String),
    AiSendInput,
    AiSendPrompt(String),
    AiStop,
    AiClearChat,
    AiTurnFinished(Result<AgentTurnOutcome, String>),
    // Model Settings Modal
    ToggleModelSettings,
    ModelSelectPreset(ModelPresetKind),
    ModelImportQuickAgent,
    ModelBaseUrlChanged(String),
    ModelApiKeyChanged(String),
    ModelNameChanged(String),
    ModelToggleVision(bool),
    ModelToggleRevealKey,
    ModelTestConnection,
    ModelTestFinished(Result<String, String>),
    ModelSaveConfig,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Drag2d {
    Crosshair,
    Window,
    Pan,
}

#[derive(Default)]
struct Pointer2dState {
    drag: Option<Drag2d>,
    last: Option<Point>,
    window_undo_sent: bool,
}

struct Slice2dInteraction {
    viewport: usize,
    show_crosshair: bool,
    zoom: f64,
}

impl Slice2dInteraction {
    fn norm(bounds: Rectangle, p: Point) -> (f64, f64) {
        let side = bounds.width.min(bounds.height).max(1.0);
        let ox = (bounds.width - side) * 0.5;
        let oy = (bounds.height - side) * 0.5;
        (
            ((p.x - ox) / side).clamp(0.0, 1.0) as f64,
            ((p.y - oy) / side).clamp(0.0, 1.0) as f64,
        )
    }
}

impl canvas::Program<Msg> for Slice2dInteraction {
    type State = Pointer2dState;

    fn update(
        &self,
        state: &mut Self::State,
        event: &CanvasEvent,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Option<CanvasAction<Msg>> {
        match event {
            CanvasEvent::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) => {
                let pos = cursor.position_in(bounds)?;
                state.last = Some(pos);
                state.window_undo_sent = false;
                if self.show_crosshair {
                    state.drag = Some(Drag2d::Crosshair);
                    let (nx, ny) = Self::norm(bounds, pos);
                    return Some(
                        CanvasAction::publish(Msg::DragCrosshair {
                            viewport: self.viewport,
                            norm_x: nx,
                            norm_y: ny,
                        })
                        .and_capture(),
                    );
                }
                state.drag = Some(Drag2d::Window);
                Some(CanvasAction::publish(Msg::SelectViewport(self.viewport)).and_capture())
            }
            CanvasEvent::Mouse(mouse::Event::ButtonPressed(mouse::Button::Right)) => {
                let pos = cursor.position_in(bounds)?;
                state.drag = Some(Drag2d::Window);
                state.last = Some(pos);
                state.window_undo_sent = false;
                Some(CanvasAction::capture())
            }
            CanvasEvent::Mouse(mouse::Event::ButtonPressed(mouse::Button::Middle)) => {
                let pos = cursor.position_in(bounds)?;
                state.drag = Some(Drag2d::Pan);
                state.last = Some(pos);
                Some(CanvasAction::capture())
            }
            CanvasEvent::Mouse(mouse::Event::CursorMoved { .. }) => {
                let kind = state.drag?;
                let pos = cursor.position_in(bounds)?;
                let prev = state.last.replace(pos)?;
                let dx = (pos.x - prev.x) as f64;
                let dy = (pos.y - prev.y) as f64;
                if dx.hypot(dy) < 1.0 || dx.hypot(dy) > 160.0 {
                    return None;
                }
                match kind {
                    Drag2d::Crosshair => {
                        let (nx, ny) = Self::norm(bounds, pos);
                        Some(
                            CanvasAction::publish(Msg::DragCrosshair {
                                viewport: self.viewport,
                                norm_x: nx,
                                norm_y: ny,
                            })
                            .and_capture(),
                        )
                    }
                    Drag2d::Window => {
                        let record_undo = !state.window_undo_sent;
                        state.window_undo_sent = true;
                        Some(
                            CanvasAction::publish(Msg::DragWindow {
                                viewport: self.viewport,
                                delta_w: dx * 3.0,
                                delta_c: dy * 2.0,
                                record_undo,
                            })
                            .and_capture(),
                        )
                    }
                    Drag2d::Pan => {
                        let side = bounds.width.min(bounds.height).max(1.0) as f64;
                        let z = self.zoom.max(0.25);
                        Some(
                            CanvasAction::publish(Msg::DragPan {
                                viewport: self.viewport,
                                dx: dx / (side * z),
                                dy: dy / (side * z),
                            })
                            .and_capture(),
                        )
                    }
                }
            }
            CanvasEvent::Mouse(mouse::Event::ButtonReleased(_)) => {
                if state.drag.take().is_some() {
                    state.last = None;
                    state.window_undo_sent = false;
                    return Some(CanvasAction::capture());
                }
                None
            }
            CanvasEvent::Mouse(mouse::Event::WheelScrolled { delta }) => {
                let _ = cursor.position_in(bounds)?;
                let step = match delta {
                    mouse::ScrollDelta::Lines { y, .. } if *y > 0.0 => -1,
                    mouse::ScrollDelta::Lines { y, .. } if *y < 0.0 => 1,
                    mouse::ScrollDelta::Pixels { y, .. } if *y > 4.0 => -1,
                    mouse::ScrollDelta::Pixels { y, .. } if *y < -4.0 => 1,
                    _ => 0,
                };
                if step != 0 {
                    Some(
                        CanvasAction::publish(Msg::StepSlice {
                            viewport: self.viewport,
                            delta: step,
                        })
                        .and_capture(),
                    )
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn draw(
        &self,
        _state: &Self::State,
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let frame = Frame::new(renderer, bounds.size());
        vec![frame.into_geometry()]
    }
}

struct ViewerApp {
    workspace: Arc<MedicalWorkspace>,
    snapshot: WorkspaceSnapshot,
    slice_handles: [Option<image::Handle>; 4],
    volume: Option<(u64, Arc<Volume3d>)>,
    analyzed_vol_key: u64,
    anatomy_meshes: Option<Arc<AnatomyMeshSet>>,
    nodules: Arc<Vec<DetectedNodule>>,
    selected_nodule: Option<usize>,
    nodule_zoom_handle: Option<image::Handle>,
    show_callouts: bool,
    three_column_mode: bool,
    params_3d: VolumeRenderParams,
    revision_3d: u64,
    status: String,
    // Embedded Mini QuickAgent
    show_ai_sidebar: bool,
    ai_config: MiniModelConfig,
    draft_config: MiniModelConfig,
    show_model_settings: bool,
    reveal_key: bool,
    testing_conn: bool,
    conn_status: Option<(bool, String)>,
    ai_messages: Vec<ChatMessage>,
    ai_input: String,
    ai_running: bool,
    ai_cancel: Option<Arc<AtomicBool>>,
}

impl ViewerApp {
    fn boot(input: Option<&str>) -> Result<Self> {
        let workspace = Arc::new(MedicalWorkspace::new());
        let label = if let Some(path) = input {
            workspace.open_path(Path::new(path))?;
            let _ = workspace.apply_action(json!({ "action": "set_mpr", "quad_mpr_3d": true }));
            format!("已载入病例：{path}")
        } else {
            let dir = std::env::temp_dir().join("quickdicom_hd_thorax_viewer");
            workspace.load_hd_thorax_phantom(&dir)?;
            let _ = workspace.apply_action(json!({ "action": "set_mpr", "quad_mpr_3d": true }));
            "96 层高精胸部 CT 演示体模（透视分层 + 肺血管树 + 5 个结节）".to_string()
        };
        let ai_config = load_model_config(APP_ID);
        let mut app = Self {
            snapshot: workspace.snapshot(),
            slice_handles: [None, None, None, None],
            volume: None,
            analyzed_vol_key: 0,
            anatomy_meshes: None,
            nodules: Arc::new(Vec::new()),
            selected_nodule: None,
            nodule_zoom_handle: None,
            show_callouts: true,
            three_column_mode: true,
            params_3d: VolumeRenderParams::default(),
            revision_3d: 1,
            status: label,
            workspace,
            show_ai_sidebar: false,
            draft_config: ai_config.clone(),
            ai_config,
            show_model_settings: false,
            reveal_key: false,
            testing_conn: false,
            conn_status: None,
            ai_messages: Vec::new(),
            ai_input: String::new(),
            ai_running: false,
            ai_cancel: None,
        };
        app.sync_from_workspace();
        if !app.nodules.is_empty() {
            app.focus_nodule(0);
        }
        Ok(app)
    }

    fn refresh_anatomy_if_needed(&mut self) {
        let Some((key, ref vol)) = self.volume else {
            self.anatomy_meshes = None;
            self.nodules = Arc::new(Vec::new());
            self.selected_nodule = None;
            self.nodule_zoom_handle = None;
            return;
        };
        if self.analyzed_vol_key == key && self.anatomy_meshes.is_some() {
            return;
        }
        let analysis = analyze_thorax_anatomy(vol);
        let meshes = extract_anatomy_meshes(vol, &analysis);
        self.analyzed_vol_key = key;
        self.anatomy_meshes = Some(Arc::new(meshes));
        self.nodules = Arc::new(analysis.nodules);
        if !self.nodules.is_empty() {
            self.selected_nodule = Some(0);
            self.refresh_nodule_zoom();
        } else {
            self.selected_nodule = None;
            self.nodule_zoom_handle = None;
        }
    }

    fn refresh_nodule_zoom(&mut self) {
        if let (Some((_, vol)), Some(idx)) = (&self.volume, self.selected_nodule)
            && let Some(n) = self.nodules.get(idx)
        {
            let img = render_nodule_zoom_rgba(vol, n, 112);
            let (w, h) = img.dimensions();
            self.nodule_zoom_handle = Some(image::Handle::from_rgba(w, h, img.into_raw()));
            self.params_3d.focus_world = Some(n.world_pos);
        } else {
            self.nodule_zoom_handle = None;
            self.params_3d.focus_world = None;
        }
    }

    fn focus_nodule(&mut self, idx: usize) {
        let Some(n) = self.nodules.get(idx).cloned() else {
            return;
        };
        self.selected_nodule = Some(idx);
        let _ = self.workspace.apply_action(json!({
            "action": "set_mpr",
            "crosshair_norm": [n.center_norm[0], n.center_norm[1], n.center_norm[2]],
        }));
        self.params_3d.slice_norm = n.center_norm;
        self.params_3d.focus_world = Some(n.world_pos);
        self.status = format!(
            "已定位 {} · {}（等效直径 {:.1} mm · 体积 {:.1} mm³ · 平均 {:.0} HU）",
            n.id, n.lobe, n.diameter_mm, n.volume_mm3, n.mean_hu
        );
        self.refresh_nodule_zoom();
        self.sync_from_workspace();
    }

    fn sync_from_workspace(&mut self) {
        self.snapshot = self.workspace.snapshot();
        self.volume = self.workspace.volume_for_series(None);
        self.refresh_anatomy_if_needed();
        self.params_3d.slice_norm = [
            self.snapshot.crosshair_norm[0] as f32,
            self.snapshot.crosshair_norm[1] as f32,
            self.snapshot.crosshair_norm[2] as f32,
        ];
        let visible = self.snapshot.layout.viewport_count();
        for i in 0..4 {
            if i >= visible {
                self.slice_handles[i] = None;
                continue;
            }
            let vp = &self.snapshot.viewports[i];
            if vp.series_id.is_none() {
                self.slice_handles[i] = None;
            } else if vp.view_mode == ViewMode::Volume3d {
                self.params_3d.preset = vp.vr_preset;
                self.params_3d.clip_depth = vp.vr_clip as f32;
                self.slice_handles[i] = None;
            } else if let Ok((w, h, _rev, rgba)) =
                self.workspace.render_viewport_rgba(i, 448, 448, false, false)
            {
                self.slice_handles[i] = Some(image::Handle::from_rgba(w, h, rgba));
            }
        }
        self.revision_3d = self.revision_3d.wrapping_add(1);
    }

    fn update(&mut self, msg: Msg) -> Task<Msg> {
        match msg {
            Msg::LoadDemo => {
                let dir = std::env::temp_dir().join("quickdicom_hd_thorax_viewer");
                match self.workspace.load_hd_thorax_phantom(&dir) {
                    Ok(_) => {
                        let _ = self
                            .workspace
                            .apply_action(json!({ "action": "set_mpr", "quad_mpr_3d": true }));
                        self.analyzed_vol_key = 0;
                        self.sync_from_workspace();
                        if !self.nodules.is_empty() {
                            self.focus_nodule(0);
                        }
                    }
                    Err(e) => self.status = format!("载入演示失败：{e}"),
                }
            }
            Msg::PickFolder(append) => {
                let title = if append {
                    "追加打开 DICOM 病例目录（新建标签页）"
                } else {
                    "选择 DICOM 病例目录"
                };
                return Task::perform(
                    async move {
                        rfd::AsyncFileDialog::new()
                            .set_title(title)
                            .pick_folder()
                            .await
                            .map(|h| h.path().to_path_buf())
                    },
                    move |path| Msg::FolderPicked { path, append },
                );
            }
            Msg::FolderPicked { path: Some(p), append } => {
                match self.workspace.open_path_with_mode(&p, append) {
                    Ok(_) => {
                        let _ = self
                            .workspace
                            .apply_action(json!({ "action": "set_mpr", "quad_mpr_3d": true }));
                        self.analyzed_vol_key = 0;
                        self.status = format!("已载入病例：{}", p.display());
                        self.sync_from_workspace();
                    }
                    Err(e) => self.status = format!("打开病例失败：{e}"),
                }
            }
            Msg::FolderPicked { path: None, .. } => {}
            Msg::SwitchStudy(uid) => {
                if let Err(e) = self.workspace.switch_study(&uid) {
                    self.status = format!("切换病例失败：{e}");
                } else {
                    self.analyzed_vol_key = 0;
                    self.sync_from_workspace();
                }
            }
            Msg::CloseStudy(uid) => {
                if let Err(e) = self.workspace.close_study(&uid) {
                    self.status = format!("关闭病例失败：{e}");
                } else {
                    self.analyzed_vol_key = 0;
                    self.sync_from_workspace();
                }
            }
            Msg::SetThreeColumnMode(flag) => {
                self.three_column_mode = flag;
                if self.snapshot.layout != LayoutMode::Grid2x2 {
                    let _ = self
                        .workspace
                        .apply_action(json!({ "action": "set_mpr", "quad_mpr_3d": true }));
                    self.sync_from_workspace();
                }
            }
            Msg::SetWindowPreset(preset) => {
                if let Ok(_) = self.workspace.apply_action(json!({
                    "action": "set_window",
                    "preset": preset,
                    "apply_all": true
                })) {
                    self.sync_from_workspace();
                }
            }
            Msg::ResetActiveViewport => {
                if let Ok(_) = self
                    .workspace
                    .apply_action(json!({ "action": "set_transform", "reset": true }))
                {
                    self.params_3d = VolumeRenderParams::default();
                    self.status = "已重置当前视图与默认灰度".into();
                    self.sync_from_workspace();
                }
            }
            Msg::Undo => {
                if let Ok(_) = self.workspace.apply_action(json!({ "action": "undo" })) {
                    self.sync_from_workspace();
                }
            }
            // ── Anatomy Layers & Nodules ───────────────────────────────────
            Msg::SelectNodule(idx) => {
                self.focus_nodule(idx);
            }
            Msg::SetLayerOpacity(idx, val) => {
                if idx < 6 {
                    self.params_3d.layers.opacity[idx] = val;
                    if val > 0.01 {
                        self.params_3d.layers.visible[idx] = true;
                    }
                    self.revision_3d = self.revision_3d.wrapping_add(1);
                }
            }
            Msg::ToggleLayerVisible(idx) => {
                if idx < 6 {
                    self.params_3d.layers.visible[idx] = !self.params_3d.layers.visible[idx];
                    self.revision_3d = self.revision_3d.wrapping_add(1);
                }
            }
            Msg::ShowAllLayers => {
                self.params_3d.layers.show_all();
                self.params_3d.explode_factor = 0.0;
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::SetVisualMode(mode) => {
                self.params_3d.visual_mode = mode;
                self.status = format!("3D 视觉模式已切换为「{}」", mode.label_cn());
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::SetExplodeFactor(v) => {
                self.params_3d.explode_factor = v;
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::ToggleSlicePlanes => {
                self.params_3d.show_slice_planes = !self.params_3d.show_slice_planes;
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::ToggleCallouts => {
                self.show_callouts = !self.show_callouts;
            }
            Msg::GenerateAiReport => {
                if self.ai_running {
                    return Task::none();
                }
                self.show_ai_sidebar = true;
                let mut summary = String::from(
                    "请基于当前胸部 CT 检出结果生成一份简洁、规范的中文《胸部 CT 辅助阅片所见记录》（仅作辅助参考，不替代医生临床诊断）：\n",
                );
                if self.nodules.is_empty() {
                    summary.push_str("当前未检出明显孤立肺结节，请先调用 dicom_state 查看序列信息并总结。");
                } else {
                    for n in self.nodules.iter() {
                        summary.push_str(&format!(
                            "- {} ({}): 等效直径 {:.1} mm，体积 {:.1} mm³，平均 HU {:.0}，峰值 HU {:.0}\n",
                            n.id, n.lobe, n.diameter_mm, n.volume_mm3, n.mean_hu, n.max_hu
                        ));
                    }
                    summary.push_str("请按结节大小排序列出影像所见、密度特征（实性/钙化倾向）与常规随访建议。");
                }
                return self.launch_ai_turn(summary);
            }
            // ── 2D / MPR Interaction ───────────────────────────────────────
            Msg::StepSlice { viewport, delta } => {
                let _ = self.workspace.apply_action(json!({
                    "action": "goto_slice",
                    "viewport": viewport,
                    "delta": delta
                }));
                self.sync_from_workspace();
            }
            Msg::DragCrosshair {
                viewport,
                norm_x,
                norm_y,
            } => {
                let _ = self.workspace.apply_action(json!({
                    "action": "set_mpr",
                    "viewport": viewport,
                    "click_norm_x": norm_x,
                    "click_norm_y": norm_y
                }));
                self.sync_from_workspace();
            }
            Msg::DragWindow {
                viewport,
                delta_w,
                delta_c,
                record_undo,
            } => {
                let _ = self.workspace.apply_action(json!({
                    "action": "set_window",
                    "viewport": viewport,
                    "delta_width": delta_w,
                    "delta_center": delta_c,
                    "record_undo": record_undo
                }));
                self.sync_from_workspace();
            }
            Msg::DragPan { viewport, dx, dy } => {
                let _ = self.workspace.apply_action(json!({
                    "action": "set_transform",
                    "viewport": viewport,
                    "delta_pan_x": dx,
                    "delta_pan_y": dy
                }));
                self.sync_from_workspace();
            }
            Msg::SelectViewport(vp) => {
                let _ = self
                    .workspace
                    .apply_action(json!({ "action": "select_viewport", "viewport": vp }));
                self.snapshot = self.workspace.snapshot();
            }
            // ── WGPU 3D Viewport ───────────────────────────────────────────
            Msg::Viewport3d(ev) => {
                match ev {
                    VolumeViewportEvent::Orbit { dx, dy } => self.params_3d.camera.orbit(dx, dy),
                    VolumeViewportEvent::Pan { dx, dy } => self.params_3d.camera.pan(dx, dy),
                    VolumeViewportEvent::Zoom { delta } => self.params_3d.camera.zoom(delta),
                    VolumeViewportEvent::SnapAnatomicalView(view) => {
                        self.params_3d.camera.set_standard_view(view, Some(true));
                        self.status = format!("已吸附标准解剖视角：{view:?}");
                    }
                    VolumeViewportEvent::SelectNodule(idx) => {
                        self.focus_nodule(idx);
                        return Task::none();
                    }
                }
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::Set3dPreset(p) => {
                self.params_3d.preset = p;
                self.params_3d.visual_mode = VolumeVisualMode::Realistic;
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::Set3dClip(c) => {
                self.params_3d.clip_depth = c;
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::ToggleOrtho => {
                self.params_3d.camera.orthographic = !self.params_3d.camera.orthographic;
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::Reset3dView => {
                self.params_3d = VolumeRenderParams {
                    visual_mode: self.params_3d.visual_mode,
                    preset: self.params_3d.preset,
                    layers: self.params_3d.layers,
                    ..VolumeRenderParams::default()
                };
                self.params_3d
                    .camera
                    .set_standard_view(StandardView::Iso, Some(false));
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::ExportStl => {
                if let Some((_, ref vol)) = self.volume {
                    let out = PathBuf::from("quickdicom_bone.stl");
                    match export_volume_mesh(
                        vol,
                        IsosurfacePreset::BONE,
                        IsosurfaceOptions {
                            stride: 2,
                            smooth_iterations: 5,
                            ..IsosurfaceOptions::default()
                        },
                        &out,
                    ) {
                        Ok(stats) => {
                            self.status = format!(
                                "已导出 {}（{} 三角形 · {:.0} mm²）",
                                out.display(),
                                stats.triangle_count,
                                stats.surface_area_mm2
                            );
                        }
                        Err(e) => self.status = format!("导出 STL 失败：{e}"),
                    }
                }
            }
            // ── Embedded Mini QuickAgent ───────────────────────────────────
            Msg::ToggleAiSidebar => self.show_ai_sidebar = !self.show_ai_sidebar,
            Msg::AiInputChanged(s) => self.ai_input = s,
            Msg::AiSendInput => {
                let prompt = self.ai_input.trim().to_string();
                if prompt.is_empty() || self.ai_running {
                    return Task::none();
                }
                self.ai_input.clear();
                return self.launch_ai_turn(prompt);
            }
            Msg::AiSendPrompt(prompt) => {
                if self.ai_running {
                    return Task::none();
                }
                self.show_ai_sidebar = true;
                return self.launch_ai_turn(prompt);
            }
            Msg::AiStop => {
                if let Some(ref flag) = self.ai_cancel {
                    flag.store(true, Ordering::Release);
                }
            }
            Msg::AiClearChat => {
                if !self.ai_running {
                    self.ai_messages.clear();
                }
            }
            Msg::AiTurnFinished(res) => {
                self.ai_running = false;
                self.ai_cancel = None;
                match res {
                    Ok(outcome) => {
                        self.ai_messages.push(outcome.assistant_message);
                        if outcome.mutated_state {
                            self.sync_from_workspace();
                        }
                        self.status = format!("Mini QuickAgent 完成（{} ms）", outcome.elapsed_ms);
                    }
                    Err(err) => {
                        self.ai_messages.push(ChatMessage {
                            role: ChatRole::Assistant,
                            content: err,
                            reasoning: None,
                            tools: Vec::new(),
                        });
                    }
                }
            }
            // ── Model Settings Modal ───────────────────────────────────────
            Msg::ToggleModelSettings => {
                self.show_model_settings = !self.show_model_settings;
                if self.show_model_settings {
                    self.draft_config = self.ai_config.clone();
                    self.conn_status = None;
                }
            }
            Msg::ModelSelectPreset(preset) => {
                self.draft_config = MiniModelConfig::for_preset(preset);
                self.conn_status = None;
            }
            Msg::ModelImportQuickAgent => {
                if let Some(imported) = import_deepseek_from_quickagent() {
                    self.draft_config = imported;
                    self.conn_status =
                        Some((true, "已从本机 QuickAgent providers.yml 导入 DeepSeek 配置".into()));
                } else {
                    self.conn_status = Some((
                        false,
                        "未在本机 QuickAgent 配置目录找到 DeepSeek 条目，请手动填写 Base URL 与模型名"
                            .into(),
                    ));
                }
            }
            Msg::ModelBaseUrlChanged(v) => {
                self.draft_config.base_url = v;
                self.draft_config.intranet_only =
                    qa_mini_agent::config::is_private_or_intranet_url(&self.draft_config.base_url);
            }
            Msg::ModelApiKeyChanged(v) => self.draft_config.api_key = v,
            Msg::ModelNameChanged(v) => self.draft_config.model = v,
            Msg::ModelToggleVision(v) => self.draft_config.enable_vision = v,
            Msg::ModelToggleRevealKey => self.reveal_key = !self.reveal_key,
            Msg::ModelTestConnection => {
                if self.testing_conn {
                    return Task::none();
                }
                self.testing_conn = true;
                self.conn_status = None;
                let cfg = self.draft_config.clone();
                return Task::perform(
                    async move {
                        tokio::task::spawn_blocking(move || {
                            test_model_connection(&cfg).map_err(|e| e.to_string())
                        })
                        .await
                        .unwrap_or_else(|e| Err(e.to_string()))
                    },
                    Msg::ModelTestFinished,
                );
            }
            Msg::ModelTestFinished(res) => {
                self.testing_conn = false;
                self.conn_status = Some(match res {
                    Ok(ok) => (true, ok),
                    Err(e) => (false, e),
                });
            }
            Msg::ModelSaveConfig => {
                self.ai_config = self.draft_config.clone();
                match save_model_config(APP_ID, &self.ai_config) {
                    Ok(path) => {
                        self.status = format!("模型配置已保存：{}", path.display());
                        self.show_model_settings = false;
                    }
                    Err(e) => {
                        self.conn_status = Some((false, format!("保存失败：{e}")));
                    }
                }
            }
        }
        Task::none()
    }

    fn launch_ai_turn(&mut self, prompt: String) -> Task<Msg> {
        let history = self.ai_messages.clone();
        self.ai_messages.push(ChatMessage {
            role: ChatRole::User,
            content: prompt.clone(),
            reasoning: None,
            tools: Vec::new(),
        });
        let cancel = Arc::new(AtomicBool::new(false));
        self.ai_cancel = Some(Arc::clone(&cancel));
        self.ai_running = true;

        let cfg = self.ai_config.clone();
        let ws = Arc::clone(&self.workspace);
        Task::perform(
            async move {
                tokio::task::spawn_blocking(move || {
                    let domain = MedicalMiniDomain::new(ws);
                    run_agent_turn(&cfg, &domain, &history, &prompt, cancel)
                        .map_err(|e| e.to_string())
                })
                .await
                .unwrap_or_else(|e| Err(e.to_string()))
            },
            Msg::AiTurnFinished,
        )
    }

    fn view_2d_cell(&self, idx: usize, title: &'static str) -> Element<'_, Msg> {
        let vp = &self.snapshot.viewports[idx];
        let is_active = self.snapshot.active_viewport == idx;
        let img_layer: Element<'_, Msg> = if let Some(ref handle) = self.slice_handles[idx] {
            image(handle.clone())
                .width(Length::Fill)
                .height(Length::Fill)
                .content_fit(iced::ContentFit::Contain)
                .filter_method(image::FilterMethod::Linear)
                .into()
        } else {
            container(text("空视口").size(11).color(Color::from_rgb8(100, 116, 139)))
                .width(Length::Fill)
                .height(Length::Fill)
                .align_x(Alignment::Center)
                .align_y(Alignment::Center)
                .into()
        };

        let pointer = Canvas::new(Slice2dInteraction {
            viewport: idx,
            show_crosshair: vp.show_crosshair,
            zoom: vp.zoom,
        })
        .width(Length::Fill)
        .height(Length::Fill);

        let hud = container(
            row![
                container(
                    text(title)
                        .size(10)
                        .color(Color::from_rgb8(203, 213, 225)),
                )
                .padding([2, 6])
                .style(|_| container::Style {
                    background: Some(Background::Color(Color::from_rgba8(15, 23, 42, 0.78))),
                    border: Border {
                        radius: 4.0.into(),
                        ..Default::default()
                    },
                    ..Default::default()
                }),
                space::horizontal(),
                text(format!("{}/{}", vp.slice_index + 1, vp.slice_count.max(1)))
                    .size(10)
                    .color(Color::from_rgb8(167, 243, 208)),
            ]
            .width(Length::Fill),
        )
        .padding([4, 6]);

        container(
            stack![img_layer, hud, pointer]
                .width(Length::Fill)
                .height(Length::Fill),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .style(move |_| container::Style {
            background: Some(Background::Color(Color::from_rgb8(5, 8, 13))),
            border: Border {
                color: if is_active {
                    Color::from_rgb8(29, 158, 117)
                } else {
                    Color::from_rgba(1.0, 1.0, 1.0, 0.10)
                },
                width: 1.0,
                radius: 7.0.into(),
            },
            ..Default::default()
        })
        .into()
    }

    fn view_3d_stage(&self) -> Element<'_, Msg> {
        let mode = self.params_3d.visual_mode;
        let viewport_el: Element<'_, Msg> = if let Some((vol_key, ref vol)) = self.volume {
            volume_3d_view(
                VolumeViewportWidget {
                    volume: Arc::clone(vol),
                    meshes: self.anatomy_meshes.as_ref().map(Arc::clone),
                    nodules: Arc::clone(&self.nodules),
                    selected_nodule: self.selected_nodule,
                    show_callouts: self.show_callouts,
                    volume_key: vol_key,
                    params: self.params_3d,
                    signature: self.revision_3d,
                },
                Msg::Viewport3d,
            )
        } else {
            container(text("等待 3D CT 体数据…").size(12).color(Color::from_rgb8(148, 163, 184)))
                .width(Length::Fill)
                .height(Length::Fill)
                .align_x(Alignment::Center)
                .align_y(Alignment::Center)
                .into()
        };

        // Top-left floating mode capsule: 透视 / 写实 / 星云
        let mut mode_bar = row![
            icon_pill_btn("透视", Msg::SetVisualMode(VolumeVisualMode::XRay), mode == VolumeVisualMode::XRay),
            icon_pill_btn("写实", Msg::SetVisualMode(VolumeVisualMode::Realistic), mode == VolumeVisualMode::Realistic),
            icon_pill_btn("星云", Msg::SetVisualMode(VolumeVisualMode::Nebula), mode == VolumeVisualMode::Nebula),
        ]
        .spacing(4)
        .align_y(Alignment::Center);

        if mode == VolumeVisualMode::Realistic {
            mode_bar = mode_bar
                .push(text("|").size(11).color(Color::from_rgb8(71, 85, 105)))
                .push(icon_pill_btn("骨骼", Msg::Set3dPreset(Volume3dPreset::Bone), self.params_3d.preset == Volume3dPreset::Bone))
                .push(icon_pill_btn("胸廓", Msg::Set3dPreset(Volume3dPreset::Thorax), self.params_3d.preset == Volume3dPreset::Thorax))
                .push(icon_pill_btn("血管", Msg::Set3dPreset(Volume3dPreset::Vessels), self.params_3d.preset == Volume3dPreset::Vessels));
        }

        let top_overlay = container(
            row![
                container(mode_bar)
                    .padding(4)
                    .style(|_| container::Style {
                        background: Some(Background::Color(Color::from_rgba8(13, 20, 32, 0.82))),
                        border: Border {
                            radius: 9.0.into(),
                            width: 1.0,
                            color: Color::from_rgba(1.0, 1.0, 1.0, 0.12),
                        },
                        ..Default::default()
                    }),
                space::horizontal(),
                icon_pill_btn(
                    if self.params_3d.camera.orthographic { "正交" } else { "透视投影" },
                    Msg::ToggleOrtho,
                    false,
                ),
                icon_pill_btn("重置视角", Msg::Reset3dView, false),
            ]
            .spacing(6)
            .align_y(Alignment::Center)
            .width(Length::Fill),
        )
        .padding([10, 12]);

        // Bottom control dock: 结构拆解滑条 + 切面联动 + 标注 + 裁剪 + 导出 STL
        let bottom_bar = container(
            row![
                text("结构拆解")
                    .size(11.2)
                    .color(Color::from_rgb8(203, 213, 225)),
                slider(0.0_f32..=1.0_f32, self.params_3d.explode_factor, Msg::SetExplodeFactor)
                    .step(0.02_f32)
                    .width(105),
                text(format!("裁剪 {:.0}%", self.params_3d.clip_depth * 100.0))
                    .size(11)
                    .color(Color::from_rgb8(148, 163, 184)),
                slider(0.0_f32..=0.80_f32, self.params_3d.clip_depth, Msg::Set3dClip)
                    .step(0.02_f32)
                    .width(80),
                icon_pill_btn("切面联动", Msg::ToggleSlicePlanes, self.params_3d.show_slice_planes),
                icon_pill_btn("标注", Msg::ToggleCallouts, self.show_callouts),
                icon_pill_btn("导出 STL", Msg::ExportStl, false),
            ]
            .spacing(7)
            .align_y(Alignment::Center),
        )
        .padding([7, 12])
        .width(Length::Fill)
        .style(|_| container::Style {
            background: Some(Background::Color(Color::from_rgb8(12, 19, 31))),
            border: Border {
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
                width: 1.0,
                radius: 0.0.into(),
            },
            ..Default::default()
        });

        let canvas_box = container(
            stack![viewport_el, top_overlay]
                .width(Length::Fill)
                .height(Length::Fill),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .style(|_| container::Style {
            background: Some(Background::Color(Color::from_rgb8(6, 10, 17))),
            ..Default::default()
        });

        column![canvas_box, bottom_bar]
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    fn view_right_mpr_column(&self) -> Element<'_, Msg> {
        let vp0 = &self.snapshot.viewports[0];
        let header = row![
            text("CT 切片").size(12.5).color(Color::from_rgb8(236, 242, 248)),
            space::horizontal(),
            icon_pill_btn("肺窗", Msg::SetWindowPreset("lung"), vp0.window_preset == "lung"),
            icon_pill_btn("纵隔", Msg::SetWindowPreset("mediastinum"), vp0.window_preset == "mediastinum"),
            icon_pill_btn("骨窗", Msg::SetWindowPreset("bone"), vp0.window_preset == "bone"),
        ]
        .spacing(4)
        .align_y(Alignment::Center);

        let axial = container(self.view_2d_cell(0, "横断面"))
            .width(Length::Fill)
            .height(Length::FillPortion(5));

        let cor_sag = row![
            self.view_2d_cell(1, "冠状面"),
            self.view_2d_cell(2, "矢状面"),
        ]
        .spacing(6)
        .width(Length::Fill)
        .height(Length::FillPortion(3));

        let selected = self.selected_nodule.and_then(|i| self.nodules.get(i));
        let closeup = view_nodule_closeup_card(selected, self.nodule_zoom_handle.as_ref());

        let wl_row = row![
            text(format!("W {:.0} / L {:.0}", vp0.window_width, vp0.window_center))
                .size(10.5)
                .color(Color::from_rgb8(148, 163, 184)),
            space::horizontal(),
            icon_pill_btn("重置灰度", Msg::ResetActiveViewport, false),
            icon_pill_btn("撤销", Msg::Undo, false),
        ]
        .spacing(5)
        .align_y(Alignment::Center);

        container(
            column![header, axial, cor_sag, wl_row, closeup]
                .spacing(7)
                .padding(8)
                .width(Length::Fill)
                .height(Length::Fill),
        )
        .width(Length::Fixed(332.0))
        .height(Length::Fill)
        .style(|_| container::Style {
            background: Some(Background::Color(Color::from_rgb8(13, 20, 32))),
            border: Border {
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
                width: 1.0,
                radius: 0.0.into(),
            },
            ..Default::default()
        })
        .into()
    }

    fn view(&self) -> Element<'_, Msg> {
        let report_btn = button(text("影像报告").size(11.8).color(Color::from_rgb8(6, 20, 18)))
            .padding([5, 12])
            .style(|_, _| button::Style {
                background: Some(Background::Color(Color::from_rgb8(45, 212, 191))),
                text_color: Color::from_rgb8(6, 20, 18),
                border: Border {
                    radius: 7.0.into(),
                    ..Default::default()
                },
                ..Default::default()
            })
            .on_press(Msg::GenerateAiReport);

        let top_bar = container(
            row![
                text("QuickDICOM").size(14.5).color(Color::from_rgb8(45, 212, 191)),
                text("胸部 CT 三维重建").size(12).color(Color::from_rgb8(148, 163, 184)),
                icon_pill_btn("高精演示 CT", Msg::LoadDemo, false),
                icon_pill_btn("打开目录", Msg::PickFolder(false), false),
                icon_pill_btn("+ 追加病例", Msg::PickFolder(true), false),
                text("|").size(12).color(Color::from_rgb8(71, 85, 105)),
                icon_pill_btn("三栏 3D", Msg::SetThreeColumnMode(true), self.three_column_mode),
                icon_pill_btn("2×2 四联", Msg::SetThreeColumnMode(false), !self.three_column_mode),
                space::horizontal(),
                icon_pill_btn("⚙ 模型设置", Msg::ToggleModelSettings, self.show_model_settings),
                icon_pill_btn(
                    if self.show_ai_sidebar { "隐藏 AI 助手" } else { "Mini QuickAgent" },
                    Msg::ToggleAiSidebar,
                    self.show_ai_sidebar,
                ),
                report_btn,
            ]
            .spacing(6)
            .align_y(Alignment::Center),
        )
        .width(Length::Fill)
        .padding([7, 12])
        .style(|_| container::Style {
            background: Some(Background::Color(Color::from_rgb8(12, 19, 31))),
            ..Default::default()
        });

        // Study Tabs bar
        let mut tabs = row![].spacing(6).align_y(Alignment::Center);
        let active_uid = self.snapshot.active_study_uid.as_deref();
        for (i, study) in self.snapshot.studies.iter().enumerate() {
            let is_active =
                active_uid == Some(study.study_uid.as_str()) || (active_uid.is_none() && i == 0);
            let title = if !study.study_description.trim().is_empty() {
                study.study_description.clone()
            } else {
                format!("病例 {}", i + 1)
            };
            let uid_s = study.study_uid.clone();
            let uid_c = study.study_uid.clone();
            tabs = tabs.push(
                container(
                    row![
                        button(text(format!("{title} ({}序列)", study.series.len())).size(10.8).color(Color::WHITE))
                            .padding([2, 7])
                            .style(|_, _| button::Style {
                                background: None,
                                text_color: Color::WHITE,
                                ..Default::default()
                            })
                            .on_press(Msg::SwitchStudy(uid_s)),
                        button(text("×").size(11).color(Color::from_rgb8(203, 213, 225)))
                            .padding([1, 5])
                            .style(|_, _| button::Style {
                                background: None,
                                text_color: Color::from_rgb8(203, 213, 225),
                                ..Default::default()
                            })
                            .on_press(Msg::CloseStudy(uid_c)),
                    ]
                    .spacing(2)
                    .align_y(Alignment::Center),
                )
                .padding([2, 4])
                .style(move |_| container::Style {
                    background: Some(Background::Color(if is_active {
                        Color::from_rgb8(20, 118, 88)
                    } else {
                        Color::from_rgb8(30, 41, 59)
                    })),
                    border: Border {
                        radius: 6.0.into(),
                        ..Default::default()
                    },
                    ..Default::default()
                }),
            );
        }
        tabs = tabs.push(space::horizontal()).push(
            text(&self.status)
                .size(10.8)
                .color(Color::from_rgb8(148, 163, 184)),
        );
        let tab_strip = container(tabs)
            .width(Length::Fill)
            .padding([4, 12])
            .style(|_| container::Style {
                background: Some(Background::Color(Color::from_rgb8(9, 15, 25))),
                ..Default::default()
            });

        let center_body: Element<'_, Msg> = if self.three_column_mode {
            row![
                view_left_anatomy_panel(&self.nodules, self.selected_nodule, self.params_3d.layers),
                self.view_3d_stage(),
                self.view_right_mpr_column(),
            ]
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
        } else {
            column![
                row![self.view_2d_cell(0, "横断面"), self.view_2d_cell(1, "冠状面")]
                    .spacing(6)
                    .height(Length::Fill),
                row![self.view_2d_cell(2, "矢状面"), self.view_3d_stage()]
                    .spacing(6)
                    .height(Length::Fill),
            ]
            .spacing(6)
            .padding(6)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
        };

        let mut workspace_row = row![center_body].width(Length::Fill).height(Length::Fill);
        if self.show_ai_sidebar {
            let ai_ui = MiniAiUiState {
                config: &self.ai_config,
                draft_config: &self.draft_config,
                messages: &self.ai_messages,
                input: &self.ai_input,
                running: self.ai_running,
                reveal_key: self.reveal_key,
                testing_conn: self.testing_conn,
                conn_status: self.conn_status.as_ref(),
            };
            workspace_row = workspace_row.push(view_ai_sidebar(ai_ui));
        }

        let main_layout = column![top_bar, tab_strip, workspace_row]
            .width(Length::Fill)
            .height(Length::Fill);

        if self.show_model_settings {
            let modal_state = MiniAiUiState {
                config: &self.ai_config,
                draft_config: &self.draft_config,
                messages: &self.ai_messages,
                input: &self.ai_input,
                running: self.ai_running,
                reveal_key: self.reveal_key,
                testing_conn: self.testing_conn,
                conn_status: self.conn_status.as_ref(),
            };
            stack![main_layout, view_model_settings_modal(modal_state)]
                .width(Length::Fill)
                .height(Length::Fill)
                .into()
        } else {
            main_layout.into()
        }
    }
}

pub fn run_viewer(input: Option<&str>) -> Result<()> {
    let input_owned = input.map(str::to_owned);
    iced::application(
        move || {
            let app = ViewerApp::boot(input_owned.as_deref())
                .expect("failed to initialize QuickDICOM viewer");
            (app, Task::none())
        },
        ViewerApp::update,
        ViewerApp::view,
    )
    .title("QuickDICOM — Pure-Rust WGPU 3D Thoracic Workbench + Mini QuickAgent")
    .theme(Theme::Dark)
    .run()
    .map_err(|e| anyhow!("iced viewer failed: {e}"))
}
