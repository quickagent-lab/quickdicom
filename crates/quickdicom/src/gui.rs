//! Standalone native Iced + WGPU 3D DICOM Workbench GUI (`quickdicom viewer`)
//! with embedded Mini QuickAgent sidebar & Model Settings modal (built-in company DeepSeek preset).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, anyhow};
use iced::mouse;
use iced::widget::canvas::{self, Action as CanvasAction, Canvas, Event as CanvasEvent, Frame, Geometry};
use iced::widget::{button, column, container, image, row, slider, space, stack, text};
use iced::{Alignment, Background, Border, Color, Element, Length, Point, Rectangle, Renderer, Task, Theme};
use qa_3d_core::StandardView;
use qa_med_core::isosurface::{IsosurfaceOptions, IsosurfacePreset, export_volume_mesh};
use qa_med_core::model::{LayoutMode, ViewMode, Volume3dPreset, WorkspaceSnapshot};
use qa_med_core::volume3d::Volume3d;
use qa_med_core::workspace::MedicalWorkspace;
use qa_med_iced::{VolumeViewportEvent, VolumeViewportWidget, volume_3d_view};
use qa_med_renderer::VolumeRenderParams;
use qa_mini_agent::{
    AgentTurnOutcome, ChatMessage, ChatRole, MiniModelConfig, ModelPresetKind,
    import_deepseek_from_quickagent, load_model_config, run_agent_turn, save_model_config,
    test_model_connection,
};
use serde_json::json;

use crate::domain_agent::MedicalMiniDomain;
use crate::gui_ai::{MiniAiUiState, icon_pill_btn, view_ai_sidebar, view_model_settings_modal};

const APP_ID: &str = "quickdicom";

#[derive(Debug, Clone)]
pub enum Msg {
    // Workspace / Study
    LoadDemo,
    PickFolder(bool),
    FolderPicked { path: Option<PathBuf>, append: bool },
    SwitchStudy(String),
    CloseStudy(String),
    SetLayout(&'static str),
    QuadMpr3d,
    SetWindowPreset(&'static str),
    ResetActiveViewport,
    Undo,
    // 2D / MPR interactive viewport
    StepSlice { viewport: usize, delta: i32 },
    DragCrosshair { viewport: usize, norm_x: f64, norm_y: f64 },
    DragWindow { viewport: usize, delta_w: f64, delta_c: f64, record_undo: bool },
    DragPan { viewport: usize, dx: f64, dy: f64 },
    SelectViewport(usize),
    // WGPU 3D viewport (shared qa-3d-core Camera3D + qa-3d-iced A/P/L/R/S/I OrientationCube)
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
            format!("已载入病例：{path}")
        } else {
            let dir = std::env::temp_dir().join("quickdicom_viewer_demo");
            workspace.load_demo_phantom(&dir)?;
            let _ = workspace.apply_action(json!({ "action": "set_mpr", "quad_mpr_3d": true }));
            "内置双期胸部 CT 演示体模（2×2 四联 MPR + WGPU 实时 3D）".to_string()
        };
        let ai_config = load_model_config(APP_ID);
        let mut app = Self {
            snapshot: workspace.snapshot(),
            slice_handles: [None, None, None, None],
            volume: None,
            params_3d: VolumeRenderParams::default(),
            revision_3d: 1,
            status: label,
            workspace,
            show_ai_sidebar: true,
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
        Ok(app)
    }

    fn sync_from_workspace(&mut self) {
        self.snapshot = self.workspace.snapshot();
        self.volume = self.workspace.volume_for_series(None);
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
                // Keep WGPU 3D preset & clip synchronized with any AI tool change
                self.params_3d.preset = vp.vr_preset;
                self.params_3d.clip_depth = vp.vr_clip as f32;
                self.slice_handles[i] = None;
            } else if let Ok((w, h, _rev, rgba)) =
                self.workspace.render_viewport_rgba(i, 512, 512, false, false)
            {
                self.slice_handles[i] = Some(image::Handle::from_rgba(w, h, rgba));
            }
        }
        self.revision_3d = self.revision_3d.wrapping_add(1);
    }

    fn update(&mut self, msg: Msg) -> Task<Msg> {
        match msg {
            Msg::LoadDemo => {
                let dir = std::env::temp_dir().join("quickdicom_viewer_demo");
                match self.workspace.load_demo_phantom(&dir) {
                    Ok(_) => {
                        let _ = self
                            .workspace
                            .apply_action(json!({ "action": "set_mpr", "quad_mpr_3d": true }));
                        self.status = "已载入演示胸部 CT（四联 MPR + WGPU 3D）".into();
                        self.sync_from_workspace();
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
                    self.sync_from_workspace();
                }
            }
            Msg::CloseStudy(uid) => {
                if let Err(e) = self.workspace.close_study(&uid) {
                    self.status = format!("关闭病例失败：{e}");
                } else {
                    self.sync_from_workspace();
                }
            }
            Msg::SetLayout(layout) => {
                if let Ok(_) = self
                    .workspace
                    .apply_action(json!({ "action": "set_layout", "layout": layout }))
                {
                    self.sync_from_workspace();
                }
            }
            Msg::QuadMpr3d => {
                if let Ok(_) = self
                    .workspace
                    .apply_action(json!({ "action": "set_mpr", "quad_mpr_3d": true }))
                {
                    self.status = "已切换 2×2 四联 MPR + WGPU 实时 3D".into();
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
            Msg::Viewport3d(ev) => {
                match ev {
                    VolumeViewportEvent::Orbit { dx, dy } => self.params_3d.camera.orbit(dx, dy),
                    VolumeViewportEvent::Pan { dx, dy } => self.params_3d.camera.pan(dx, dy),
                    VolumeViewportEvent::Zoom { delta } => self.params_3d.camera.zoom(delta),
                    VolumeViewportEvent::SnapAnatomicalView(view) => {
                        self.params_3d.camera.set_standard_view(view, Some(true));
                        self.status = format!("已吸附标准解剖视角：{view:?}");
                    }
                }
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::Set3dPreset(p) => {
                self.params_3d.preset = p;
                let preset_name = match p {
                    Volume3dPreset::Bone => "bone",
                    Volume3dPreset::Thorax => "thorax",
                    Volume3dPreset::Vessels => "vessels",
                    Volume3dPreset::Airways => "airways",
                    Volume3dPreset::SoftTissue => "soft_tissue",
                    Volume3dPreset::Skin => "skin",
                };
                let _ = self.workspace.apply_action(json!({
                    "action": "set_3d",
                    "viewport": 3,
                    "preset": preset_name
                }));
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
                    preset: self.params_3d.preset,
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
                        IsosurfaceOptions::default(),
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
            Msg::ToggleAiSidebar => {
                self.show_ai_sidebar = !self.show_ai_sidebar;
            }
            Msg::AiInputChanged(s) => {
                self.ai_input = s;
            }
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

    fn view_viewport_cell(&self, idx: usize) -> Element<'_, Msg> {
        let vp = &self.snapshot.viewports[idx];
        let is_active = self.snapshot.active_viewport == idx;
        let is_3d = vp.view_mode == ViewMode::Volume3d;
        let border_col = if is_active {
            if is_3d {
                Color::from_rgb8(56, 189, 248)
            } else {
                Color::from_rgb8(29, 158, 117)
            }
        } else {
            Color::from_rgba(1.0, 1.0, 1.0, 0.12)
        };

        let content: Element<'_, Msg> = if is_3d {
            if let Some((vol_key, ref vol)) = self.volume {
                volume_3d_view(
                    VolumeViewportWidget {
                        volume: Arc::clone(vol),
                        volume_key: vol_key,
                        params: self.params_3d,
                        signature: self.revision_3d,
                    },
                    Msg::Viewport3d,
                )
            } else {
                container(text("等待 3D 体数据…").size(12).color(Color::from_rgb8(148, 163, 184)))
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .align_x(Alignment::Center)
                    .align_y(Alignment::Center)
                    .into()
            }
        } else {
            let img_layer: Element<'_, Msg> = if let Some(ref handle) = self.slice_handles[idx] {
                image(handle.clone())
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .content_fit(iced::ContentFit::Contain)
                    .filter_method(image::FilterMethod::Linear)
                    .into()
            } else {
                container(text("空视口").size(12).color(Color::from_rgb8(100, 116, 139)))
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
                    text(format!("VP{} · {:?}  S {}/{}", idx + 1, vp.view_mode, vp.slice_index + 1, vp.slice_count.max(1)))
                        .size(10.5)
                        .color(Color::from_rgb8(167, 243, 208)),
                    space::horizontal(),
                    text(format!("W:{:.0} L:{:.0}", vp.window_width, vp.window_center))
                        .size(10.5)
                        .color(Color::from_rgb8(253, 224, 71)),
                ]
                .width(Length::Fill),
            )
            .padding([5, 8]);

            stack![img_layer, hud, pointer]
                .width(Length::Fill)
                .height(Length::Fill)
                .into()
        };

        container(content)
            .width(Length::Fill)
            .height(Length::Fill)
            .style(move |_| container::Style {
                background: Some(Background::Color(Color::from_rgb8(6, 9, 14))),
                border: Border {
                    color: border_col,
                    width: if is_active { 1.5 } else { 1.0 },
                    radius: 6.0.into(),
                },
                ..Default::default()
            })
            .into()
    }

    fn view(&self) -> Element<'_, Msg> {
        let top_bar = container(
            row![
                text("QuickDICOM").size(14).color(Color::from_rgb8(110, 231, 183)),
                icon_pill_btn("演示 CT", Msg::LoadDemo, false),
                icon_pill_btn("打开目录", Msg::PickFolder(false), false),
                icon_pill_btn("+ 追加病例", Msg::PickFolder(true), false),
                text("|").size(12).color(Color::from_rgb8(71, 85, 105)),
                icon_pill_btn("1×1", Msg::SetLayout("1x1"), self.snapshot.layout == LayoutMode::Single),
                icon_pill_btn("1×2", Msg::SetLayout("1x2"), self.snapshot.layout == LayoutMode::SideBySide),
                icon_pill_btn("四联 MPR+3D", Msg::QuadMpr3d, self.snapshot.layout == LayoutMode::Grid2x2),
                text("|").size(12).color(Color::from_rgb8(71, 85, 105)),
                icon_pill_btn("肺窗", Msg::SetWindowPreset("lung"), false),
                icon_pill_btn("纵隔", Msg::SetWindowPreset("mediastinum"), false),
                icon_pill_btn("骨窗", Msg::SetWindowPreset("bone"), false),
                icon_pill_btn("重置灰度", Msg::ResetActiveViewport, false),
                icon_pill_btn("撤销", Msg::Undo, false),
                space::horizontal(),
                icon_pill_btn("⚙ 模型设置", Msg::ToggleModelSettings, self.show_model_settings),
                icon_pill_btn(
                    if self.show_ai_sidebar { "隐藏 AI 助手" } else { "Mini QuickAgent" },
                    Msg::ToggleAiSidebar,
                    self.show_ai_sidebar,
                ),
            ]
            .spacing(6)
            .align_y(Alignment::Center),
        )
        .width(Length::Fill)
        .padding([7, 12])
        .style(|_| container::Style {
            background: Some(Background::Color(Color::from_rgb8(15, 23, 42))),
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
                        button(text(format!("{title} ({}序列)", study.series.len())).size(11).color(Color::WHITE))
                            .padding([3, 7])
                            .style(|_, _| button::Style {
                                background: None,
                                text_color: Color::WHITE,
                                ..Default::default()
                            })
                            .on_press(Msg::SwitchStudy(uid_s)),
                        button(text("×").size(11).color(Color::from_rgb8(203, 213, 225)))
                            .padding([2, 5])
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
        let tab_strip = container(tabs)
            .width(Length::Fill)
            .padding([4, 12])
            .style(|_| container::Style {
                background: Some(Background::Color(Color::from_rgb8(11, 17, 30))),
                ..Default::default()
            });

        // Viewport Grid
        let grid: Element<'_, Msg> = match self.snapshot.layout {
            LayoutMode::Single => self.view_viewport_cell(0),
            LayoutMode::SideBySide => row![self.view_viewport_cell(0), self.view_viewport_cell(1)]
                .spacing(6)
                .width(Length::Fill)
                .height(Length::Fill)
                .into(),
            LayoutMode::Stacked => column![self.view_viewport_cell(0), self.view_viewport_cell(1)]
                .spacing(6)
                .width(Length::Fill)
                .height(Length::Fill)
                .into(),
            LayoutMode::Grid2x2 => column![
                row![self.view_viewport_cell(0), self.view_viewport_cell(1)]
                    .spacing(6)
                    .height(Length::Fill),
                row![self.view_viewport_cell(2), self.view_viewport_cell(3)]
                    .spacing(6)
                    .height(Length::Fill),
            ]
            .spacing(6)
            .width(Length::Fill)
            .height(Length::Fill)
            .into(),
        };

        // 3D control bar
        let bar_3d = container(
            row![
                text("3D:").size(11.5).color(Color::from_rgb8(148, 163, 184)),
                icon_pill_btn("骨骼", Msg::Set3dPreset(Volume3dPreset::Bone), self.params_3d.preset == Volume3dPreset::Bone),
                icon_pill_btn("胸廓", Msg::Set3dPreset(Volume3dPreset::Thorax), self.params_3d.preset == Volume3dPreset::Thorax),
                icon_pill_btn("血管", Msg::Set3dPreset(Volume3dPreset::Vessels), self.params_3d.preset == Volume3dPreset::Vessels),
                icon_pill_btn("气道", Msg::Set3dPreset(Volume3dPreset::Airways), self.params_3d.preset == Volume3dPreset::Airways),
                text(format!("裁剪 {:.0}%", self.params_3d.clip_depth * 100.0))
                    .size(11.5)
                    .color(Color::from_rgb8(203, 213, 225)),
                slider(0.0_f32..=0.85_f32, self.params_3d.clip_depth, Msg::Set3dClip)
                    .step(0.01_f32)
                    .width(110),
                icon_pill_btn(
                    if self.params_3d.camera.orthographic { "正交" } else { "透视" },
                    Msg::ToggleOrtho,
                    false,
                ),
                icon_pill_btn("重置 3D", Msg::Reset3dView, false),
                icon_pill_btn("导出骨骼 STL", Msg::ExportStl, false),
                space::horizontal(),
                text(&self.status).size(11).color(Color::from_rgb8(148, 163, 184)),
            ]
            .spacing(7)
            .align_y(Alignment::Center),
        )
        .width(Length::Fill)
        .padding([6, 12])
        .style(|_| container::Style {
            background: Some(Background::Color(Color::from_rgb8(12, 18, 30))),
            ..Default::default()
        });

        let stage = column![
            container(grid).padding(6).width(Length::Fill).height(Length::Fill),
            bar_3d,
        ]
        .width(Length::Fill)
        .height(Length::Fill);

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

        let mut workspace_row = row![stage].width(Length::Fill).height(Length::Fill);
        if self.show_ai_sidebar {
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
    .title("QuickDICOM — Pure-Rust WGPU 3D Medical Workbench + Mini QuickAgent")
    .theme(Theme::Dark)
    .run()
    .map_err(|e| anyhow!("iced viewer failed: {e}"))
}
