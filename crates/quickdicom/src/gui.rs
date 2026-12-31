//! QuickDICOM Clinical Studio — Standalone Native Iced + WGPU 4x MSAA Thoracic Workbench.
//!
//! Original QuickAgent Lab design (Obsidian Graphite `#0B0D10` + Surgical Emerald `#10B981`):
//! - Left (`304px`): Vertical 3-slice Radiological MPR Film Strip (Axial / Coronal / Sagittal)
//! - Center (`Fill`): Expansive 4x MSAA 3D Stage with centered Mode + 3D Palette capsule
//!   (`临床珊瑚` / `翡翠显微` / `冰蓝经典`), bottom 6-layer interactive chips, Exploded View & Slice Plane
//! - Right (`328px`): Unified 3-Tab Smart Inspector Drawer (`病灶检出` | `解剖分层` | `AI 助手`)

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, anyhow};
use iced::widget::canvas::{self, Action as CanvasAction, Canvas, Event as CanvasEvent, Frame, Geometry};
use iced::widget::{button, column, container, image, row, slider, space, stack, text, text_editor};
use iced::{
    Alignment, Background, Border, Color, Element, Event, Length, Point, Rectangle, Renderer, Task,
    Theme, mouse, window,
};
use qa_3d_core::StandardView;
use qa_med_core::anatomy::{
    AnatomyAnalysis, AnatomyLayer, BodyRegion, DetectedNodule, analyze_thorax_anatomy,
    overlay_2d_slice_hud, pick_surface_ray, render_nodule_zoom_rgba,
};
use qa_med_core::anatomy_mesh::{AnatomyMeshSet, extract_anatomy_meshes};
use qa_med_core::isosurface::{IsosurfaceOptions, IsosurfacePreset, export_volume_mesh};
use qa_med_core::model::{LayoutMode, ViewMode, WorkspaceSnapshot};
use qa_med_core::nifti::{discover_sidecar_models, import_nifti_segmentation};
use qa_med_core::volume3d::Volume3d;
use qa_med_core::workspace::MedicalWorkspace;
use qa_med_iced::{VolumeViewportEvent, VolumeViewportWidget, volume_3d_view};
use qa_med_renderer::{AnatomyColorPalette, VolumeRenderParams, VolumeVisualMode};
use qa_mini_agent::{
    AgentTurnOutcome, AttachmentKind, ChatAttachment, ChatMessage, ChatRole, ChatSessionStore,
    MiniModelConfig, ModelPresetKind, fetch_available_models, import_deepseek_from_quickagent,
    load_attachment_from_path, load_chat_sessions, load_model_config,
    run_agent_turn_with_attachments, save_chat_sessions, save_model_config, test_model_connection,
};
use serde_json::json;

use crate::domain_agent::MedicalMiniDomain;
use crate::gui_ai::{AiSessionScope, MiniAiUiState, icon_pill_btn, view_model_settings_modal};
use crate::gui_panels::{
    BG_CANVAS, BG_CARD, BG_CONTROL, BG_RAIL, EMERALD, EMERALD_SOFT, FG_MUTED, FG_PRIMARY,
    view_right_drawer_resizer, view_right_inspector_drawer,
};
use crate::office_export::{
    export_clinical_docx_report, export_clinical_pptx_report, export_clinical_xlsx_report,
    open_with_system_app,
};
use crate::report_export::{export_clinical_html_report, open_in_default_browser};

const APP_ID: &str = "quickdicom";
const DEFAULT_RIGHT_DRAWER_WIDTH: f32 = 368.0;
const WIDE_RIGHT_DRAWER_WIDTH: f32 = 540.0;
const MIN_RIGHT_DRAWER_WIDTH: f32 = 300.0;
const MAX_RIGHT_DRAWER_WIDTH: f32 = 780.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorTab {
    Findings,
    Layers,
    Assistant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerQuickPreset {
    FullThorax,
    LungsAndAirways,
    VesselsAndNodules,
    AirwaysAndVessels,
    SkeletonOnly,
}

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
    // Right Unified Inspector Drawer & Resizable Splitter
    SelectInspectorTab(InspectorTab),
    ApplyLayerQuickPreset(LayerQuickPreset),
    WindowResized(f32),
    HoverRightResizer(bool),
    StartRightDrawerResize,
    RightDrawerDragMove(f32),
    EndRightDrawerResize,
    ResetRightDrawerWidth,
    ToggleRightDrawerWide,
    CopyText(String, String),
    // Anatomy Layers, Palettes & Nodules
    SelectNodule(usize),
    RefocusSelectedNodule,
    ExplainSelectedNodule,
    SetLayerOpacity(usize, f32),
    ToggleLayerVisible(usize),
    ToggleSoloLayer(usize),
    ToggleLayerGroupExpand(usize),
    ToggleAllLayerGroups,
    SetPartScale(u8, f32),
    TogglePartVisible(u8),
    ToggleSoloPart(u8, usize),
    ShowAllLayers,
    PickNiftiMask,
    NiftiMaskPicked(Option<PathBuf>),
    SetVisualMode(VolumeVisualMode),
    ToggleLightBackdrop,
    SetColorPalette(AnatomyColorPalette),
    SetExplodeFactor(f32),
    ToggleSlicePlanes,
    SetSliceAxis(u8),
    ToggleSliceClip,
    ToggleBreathAnim,
    ToggleAutoSpin,
    AnimTick,
    Toggle3dCrosshair,
    ToggleCallouts,
    Toggle2dZoom(usize),
    ExportDocxReport,
    ExportXlsxReport,
    ExportPptxReport,
    ExportHtmlReport,
    GenerateAiReport,
    // 2D / MPR interactive viewport
    StepSlice { viewport: usize, delta: i32 },
    DragCrosshair { viewport: usize, norm_x: f64, norm_y: f64 },
    DragWindow { viewport: usize, delta_w: f64, delta_c: f64, record_undo: bool },
    DragPan { viewport: usize, dx: f64, dy: f64 },
    SelectViewport(usize),
    // WGPU 3D viewport
    Viewport3d(VolumeViewportEvent),
    Set3dClip(f32),
    ToggleOrtho,
    Reset3dView,
    ExportStl,
    // Embedded Mini QuickAgent (Multi-session + Rich Markdown + Composer)
    AiEditorAction(text_editor::Action),
    AiSendInput,
    AiSendPrompt(String),
    AiPickFiles,
    AiPickFolder,
    AiFilesPicked(Vec<PathBuf>),
    AiRemoveAttachment(usize),
    AiStop,
    AiToggleSessions,
    AiSessionQueryChanged(String),
    AiSessionScopeChanged(AiSessionScope),
    AiNewSession,
    AiSelectSession(String),
    AiTogglePinSession(String),
    AiDeleteSession(String),
    AiToggleProcess(usize),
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
    ModelFetchList,
    ModelFetchFinished(Result<Vec<String>, String>),
    ModelPickFetched(String),
    ModelTestConnection,
    ModelTestFinished(Result<String, String>, Vec<String>),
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
    volume_dims_label: String,
    analyzed_vol_key: u64,
    last_analysis: Option<Arc<AnatomyAnalysis>>,
    anatomy_meshes: Option<Arc<AnatomyMeshSet>>,
    nodules: Arc<Vec<DetectedNodule>>,
    selected_nodule: Option<usize>,
    nodule_zoom_handle: Option<image::Handle>,
    show_callouts: bool,
    show_3d_crosshair: bool,
    breath_anim: bool,
    auto_spin: bool,
    sidecar_model_summary: String,
    crosshair_world: Option<[f32; 3]>,
    crosshair_hu: Option<f32>,
    three_column_mode: bool,
    inspector_tab: InspectorTab,
    expanded_layer_groups: HashSet<usize>,
    window_width: f32,
    right_drawer_width: f32,
    resizing_right_drawer: bool,
    hovered_right_resizer: bool,
    params_3d: VolumeRenderParams,
    revision_3d: u64,
    status: String,
    // Embedded Mini QuickAgent
    ai_config: MiniModelConfig,
    draft_config: MiniModelConfig,
    show_model_settings: bool,
    reveal_key: bool,
    testing_conn: bool,
    fetching_models: bool,
    fetched_models: Vec<String>,
    conn_status: Option<(bool, String)>,
    ai_sessions: ChatSessionStore,
    ai_sessions_open: bool,
    ai_session_query: String,
    ai_session_scope: AiSessionScope,
    ai_expanded_processes: HashSet<usize>,
    ai_attachments: Vec<ChatAttachment>,
    ai_editor: text_editor::Content,
    ai_input: String,
    ai_copy_toast: Option<String>,
    ai_running: bool,
    ai_cancel: Option<Arc<AtomicBool>>,
}

impl ViewerApp {
    fn boot(input: Option<&str>) -> Result<Self> {
        let workspace = Arc::new(MedicalWorkspace::new());
        let label = if let Some(path) = input {
            workspace.open_path(Path::new(path))?;
            let _ = workspace.apply_action(json!({ "action": "set_mpr", "quad_mpr_3d": true }));
            let _ = workspace
                .apply_action(json!({ "action": "set_window", "preset": "lung", "apply_all": true }));
            format!("已载入病例：{path}")
        } else {
            let dir = std::env::temp_dir().join("quickdicom_hd_thorax_viewer");
            workspace.load_hd_thorax_phantom(&dir)?;
            let _ = workspace.apply_action(json!({ "action": "set_mpr", "quad_mpr_3d": true }));
            let _ = workspace
                .apply_action(json!({ "action": "set_window", "preset": "lung", "apply_all": true }));
            "96 层高精胸部 CT 演示体模（4× MSAA 临床珊瑚色板）".to_string()
        };
        let ai_config = load_model_config(APP_ID);
        let ai_sessions = load_chat_sessions(APP_ID);
        let sidecar_model_summary = discover_sidecar_models().summary_cn();
        let mut app = Self {
            snapshot: workspace.snapshot(),
            slice_handles: [None, None, None, None],
            volume: None,
            volume_dims_label: String::new(),
            analyzed_vol_key: 0,
            last_analysis: None,
            anatomy_meshes: None,
            nodules: Arc::new(Vec::new()),
            selected_nodule: None,
            nodule_zoom_handle: None,
            show_callouts: true,
            show_3d_crosshair: true,
            breath_anim: false,
            auto_spin: false,
            sidecar_model_summary,
            crosshair_world: None,
            crosshair_hu: None,
            three_column_mode: true,
            inspector_tab: InspectorTab::Findings,
            expanded_layer_groups: [0usize, 4usize].into_iter().collect(),
            window_width: 1440.0,
            right_drawer_width: DEFAULT_RIGHT_DRAWER_WIDTH,
            resizing_right_drawer: false,
            hovered_right_resizer: false,
            params_3d: VolumeRenderParams::default(),
            revision_3d: 1,
            status: label,
            workspace,
            draft_config: ai_config.clone(),
            ai_config,
            show_model_settings: false,
            reveal_key: false,
            testing_conn: false,
            fetching_models: false,
            fetched_models: Vec::new(),
            conn_status: None,
            ai_sessions,
            ai_sessions_open: false,
            ai_session_query: String::new(),
            ai_session_scope: AiSessionScope::All,
            ai_expanded_processes: HashSet::new(),
            ai_attachments: Vec::new(),
            ai_editor: text_editor::Content::new(),
            ai_input: String::new(),
            ai_copy_toast: None,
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
            self.last_analysis = None;
            self.anatomy_meshes = None;
            self.volume_dims_label.clear();
            self.nodules = Arc::new(Vec::new());
            self.selected_nodule = None;
            self.nodule_zoom_handle = None;
            return;
        };
        if self.analyzed_vol_key == key && self.anatomy_meshes.is_some() {
            return;
        }
        self.volume_dims_label = format!(
            "{}×{}×{} · {:.2} mm 层厚",
            vol.nx, vol.ny, vol.nz, vol.spacing[2]
        );
        let analysis = analyze_thorax_anatomy(vol);
        let meshes = extract_anatomy_meshes(vol, &analysis);
        let mut scales = [1.0f32; 64];
        for p in &analysis.parts {
            if (p.part_id as usize) < 64 && p.default_opacity <= 0.01 {
                scales[p.part_id as usize] = 0.0;
            }
        }
        self.params_3d.part_scales = scales;
        self.params_3d.solo_layer = None;
        self.params_3d.solo_part = None;
        self.analyzed_vol_key = key;
        self.nodules = Arc::new(analysis.nodules.clone());
        self.last_analysis = Some(Arc::new(analysis));
        self.anatomy_meshes = Some(Arc::new(meshes));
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
            "已定位 {} · {}（等效直径 {:.1} mm · 体积 {:.1} mm³ · 均值 {:.0} HU）",
            n.id, n.lobe, n.diameter_mm, n.volume_mm3, n.mean_hu
        );
        self.refresh_nodule_zoom();
        self.sync_from_workspace();
    }

    fn refresh_crosshair_3d(&mut self) {
        let Some((_, ref vol)) = self.volume else {
            self.crosshair_world = None;
            self.crosshair_hu = None;
            return;
        };
        let nx = self.snapshot.crosshair_norm[0].clamp(0.0, 1.0) as f32;
        let ny = self.snapshot.crosshair_norm[1].clamp(0.0, 1.0) as f32;
        let nz = self.snapshot.crosshair_norm[2].clamp(0.0, 1.0) as f32;
        let ext = vol.extent_mm();
        let world_ext = [ext[0], ext[2], ext[1]];
        let max_dim = world_ext[0].max(world_ext[1]).max(world_ext[2]).max(1.0);
        let half_w = [
            0.5 * world_ext[0] / max_dim,
            0.5 * world_ext[1] / max_dim,
            0.5 * world_ext[2] / max_dim,
        ];
        self.crosshair_world = Some([
            (nx * 2.0 - 1.0) * half_w[0],
            (nz * 2.0 - 1.0) * half_w[1],
            (1.0 - ny * 2.0) * half_w[2],
        ]);
        let fx = nx * vol.nx.saturating_sub(1) as f32;
        let fy = ny * vol.ny.saturating_sub(1) as f32;
        let fz = nz * vol.nz.saturating_sub(1) as f32;
        self.crosshair_hu = Some(vol.sample_trilinear(fx, fy, fz));
    }

    fn sync_from_workspace(&mut self) {
        self.snapshot = self.workspace.snapshot();
        self.volume = self.workspace.volume_for_series(None);
        self.refresh_anatomy_if_needed();
        self.refresh_crosshair_3d();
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
            } else if let Ok((w, h, _rev, mut rgba)) =
                self.workspace.render_viewport_rgba(i, 448, 448, false, false)
            {
                if let Some((_, ref vol)) = self.volume
                    && i < 3
                {
                    let plane_kind = match vp.view_mode {
                        ViewMode::Axial => 0,
                        ViewMode::Coronal => 1,
                        ViewMode::Sagittal => 2,
                        ViewMode::Volume3d => 0,
                    };
                    overlay_2d_slice_hud(
                        &mut rgba,
                        w,
                        h,
                        plane_kind,
                        self.params_3d.slice_norm,
                        vol,
                        &self.nodules,
                        self.selected_nodule,
                        vp.zoom as f32,
                    );
                }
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
                        let _ = self.workspace.apply_action(
                            json!({ "action": "set_window", "preset": "lung", "apply_all": true }),
                        );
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
                        let _ = self.workspace.apply_action(
                            json!({ "action": "set_window", "preset": "lung", "apply_all": true }),
                        );
                        self.analyzed_vol_key = 0;
                        self.anatomy_meshes = None;
                        self.nodules = Arc::new(Vec::new());
                        self.selected_nodule = None;
                        self.nodule_zoom_handle = None;
                        self.params_3d.focus_world = None;
                        self.sync_from_workspace();
                        if !self.nodules.is_empty() {
                            self.focus_nodule(0);
                        } else {
                            self.status = format!(
                                "已载入病例：{}（{} · 未检出显著孤立结节）",
                                p.display(),
                                self.volume_dims_label
                            );
                        }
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
                    self.anatomy_meshes = None;
                    self.params_3d.focus_world = None;
                    self.sync_from_workspace();
                    if !self.nodules.is_empty() {
                        self.focus_nodule(0);
                    } else {
                        self.status = format!("已切换病例（{} · 未检出显著孤立结节）", self.volume_dims_label);
                    }
                }
            }
            Msg::CloseStudy(uid) => {
                if let Err(e) = self.workspace.close_study(&uid) {
                    self.status = format!("关闭病例失败：{e}");
                } else {
                    self.analyzed_vol_key = 0;
                    self.anatomy_meshes = None;
                    self.params_3d.focus_world = None;
                    self.sync_from_workspace();
                    if !self.nodules.is_empty() {
                        self.focus_nodule(0);
                    }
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
                    let pal = self.params_3d.palette;
                    self.params_3d = VolumeRenderParams {
                        palette: pal,
                        ..VolumeRenderParams::default()
                    };
                    self.status = "已重置当前视图与默认灰度".into();
                    self.sync_from_workspace();
                }
            }
            Msg::Undo => {
                if let Ok(_) = self.workspace.apply_action(json!({ "action": "undo" })) {
                    self.sync_from_workspace();
                }
            }
            // ── Right Drawer, Splitter & Layer Presets ─────────────────────
            Msg::SelectInspectorTab(tab) => {
                self.inspector_tab = tab;
            }
            Msg::WindowResized(w) => {
                if w > 320.0 {
                    self.window_width = w;
                    let max_w = (w * 0.62).clamp(420.0, MAX_RIGHT_DRAWER_WIDTH);
                    self.right_drawer_width = self
                        .right_drawer_width
                        .clamp(MIN_RIGHT_DRAWER_WIDTH, max_w);
                }
            }
            Msg::HoverRightResizer(hovered) => {
                self.hovered_right_resizer = hovered;
            }
            Msg::StartRightDrawerResize => {
                self.resizing_right_drawer = true;
            }
            Msg::RightDrawerDragMove(cursor_x) => {
                if self.resizing_right_drawer {
                    let max_w = (self.window_width * 0.62).clamp(420.0, MAX_RIGHT_DRAWER_WIDTH);
                    self.right_drawer_width =
                        (self.window_width - cursor_x).clamp(MIN_RIGHT_DRAWER_WIDTH, max_w);
                }
            }
            Msg::EndRightDrawerResize => {
                self.resizing_right_drawer = false;
            }
            Msg::ResetRightDrawerWidth => {
                self.right_drawer_width = DEFAULT_RIGHT_DRAWER_WIDTH;
                self.resizing_right_drawer = false;
            }
            Msg::ToggleRightDrawerWide => {
                let max_w = (self.window_width * 0.62).clamp(420.0, MAX_RIGHT_DRAWER_WIDTH);
                if self.right_drawer_width >= 480.0 {
                    self.right_drawer_width = DEFAULT_RIGHT_DRAWER_WIDTH;
                } else {
                    self.right_drawer_width = WIDE_RIGHT_DRAWER_WIDTH.min(max_w);
                }
            }
            Msg::CopyText(payload, toast) => {
                self.ai_copy_toast = Some(toast.clone());
                self.status = toast;
                return iced::clipboard::write(payload);
            }
            Msg::ApplyLayerQuickPreset(preset) => {
                self.params_3d.solo_layer = None;
                self.params_3d.solo_part = None;
                self.params_3d.part_scales = [1.0; 64];
                match preset {
                    LayerQuickPreset::FullThorax => {
                        self.params_3d.layers.show_all();
                        self.params_3d.explode_factor = 0.0;
                        self.params_3d.light_backdrop = false;
                        self.show_callouts = true;
                        self.show_3d_crosshair = true;
                    }
                    LayerQuickPreset::LungsAndAirways => {
                        self.params_3d.layers.visible = [true, false, true, false, false, false];
                        self.params_3d.layers.opacity = [1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
                        self.params_3d.visual_mode = VolumeVisualMode::Realistic;
                        self.params_3d.light_backdrop = true;
                        self.show_callouts = false;
                        self.show_3d_crosshair = false;
                        self.status = "已切换为「生物写实图谱：肺叶+气道」（可点底部 3D 准星/标注叠加结节）".into();
                    }
                    LayerQuickPreset::VesselsAndNodules => {
                        self.params_3d.layers.visible = [true, true, false, false, false, true];
                        self.params_3d.layers.opacity = [0.22, 0.96, 0.0, 0.0, 0.0, 1.0];
                    }
                    LayerQuickPreset::AirwaysAndVessels => {
                        self.params_3d.layers.visible = [false, true, true, false, false, true];
                        self.params_3d.layers.opacity = [0.0, 0.94, 0.96, 0.0, 0.0, 1.0];
                    }
                    LayerQuickPreset::SkeletonOnly => {
                        self.params_3d.layers.visible = [false, false, false, false, true, false];
                        self.params_3d.layers.opacity = [0.0, 0.0, 0.0, 0.0, 0.92, 0.0];
                    }
                }
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            // ── Anatomy Layers, Palettes & Nodules ─────────────────────────
            Msg::SelectNodule(idx) => {
                self.focus_nodule(idx);
            }
            Msg::RefocusSelectedNodule => {
                if let Some(idx) = self.selected_nodule {
                    self.focus_nodule(idx);
                }
            }
            Msg::ExplainSelectedNodule => {
                if self.ai_running {
                    return Task::none();
                }
                if let Some(n) = self.selected_nodule.and_then(|i| self.nodules.get(i)).cloned() {
                    self.inspector_tab = InspectorTab::Assistant;
                    let prompt = format!(
                        "请针对当前选中的肺结节 {}（位置：{}，等效直径：{:.1} mm，三维体积：{:.1} mm³，平均 HU {:.0}，峰值 HU {:.0}）给出结构化影像特征解读与常规随访参考建议（仅作辅助参考，不替代医生诊断）。",
                        n.id, n.lobe, n.diameter_mm, n.volume_mm3, n.mean_hu, n.max_hu
                    );
                    return self.launch_ai_turn(prompt);
                }
            }
            Msg::SetLayerOpacity(idx, val) => {
                if idx < 6 {
                    self.params_3d.solo_layer = None;
                    self.params_3d.solo_part = None;
                    self.params_3d.layers.opacity[idx] = val;
                    if val > 0.01 {
                        self.params_3d.layers.visible[idx] = true;
                    }
                    self.revision_3d = self.revision_3d.wrapping_add(1);
                }
            }
            Msg::ToggleLayerVisible(idx) => {
                if idx < 6 {
                    self.params_3d.solo_layer = None;
                    self.params_3d.solo_part = None;
                    self.params_3d.layers.visible[idx] = !self.params_3d.layers.visible[idx];
                    self.revision_3d = self.revision_3d.wrapping_add(1);
                }
            }
            Msg::ToggleSoloLayer(idx) => {
                if idx < 6 {
                    self.params_3d.solo_part = None;
                    if self.params_3d.solo_layer == Some(idx) {
                        self.params_3d.solo_layer = None;
                        self.params_3d.camera.distance = 1.72;
                        self.status = "已取消独显，恢复全部可见图层".into();
                    } else {
                        self.params_3d.solo_layer = Some(idx);
                        self.params_3d.camera.distance = 1.48;
                        self.status = format!(
                            "独显模式：{}（再次点击图层名恢复）",
                            AnatomyLayer::ALL[idx].label_cn()
                        );
                    }
                    self.revision_3d = self.revision_3d.wrapping_add(1);
                }
            }
            Msg::ToggleLayerGroupExpand(idx) => {
                if !self.expanded_layer_groups.remove(&idx) {
                    self.expanded_layer_groups.insert(idx);
                }
            }
            Msg::ToggleAllLayerGroups => {
                if self.expanded_layer_groups.len() >= 5 {
                    self.expanded_layer_groups.clear();
                } else {
                    self.expanded_layer_groups = (0..6).collect();
                }
            }
            Msg::SetPartScale(pid, val) => {
                if (pid as usize) < 64 {
                    self.params_3d.solo_part = None;
                    self.params_3d.part_scales[pid as usize] = val.clamp(0.0, 1.0);
                    self.revision_3d = self.revision_3d.wrapping_add(1);
                }
            }
            Msg::TogglePartVisible(pid) => {
                if (pid as usize) < 64 {
                    self.params_3d.solo_part = None;
                    let cur = self.params_3d.part_scales[pid as usize];
                    self.params_3d.part_scales[pid as usize] = if cur > 0.01 { 0.0 } else { 1.0 };
                    self.revision_3d = self.revision_3d.wrapping_add(1);
                }
            }
            Msg::ToggleSoloPart(pid, group_idx) => {
                if (pid as usize) < 64 && group_idx < 6 {
                    self.params_3d.solo_layer = None;
                    if self.params_3d.solo_part == Some((pid, group_idx)) {
                        self.params_3d.solo_part = None;
                        self.params_3d.camera.distance = 1.72;
                        self.status = "已取消分部独显，恢复全部结构".into();
                    } else {
                        self.params_3d.solo_part = Some((pid, group_idx));
                        self.params_3d.camera.distance = 1.48;
                        let part_name = self
                            .last_analysis
                            .as_ref()
                            .and_then(|a| a.parts.iter().find(|p| p.part_id == pid))
                            .map(|p| p.name_cn.as_str())
                            .unwrap_or("细分器官");
                        self.status = format!("分部独显：{part_name}（再次点击名称恢复）");
                    }
                    self.revision_3d = self.revision_3d.wrapping_add(1);
                }
            }
            Msg::ShowAllLayers => {
                self.params_3d.solo_layer = None;
                self.params_3d.solo_part = None;
                self.params_3d.part_scales = [1.0; 64];
                self.params_3d.layers.show_all();
                self.params_3d.explode_factor = 0.0;
                self.params_3d.slice_clip = false;
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::PickNiftiMask => {
                return Task::perform(
                    async move {
                        rfd::AsyncFileDialog::new()
                            .set_title("选择 TotalSegmentator / 外部 AI 3D 掩码 (.nii / .nii.gz)")
                            .add_filter("NIfTI 分割掩码", &["nii", "gz"])
                            .pick_file()
                            .await
                            .map(|h| h.path().to_path_buf())
                    },
                    Msg::NiftiMaskPicked,
                );
            }
            Msg::NiftiMaskPicked(Some(path)) => {
                if let Some((key, ref vol)) = self.volume {
                    match import_nifti_segmentation(&path, vol, &self.nodules) {
                        Ok(analysis) => {
                            let meshes = extract_anatomy_meshes(vol, &analysis);
                            let tri = meshes.total_triangles();
                            // Bump analyzed key by XORing with mask load so GPU re-uploads immediately
                            let mask_key = key.wrapping_add(0x9e37_79b9);
                            self.volume = Some((mask_key, Arc::clone(vol)));
                            self.analyzed_vol_key = mask_key;
                            self.last_analysis = Some(Arc::new(analysis));
                            self.anatomy_meshes = Some(Arc::new(meshes));
                            self.revision_3d = self.revision_3d.wrapping_add(1);
                            self.status = format!(
                                "已导入外部精细分割掩码：{}（{} 三角形）",
                                path.file_name()
                                    .map(|n| n.to_string_lossy().into_owned())
                                    .unwrap_or_default(),
                                tri
                            );
                        }
                        Err(e) => {
                            self.status = format!("导入 NIfTI 掩码失败：{e}");
                        }
                    }
                }
            }
            Msg::NiftiMaskPicked(None) => {}
            Msg::SetVisualMode(mode) => {
                self.params_3d.visual_mode = mode;
                self.status = format!("3D 视觉模式已切换为「{}」", mode.label_cn());
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::ToggleLightBackdrop => {
                self.params_3d.light_backdrop = !self.params_3d.light_backdrop;
                self.status = if self.params_3d.light_backdrop {
                    "3D 背景已切换为「纯白医学图谱棚拍」".into()
                } else {
                    "3D 背景已切换为「暗黑手术室工作台」".into()
                };
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::SetColorPalette(palette) => {
                self.params_3d.palette = palette;
                self.status = format!("3D 解剖色板已切换为「{}」", palette.label_cn());
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::SetExplodeFactor(v) => {
                self.params_3d.explode_factor = v;
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::ToggleSlicePlanes => {
                self.params_3d.show_slice_planes = !self.params_3d.show_slice_planes;
                if !self.params_3d.show_slice_planes {
                    self.params_3d.slice_clip = false;
                }
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::SetSliceAxis(axis) => {
                self.params_3d.slice_axis = axis.min(2);
                self.params_3d.show_slice_planes = true;
                let name = match axis {
                    0 => "横断面",
                    1 => "冠状面",
                    _ => "矢状面",
                };
                self.status = format!("3D 切面方向已切换为「{name}」");
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::ToggleSliceClip => {
                self.params_3d.show_slice_planes = true;
                self.params_3d.slice_clip = !self.params_3d.slice_clip;
                self.status = if self.params_3d.slice_clip {
                    "已沿当前 CT 切面剖开 3D 解剖结构".into()
                } else {
                    "已关闭切面剖开".into()
                };
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::ToggleBreathAnim => {
                self.breath_anim = !self.breath_anim;
                if !self.breath_anim {
                    self.params_3d.breath_phase = 0.0;
                }
                self.status = if self.breath_anim {
                    "呼吸形变演示中（CT 为静态采集，仅供示意）".into()
                } else {
                    "已停止呼吸演示".into()
                };
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::ToggleAutoSpin => {
                self.auto_spin = !self.auto_spin;
                self.status = if self.auto_spin {
                    "已开启 3D 自动旋转".into()
                } else {
                    "已停止自动旋转".into()
                };
            }
            Msg::AnimTick => {
                self.params_3d.anim_time += 0.033;
                if self.breath_anim {
                    self.params_3d.breath_phase =
                        0.5 - 0.5 * (self.params_3d.anim_time * 1.42).cos();
                } else {
                    self.params_3d.breath_phase = 0.0;
                }
                if self.auto_spin {
                    self.params_3d.camera.yaw_deg =
                        (self.params_3d.camera.yaw_deg + 0.55) % 360.0;
                }
                self.revision_3d = self.revision_3d.wrapping_add(1);
            }
            Msg::Toggle3dCrosshair => {
                self.show_3d_crosshair = !self.show_3d_crosshair;
            }
            Msg::ToggleCallouts => {
                self.show_callouts = !self.show_callouts;
            }
            Msg::Toggle2dZoom(vp_idx) => {
                let cur = self
                    .snapshot
                    .viewports
                    .get(vp_idx)
                    .map(|v| v.zoom)
                    .unwrap_or(1.0);
                let next_zoom = if cur > 1.4 { 1.0 } else { 2.35 };
                let _ = self.workspace.apply_action(json!({
                    "action": "set_transform",
                    "viewport": vp_idx,
                    "zoom": next_zoom,
                    "pan_x": 0.0,
                    "pan_y": 0.0
                }));
                self.sync_from_workspace();
            }
            Msg::ExportDocxReport => {
                if let (Some((_, vol)), Some(meshes)) = (&self.volume, &self.anatomy_meshes) {
                    let study_title = self
                        .active_study_label()
                        .unwrap_or_else(|| "胸部薄层 CT".into());
                    let body_region = self
                        .last_analysis
                        .as_ref()
                        .map(|a| a.body_region)
                        .unwrap_or(BodyRegion::Thorax);
                    let parts = self
                        .last_analysis
                        .as_ref()
                        .map(|a| a.parts.as_slice())
                        .unwrap_or(&[]);
                    let last_ai = self
                        .ai_sessions
                        .active_messages()
                        .iter()
                        .rev()
                        .find(|m| m.role == ChatRole::Assistant && !m.content.trim().is_empty())
                        .map(|m| m.content.as_str());
                    let ts = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    let out_path = std::env::temp_dir().join(format!("QuickDICOM_诊断报告_{ts}.docx"));
                    match export_clinical_docx_report(
                        &out_path,
                        &study_title,
                        body_region,
                        vol,
                        meshes,
                        parts,
                        &self.nodules,
                        self.selected_nodule,
                        &self.params_3d,
                        last_ai,
                    ) {
                        Ok(saved) => {
                            open_with_system_app(&saved);
                            self.status = format!("Word 诊断报告 (.docx) 已生成并打开：{}", saved.display());
                        }
                        Err(e) => self.status = format!("导出 Word 报告失败：{e}"),
                    }
                }
            }
            Msg::ExportXlsxReport => {
                if let Some((_, vol)) = &self.volume {
                    let study_title = self
                        .active_study_label()
                        .unwrap_or_else(|| "胸部薄层 CT".into());
                    let body_region = self
                        .last_analysis
                        .as_ref()
                        .map(|a| a.body_region)
                        .unwrap_or(BodyRegion::Thorax);
                    let parts = self
                        .last_analysis
                        .as_ref()
                        .map(|a| a.parts.as_slice())
                        .unwrap_or(&[]);
                    let ts = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    let out_path = std::env::temp_dir().join(format!("QuickDICOM_病灶定量表_{ts}.xlsx"));
                    match export_clinical_xlsx_report(
                        &out_path,
                        &study_title,
                        body_region,
                        vol,
                        parts,
                        &self.nodules,
                    ) {
                        Ok(saved) => {
                            open_with_system_app(&saved);
                            self.status = format!("Excel 定量表 (.xlsx) 已导出：{}", saved.display());
                        }
                        Err(e) => self.status = format!("导出 Excel 失败：{e}"),
                    }
                }
            }
            Msg::ExportPptxReport => {
                if let (Some((_, vol)), Some(meshes)) = (&self.volume, &self.anatomy_meshes) {
                    let study_title = self
                        .active_study_label()
                        .unwrap_or_else(|| "胸部薄层 CT".into());
                    let body_region = self
                        .last_analysis
                        .as_ref()
                        .map(|a| a.body_region)
                        .unwrap_or(BodyRegion::Thorax);
                    let parts = self
                        .last_analysis
                        .as_ref()
                        .map(|a| a.parts.as_slice())
                        .unwrap_or(&[]);
                    let last_ai = self
                        .ai_sessions
                        .active_messages()
                        .iter()
                        .rev()
                        .find(|m| m.role == ChatRole::Assistant && !m.content.trim().is_empty())
                        .map(|m| m.content.as_str());
                    let ts = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    let out_path = std::env::temp_dir().join(format!("QuickDICOM_MDT病例汇报_{ts}.pptx"));
                    match export_clinical_pptx_report(
                        &out_path,
                        &study_title,
                        body_region,
                        vol,
                        meshes,
                        parts,
                        &self.nodules,
                        self.selected_nodule,
                        &self.params_3d,
                        last_ai,
                    ) {
                        Ok(saved) => {
                            open_with_system_app(&saved);
                            self.status = format!("PPT 病例汇报 (.pptx) 已生成并打开：{}", saved.display());
                        }
                        Err(e) => self.status = format!("导出 PPT 失败：{e}"),
                    }
                }
            }
            Msg::ExportHtmlReport => {
                if let (Some((_, vol)), Some(meshes)) = (&self.volume, &self.anatomy_meshes) {
                    let study_title = self
                        .snapshot
                        .studies
                        .iter()
                        .find(|s| Some(s.study_uid.as_str()) == self.snapshot.active_study_uid.as_deref())
                        .or_else(|| self.snapshot.studies.first())
                        .map(|s| {
                            if !s.study_description.trim().is_empty() {
                                s.study_description.clone()
                            } else {
                                "胸部薄层 CT".into()
                            }
                        })
                        .unwrap_or_else(|| "胸部薄层 CT".into());
                    let last_ai = self
                        .ai_sessions
                        .active_messages()
                        .iter()
                        .rev()
                        .find(|m| m.role == ChatRole::Assistant && !m.content.trim().is_empty())
                        .map(|m| m.content.as_str());
                    let ts = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    let out_path = std::env::temp_dir()
                        .join(format!("QuickDICOM_Report_{ts}.html"));
                    match export_clinical_html_report(
                        &out_path,
                        &study_title,
                        vol,
                        meshes,
                        &self.nodules,
                        self.selected_nodule,
                        &self.params_3d,
                        last_ai,
                    ) {
                        Ok(saved) => {
                            open_in_default_browser(&saved);
                            self.status = format!("图文影像报告已导出并在浏览器打开：{}", saved.display());
                        }
                        Err(e) => {
                            self.status = format!("导出图文报告失败：{e}");
                        }
                    }
                }
            }
            Msg::GenerateAiReport => {
                if self.ai_running {
                    return Task::none();
                }
                self.inspector_tab = InspectorTab::Assistant;
                self.ai_sessions_open = false;
                let mut summary = String::from(
                    "请基于当前 CT 影像与检出病灶数据，先撰写一份结构化中文《影像辅助诊断报告》（包含：一、检查所见；二、影像学印象；三、随访与临床建议；仅作辅助参考，不替代医生诊断），并立即调用 `dicom_export_report_docx` 工具将你撰写的完整报告正文打包导出为可编辑的 Word (.docx) 文件（嵌入 3D 重建图与重点病灶特写）：\n",
                );
                if self.nodules.is_empty() {
                    summary.push_str(
                        "当前未检出明显孤立肺结节，请先调用 dicom_list_anatomy_parts 查看序列与动态解剖信息后总结并导出 Word 报告。",
                    );
                } else {
                    for n in self.nodules.iter() {
                        summary.push_str(&format!(
                            "- {} ({}): 等效直径 {:.1} mm，体积 {:.1} mm³，平均 HU {:.0}，峰值 HU {:.0}\n",
                            n.id, n.lobe, n.diameter_mm, n.volume_mm3, n.mean_hu, n.max_hu
                        ));
                    }
                    summary.push_str(
                        "请将结构化正文传入 dicom_export_report_docx 的 narrative_markdown 参数，并在回复中用 Markdown 展示报告摘要及 .docx 保存路径。",
                    );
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
                self.show_3d_crosshair = true;
                self.sync_from_workspace();

                // Synchronize with right-side Nodule Findings if clicked near a detected lesion
                if let Some((_, ref vol)) = self.volume {
                    let ext = vol.extent_mm();
                    let cn = self.snapshot.crosshair_norm;
                    let mut nearest: Option<(usize, f32)> = None;
                    for (idx, n) in self.nodules.iter().enumerate() {
                        let dx = (cn[0] as f32 - n.center_norm[0]) * ext[0];
                        let dy = (cn[1] as f32 - n.center_norm[1]) * ext[1];
                        let dz = (cn[2] as f32 - n.center_norm[2]) * ext[2];
                        let d_mm = (dx * dx + dy * dy + dz * dz).sqrt();
                        if d_mm <= 18.0 && nearest.map_or(true, |(_, bd)| d_mm < bd) {
                            nearest = Some((idx, d_mm));
                        }
                    }
                    if let Some((idx, _)) = nearest {
                        self.selected_nodule = Some(idx);
                        self.refresh_nodule_zoom();
                    }
                    if let Some(hu) = self.crosshair_hu {
                        let z_idx = self.snapshot.viewports[0].slice_index + 1;
                        let z_cnt = self.snapshot.viewports[0].slice_count.max(1);
                        self.status = format!("MPR ↔ 3D 同步定位 · 横断面 {z_idx}/{z_cnt} · 密度 {hu:.0} HU");
                    }
                }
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
                        self.inspector_tab = InspectorTab::Findings;
                        self.focus_nodule(idx);
                        return Task::none();
                    }
                    VolumeViewportEvent::PickSurface { ray_origin, ray_dir } => {
                        if let (Some(analysis), Some(meshes)) =
                            (&self.last_analysis, &self.anatomy_meshes)
                        {
                            let ops = self.params_3d.effective_layer_opacities();
                            let vis = [
                                ops[0] > 0.01,
                                ops[1] > 0.01,
                                ops[2] > 0.01,
                                ops[3] > 0.01,
                                ops[4] > 0.01,
                                ops[5] > 0.01,
                            ];
                            let cut = self.params_3d.active_cut_plane(meshes.world_half);
                            if let Some(hit) = pick_surface_ray(
                                analysis,
                                meshes.world_half,
                                ray_origin,
                                ray_dir,
                                vis,
                                cut,
                            ) {
                                let _ = self.workspace.apply_action(json!({
                                    "action": "set_mpr",
                                    "crosshair_norm": [hit.norm_pos[0], hit.norm_pos[1], hit.norm_pos[2]],
                                }));
                                self.show_3d_crosshair = true;
                                self.sync_from_workspace();
                                let hu_str = self
                                    .crosshair_hu
                                    .map(|h| format!(" · {h:.0} HU"))
                                    .unwrap_or_default();
                                self.status = format!(
                                    "3D → 2D 反向定位：{}{hu_str}（横断面 {}/{}）",
                                    hit.layer.label_cn(),
                                    self.snapshot.viewports[0].slice_index + 1,
                                    self.snapshot.viewports[0].slice_count.max(1)
                                );
                                return Task::none();
                            }
                        }
                    }
                }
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
                    palette: self.params_3d.palette,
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
            Msg::AiEditorAction(action) => {
                self.ai_editor.perform(action);
                self.ai_input = self.ai_editor.text();
                self.ai_copy_toast = None;
            }
            Msg::AiPickFiles => {
                return Task::perform(
                    async move {
                        rfd::AsyncFileDialog::new()
                            .set_title("选择图片、检查报告文档或 DICOM/ZIP 影像文件")
                            .add_filter(
                                "图片与病历/影像文档",
                                &[
                                    "png", "jpg", "jpeg", "webp", "bmp", "docx", "pdf", "txt",
                                    "md", "csv", "json", "xml", "dcm", "dicom", "ima", "zip",
                                ],
                            )
                            .pick_files()
                            .await
                            .map(|handles| handles.into_iter().map(|h| h.path().to_path_buf()).collect())
                            .unwrap_or_default()
                    },
                    Msg::AiFilesPicked,
                );
            }
            Msg::AiPickFolder => {
                return Task::perform(
                    async move {
                        rfd::AsyncFileDialog::new()
                            .set_title("选择本地病例 / DICOM 影像文件夹")
                            .pick_folder()
                            .await
                            .map(|h| vec![h.path().to_path_buf()])
                            .unwrap_or_default()
                    },
                    Msg::AiFilesPicked,
                );
            }
            Msg::AiFilesPicked(paths) => {
                let mut added = 0usize;
                for p in paths {
                    match load_attachment_from_path(&p) {
                        Ok(att) => {
                            self.ai_attachments.push(att);
                            added += 1;
                        }
                        Err(e) => {
                            self.status = format!("附件加载失败：{e}");
                        }
                    }
                }
                if added > 0 {
                    self.inspector_tab = InspectorTab::Assistant;
                    self.status = format!("已添加 {added} 份资料到 Mini QuickAgent 对话附件");
                }
            }
            Msg::AiRemoveAttachment(idx) => {
                if idx < self.ai_attachments.len() {
                    self.ai_attachments.remove(idx);
                }
            }
            Msg::AiSendInput => {
                if self.ai_running {
                    return Task::none();
                }
                let mut prompt = self.ai_input.trim().to_string();
                if prompt.is_empty() && self.ai_attachments.is_empty() {
                    return Task::none();
                }
                if prompt.is_empty() {
                    let has_imaging = self
                        .ai_attachments
                        .iter()
                        .any(|a| a.kind == AttachmentKind::ImagingSource);
                    prompt = if has_imaging {
                        "请检查我附带的影像资料/目录，并在软件中直接打开查看。".to_string()
                    } else {
                        "请阅读我上传的图片或报告文档，并结合当前 CT 影像做对照分析。".to_string()
                    };
                }
                self.ai_input.clear();
                self.ai_editor = text_editor::Content::new();
                self.ai_sessions_open = false;
                self.ai_copy_toast = None;
                let atts = std::mem::take(&mut self.ai_attachments);
                return self.launch_ai_turn_with_attachments(prompt, atts);
            }
            Msg::AiSendPrompt(prompt) => {
                if self.ai_running {
                    return Task::none();
                }
                self.inspector_tab = InspectorTab::Assistant;
                self.ai_sessions_open = false;
                self.ai_copy_toast = None;
                let atts = std::mem::take(&mut self.ai_attachments);
                return self.launch_ai_turn_with_attachments(prompt, atts);
            }
            Msg::AiStop => {
                if let Some(ref flag) = self.ai_cancel {
                    flag.store(true, Ordering::Release);
                }
            }
            Msg::AiToggleSessions => {
                self.ai_sessions_open = !self.ai_sessions_open;
                self.ai_copy_toast = None;
            }
            Msg::AiSessionQueryChanged(q) => {
                self.ai_session_query = q;
            }
            Msg::AiSessionScopeChanged(scope) => {
                self.ai_session_scope = scope;
            }
            Msg::AiNewSession => {
                if !self.ai_running {
                    let study_label = self.active_study_label();
                    self.ai_sessions.start_new_session(study_label);
                    let _ = save_chat_sessions(APP_ID, &self.ai_sessions);
                    self.ai_sessions_open = false;
                    self.ai_expanded_processes.clear();
                    self.ai_attachments.clear();
                    self.ai_copy_toast = None;
                    self.status = "已新建 AI 影像对话".into();
                }
            }
            Msg::AiSelectSession(id) => {
                if !self.ai_running && self.ai_sessions.select_session(&id) {
                    let _ = save_chat_sessions(APP_ID, &self.ai_sessions);
                    self.ai_sessions_open = false;
                    self.ai_expanded_processes.clear();
                    self.ai_copy_toast = None;
                    if let Some(sess) = self.ai_sessions.active_session() {
                        self.status = format!("已切换至历史会话：{}", sess.display_title());
                    }
                }
            }
            Msg::AiTogglePinSession(id) => {
                self.ai_sessions.toggle_pin(&id);
                let _ = save_chat_sessions(APP_ID, &self.ai_sessions);
            }
            Msg::AiDeleteSession(id) => {
                if !self.ai_running {
                    self.ai_sessions.delete_session(&id);
                    let _ = save_chat_sessions(APP_ID, &self.ai_sessions);
                    self.ai_expanded_processes.clear();
                }
            }
            Msg::AiToggleProcess(idx) => {
                if !self.ai_expanded_processes.remove(&idx) {
                    self.ai_expanded_processes.insert(idx);
                }
            }
            Msg::AiTurnFinished(res) => {
                self.ai_running = false;
                self.ai_cancel = None;
                let study_label = self.active_study_label();
                match res {
                    Ok(outcome) => {
                        self.ai_sessions
                            .push_message(outcome.assistant_message, study_label.as_deref());
                        let _ = save_chat_sessions(APP_ID, &self.ai_sessions);
                        if outcome.mutated_state {
                            let prev_key = self.analyzed_vol_key;
                            self.sync_from_workspace();
                            if self.analyzed_vol_key != prev_key && !self.nodules.is_empty() {
                                self.focus_nodule(0);
                            }
                        }
                        self.status = format!("Mini QuickAgent 完成（{} ms）", outcome.elapsed_ms);
                    }
                    Err(err) => {
                        self.ai_sessions.push_message(
                            ChatMessage {
                                role: ChatRole::Assistant,
                                content: err,
                                reasoning: None,
                                tools: Vec::new(),
                                attachments: Vec::new(),
                                elapsed_ms: None,
                            },
                            study_label.as_deref(),
                        );
                        let _ = save_chat_sessions(APP_ID, &self.ai_sessions);
                    }
                }
            }
            // ── Model Settings Modal ───────────────────────────────────────
            Msg::ToggleModelSettings => {
                self.show_model_settings = !self.show_model_settings;
                if self.show_model_settings {
                    self.draft_config = self.ai_config.clone();
                    self.conn_status = None;
                    self.fetching_models = false;
                    self.testing_conn = false;
                    self.fetched_models.clear();
                }
            }
            Msg::ModelSelectPreset(preset) => {
                self.draft_config = MiniModelConfig::for_preset(preset);
                self.conn_status = None;
                self.fetching_models = false;
                self.testing_conn = false;
                self.fetched_models.clear();
            }
            Msg::ModelImportQuickAgent => {
                if let Some(imported) = import_deepseek_from_quickagent() {
                    self.draft_config = imported;
                    self.conn_status = Some((
                        true,
                        "已从本机 QuickAgent providers.yml 导入 DeepSeek 配置".into(),
                    ));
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
            Msg::ModelFetchList => {
                if self.fetching_models {
                    return Task::none();
                }
                self.fetching_models = true;
                self.conn_status = None;
                let cfg = self.draft_config.clone();
                return Task::perform(
                    async move { fetch_available_models(&cfg).await.map_err(|e| e.to_string()) },
                    Msg::ModelFetchFinished,
                );
            }
            Msg::ModelFetchFinished(res) => {
                self.fetching_models = false;
                match res {
                    Ok(models) => {
                        let count = models.len();
                        let cur = self.draft_config.model.trim().to_string();
                        if !models.iter().any(|m| m == &cur)
                            && let Some(first) = models.first()
                        {
                            self.draft_config.model = first.clone();
                            self.conn_status = Some((
                                true,
                                format!("已获取 {count} 个模型，并自动填入「{first}」"),
                            ));
                        } else {
                            self.conn_status =
                                Some((true, format!("已获取 {count} 个可用模型，点击上方标签可一键切换")));
                        }
                        self.fetched_models = models;
                    }
                    Err(e) => {
                        self.fetched_models.clear();
                        self.conn_status = Some((false, e));
                    }
                }
            }
            Msg::ModelPickFetched(model_id) => {
                self.draft_config.model = model_id.clone();
                self.conn_status = Some((true, format!("已选择模型：{model_id}（记得点击保存并生效）")));
            }
            Msg::ModelTestConnection => {
                if self.testing_conn {
                    return Task::none();
                }
                self.testing_conn = true;
                self.conn_status = None;
                let mut cfg = self.draft_config.clone();
                return Task::perform(
                    async move {
                        let mut discovered = Vec::new();
                        // If the user left Model Name blank, auto-discover via /v1/models first!
                        if cfg.model.trim().is_empty() && !cfg.normalized_base_url().is_empty() {
                            match fetch_available_models(&cfg).await {
                                Ok(models) if !models.is_empty() => {
                                    cfg.model = models[0].clone();
                                    discovered = models;
                                }
                                Ok(_) => {}
                                Err(e) => return (Err(e.to_string()), Vec::new()),
                            }
                        }
                        let res = test_model_connection(&cfg).await.map_err(|e| e.to_string());
                        (res, discovered)
                    },
                    |(res, discovered)| Msg::ModelTestFinished(res, discovered),
                );
            }
            Msg::ModelTestFinished(res, discovered) => {
                self.testing_conn = false;
                if !discovered.is_empty() {
                    if self.draft_config.model.trim().is_empty() {
                        self.draft_config.model = discovered[0].clone();
                    }
                    self.fetched_models = discovered;
                }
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

    fn active_study_label(&self) -> Option<String> {
        let s = self
            .snapshot
            .studies
            .iter()
            .find(|s| Some(s.study_uid.as_str()) == self.snapshot.active_study_uid.as_deref())
            .or_else(|| self.snapshot.studies.first())?;
        let label = if !s.study_description.trim().is_empty() {
            s.study_description.trim().to_string()
        } else if !s.patient_id.trim().is_empty() {
            s.patient_id.trim().to_string()
        } else {
            s.study_uid.chars().take(24).collect()
        };
        Some(label)
    }

    fn build_ai_ui_state<'a>(&'a self, study_label: Option<&'a str>) -> MiniAiUiState<'a> {
        let active_title = self
            .ai_sessions
            .active_session()
            .map(|s| s.display_title())
            .unwrap_or("新对话");
        MiniAiUiState {
            config: &self.ai_config,
            draft_config: &self.draft_config,
            sessions: &self.ai_sessions.sessions,
            active_session_id: self.ai_sessions.active_session_id.as_deref(),
            active_session_title: active_title,
            sessions_open: self.ai_sessions_open,
            session_query: &self.ai_session_query,
            session_scope: self.ai_session_scope,
            current_study_label: study_label,
            messages: self.ai_sessions.active_messages(),
            expanded_processes: &self.ai_expanded_processes,
            pending_attachments: &self.ai_attachments,
            editor: &self.ai_editor,
            input: &self.ai_input,
            running: self.ai_running,
            drawer_width: self.right_drawer_width,
            copy_toast: self.ai_copy_toast.as_deref(),
            reveal_key: self.reveal_key,
            testing_conn: self.testing_conn,
            fetching_models: self.fetching_models,
            fetched_models: &self.fetched_models,
            conn_status: self.conn_status.as_ref(),
        }
    }

    fn launch_ai_turn(&mut self, prompt: String) -> Task<Msg> {
        self.launch_ai_turn_with_attachments(prompt, Vec::new())
    }

    fn launch_ai_turn_with_attachments(
        &mut self,
        prompt: String,
        attachments: Vec<ChatAttachment>,
    ) -> Task<Msg> {
        let history = self.ai_sessions.active_messages().to_vec();
        let att_labels: Vec<String> = attachments.iter().map(|a| a.chip_label()).collect();
        let study_label = self.active_study_label();
        self.ai_sessions.push_message(
            ChatMessage {
                role: ChatRole::User,
                content: prompt.clone(),
                reasoning: None,
                tools: Vec::new(),
                attachments: att_labels,
                elapsed_ms: None,
            },
            study_label.as_deref(),
        );
        let _ = save_chat_sessions(APP_ID, &self.ai_sessions);
        let cancel = Arc::new(AtomicBool::new(false));
        self.ai_cancel = Some(Arc::clone(&cancel));
        self.ai_running = true;

        let cfg = self.ai_config.clone();
        let ws = Arc::clone(&self.workspace);
        Task::perform(
            async move {
                let domain: Arc<dyn qa_mini_agent::MiniAgentDomain> =
                    Arc::new(MedicalMiniDomain::new(ws));
                run_agent_turn_with_attachments(&cfg, domain, &history, &prompt, &attachments, cancel)
                    .await
                    .map_err(|e| e.to_string())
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
            container(text("空视口").size(11).color(FG_MUTED))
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

        let (l_dir, r_dir) = match vp.view_mode {
            ViewMode::Axial | ViewMode::Coronal | ViewMode::Volume3d => ("R", "L"),
            ViewMode::Sagittal => ("A", "P"),
        };
        let zoomed = vp.zoom > 1.4;
        let hud = column![
            row![
                container(text(title).size(10.0).color(FG_PRIMARY))
                    .padding([2, 6])
                    .style(|_| container::Style {
                        background: Some(Background::Color(Color::from_rgba8(14, 16, 20, 0.80))),
                        border: Border {
                            radius: 4.0.into(),
                            ..Default::default()
                        },
                        ..Default::default()
                    }),
                space::horizontal(),
                button(
                    text(if zoomed { "1×" } else { "2.4×" })
                        .size(9.6)
                        .color(if zoomed { Color::from_rgb8(9, 16, 14) } else { FG_MUTED })
                )
                .padding([1, 5])
                .style(move |_, _| button::Style {
                    background: Some(Background::Color(if zoomed {
                        EMERALD
                    } else {
                        Color::from_rgba8(20, 24, 30, 0.78)
                    })),
                    text_color: FG_PRIMARY,
                    border: Border {
                        radius: 4.0.into(),
                        width: 1.0,
                        color: Color::from_rgba(1.0, 1.0, 1.0, 0.12),
                    },
                    ..Default::default()
                })
                .on_press(Msg::Toggle2dZoom(idx)),
                text(format!("{}/{}", vp.slice_index + 1, vp.slice_count.max(1)))
                    .size(10.0)
                    .color(EMERALD_SOFT),
            ]
            .spacing(4)
            .align_y(Alignment::Center)
            .width(Length::Fill),
            space::vertical(),
            row![
                text(l_dir).size(9.8).color(Color::from_rgba8(185, 204, 219, 0.78)),
                space::horizontal(),
                text(r_dir).size(9.8).color(Color::from_rgba8(185, 204, 219, 0.78)),
            ]
            .width(Length::Fill),
            space::vertical(),
        ]
        .padding([4, 6])
        .width(Length::Fill)
        .height(Length::Fill);

        container(
            stack![img_layer, pointer, hud]
                .width(Length::Fill)
                .height(Length::Fill),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .style(move |_| container::Style {
            background: Some(Background::Color(Color::from_rgb8(6, 7, 9))),
            border: Border {
                color: if is_active {
                    EMERALD
                } else {
                    Color::from_rgba(1.0, 1.0, 1.0, 0.08)
                },
                width: 1.0,
                radius: 8.0.into(),
            },
            ..Default::default()
        })
        .into()
    }

    /// LEFT COLUMN (`304px`): Equal-width Vertical 3-Slice Radiological MPR Film Strip.
    fn view_left_mpr_strip(&self) -> Element<'_, Msg> {
        let vp0 = &self.snapshot.viewports[0];
        let header = row![
            text("MPR 切片栈").size(12.2).color(FG_PRIMARY),
            space::horizontal(),
            icon_pill_btn("肺窗", Msg::SetWindowPreset("lung"), vp0.window_preset == "lung"),
            icon_pill_btn(
                "纵隔",
                Msg::SetWindowPreset("mediastinum"),
                vp0.window_preset == "mediastinum"
            ),
            icon_pill_btn("骨窗", Msg::SetWindowPreset("bone"), vp0.window_preset == "bone"),
        ]
        .spacing(4)
        .align_y(Alignment::Center);

        let footer = row![
            text(format!("W {:.0} / L {:.0}", vp0.window_width, vp0.window_center))
                .size(10.4)
                .color(FG_MUTED),
            space::horizontal(),
            icon_pill_btn("重置灰度", Msg::ResetActiveViewport, false),
            icon_pill_btn("撤销", Msg::Undo, false),
        ]
        .spacing(5)
        .align_y(Alignment::Center);

        container(
            column![
                header,
                self.view_2d_cell(0, "横断面 · AXIAL"),
                self.view_2d_cell(1, "冠状面 · CORONAL"),
                self.view_2d_cell(2, "矢状面 · SAGITTAL"),
                footer,
            ]
            .spacing(7)
            .padding(9)
            .width(Length::Fill)
            .height(Length::Fill),
        )
        .width(Length::Fixed(304.0))
        .height(Length::Fill)
        .style(|_| container::Style {
            background: Some(Background::Color(BG_RAIL)),
            border: Border {
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
                width: 1.0,
                radius: 0.0.into(),
            },
            ..Default::default()
        })
        .into()
    }

    /// CENTER STAGE (`Fill`): Expansive 4x MSAA 3D Stage with centered Mode+Palette pill
    /// and bottom 6-layer quick-toggle chip dock + Exploded View / Slice Plane controls.
    fn view_3d_stage(&self) -> Element<'_, Msg> {
        let mode = self.params_3d.visual_mode;
        let pal = self.params_3d.palette;

        let viewport_el: Element<'_, Msg> = if let Some((vol_key, ref vol)) = self.volume {
            volume_3d_view(
                VolumeViewportWidget {
                    volume: Arc::clone(vol),
                    meshes: self.anatomy_meshes.as_ref().map(Arc::clone),
                    nodules: Arc::clone(&self.nodules),
                    selected_nodule: self.selected_nodule,
                    show_callouts: self.show_callouts,
                    crosshair_world: if self.show_3d_crosshair {
                        self.crosshair_world
                    } else {
                        None
                    },
                    crosshair_hu: self.crosshair_hu,
                    volume_key: vol_key,
                    params: self.params_3d,
                    signature: self.revision_3d,
                },
                Msg::Viewport3d,
            )
        } else {
            container(text("等待 3D CT 体数据…").size(12).color(FG_MUTED))
                .width(Length::Fill)
                .height(Length::Fill)
                .align_x(Alignment::Center)
                .align_y(Alignment::Center)
                .into()
        };

        // Top-Center Floating Segmented Capsule: Mode (玻璃透视 / 解剖写实 / 全息星云) + Palette (临床珊瑚 / 翡翠显微 / 冰蓝经典)
        let center_capsule = container(
            row![
                icon_pill_btn("玻璃透视", Msg::SetVisualMode(VolumeVisualMode::XRay), mode == VolumeVisualMode::XRay),
                icon_pill_btn("解剖写实", Msg::SetVisualMode(VolumeVisualMode::Realistic), mode == VolumeVisualMode::Realistic),
                icon_pill_btn("全息星云", Msg::SetVisualMode(VolumeVisualMode::Nebula), mode == VolumeVisualMode::Nebula),
                text("·").size(14).color(FG_MUTED),
                icon_pill_btn("临床珊瑚", Msg::SetColorPalette(AnatomyColorPalette::ClinicalCoral), pal == AnatomyColorPalette::ClinicalCoral),
                icon_pill_btn("翡翠显微", Msg::SetColorPalette(AnatomyColorPalette::EmeraldMicro), pal == AnatomyColorPalette::EmeraldMicro),
                icon_pill_btn("冰蓝经典", Msg::SetColorPalette(AnatomyColorPalette::ClassicCyan), pal == AnatomyColorPalette::ClassicCyan),
            ]
            .spacing(4)
            .align_y(Alignment::Center),
        )
        .padding([4, 6])
        .style(|_| container::Style {
            background: Some(Background::Color(Color::from_rgba8(18, 20, 25, 0.86))),
            border: Border {
                radius: 10.0.into(),
                width: 1.0,
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.12),
            },
            ..Default::default()
        });

        let top_overlay = container(
            row![
                space::horizontal(),
                center_capsule,
                space::horizontal(),
                icon_pill_btn(
                    if self.params_3d.light_backdrop { "白底" } else { "暗底" },
                    Msg::ToggleLightBackdrop,
                    self.params_3d.light_backdrop,
                ),
                icon_pill_btn(
                    if self.params_3d.camera.orthographic { "正交" } else { "透视" },
                    Msg::ToggleOrtho,
                    false,
                ),
                icon_pill_btn("复位", Msg::Reset3dView, false),
                icon_pill_btn("导出 STL", Msg::ExportStl, false),
            ]
            .spacing(5)
            .align_y(Alignment::Center)
            .width(Length::Fill),
        )
        .padding([10, 12]);

        // Bottom Dock Row 1: 6 Interactive Colored Layer Chips (synced with active 3D palette!)
        let swatches = pal.layer_swatches();
        let mut chip_row = row![text("图层快切").size(10.8).color(FG_MUTED)]
            .spacing(6)
            .align_y(Alignment::Center);
        for layer in AnatomyLayer::ALL {
            let i = layer.index();
            let vis = self.params_3d.layers.visible[i];
            let [r, g, b] = swatches[i];
            let dot = container(space().width(7).height(7)).style(move |_| container::Style {
                background: Some(Background::Color(if vis {
                    Color::from_rgb8(r, g, b)
                } else {
                    Color::from_rgb8(75, 82, 96)
                })),
                border: Border {
                    radius: 4.0.into(),
                    ..Default::default()
                },
                ..Default::default()
            });
            let chip = button(
                row![
                    dot,
                    text(layer.label_cn())
                        .size(10.8)
                        .color(if vis { FG_PRIMARY } else { FG_MUTED }),
                ]
                .spacing(5)
                .align_y(Alignment::Center),
            )
            .padding([3, 8])
            .style(move |_, _| button::Style {
                background: Some(Background::Color(if vis {
                    BG_CONTROL
                } else {
                    BG_CANVAS
                })),
                text_color: FG_PRIMARY,
                border: Border {
                    radius: 999.0.into(),
                    width: 1.0,
                    color: if vis {
                        Color::from_rgba8(r, g, b, 0.45)
                    } else {
                        Color::from_rgba(1.0, 1.0, 1.0, 0.07)
                    },
                },
                ..Default::default()
            })
            .on_press(Msg::ToggleLayerVisible(i));
            chip_row = chip_row.push(chip);
        }

        // Bottom Dock Row 2: Exploded View + Clipping + Breath + Spin + 3-Axis Slice Clip + Callouts
        let mut controls_row = row![
            text("拆解").size(10.8).color(FG_PRIMARY),
            slider(0.0_f32..=1.0_f32, self.params_3d.explode_factor, Msg::SetExplodeFactor)
                .step(0.02_f32)
                .width(86),
            text(format!("裁剪 {:.0}%", self.params_3d.clip_depth * 100.0))
                .size(10.4)
                .color(FG_MUTED),
            slider(0.0_f32..=0.80_f32, self.params_3d.clip_depth, Msg::Set3dClip)
                .step(0.02_f32)
                .width(66),
            space::horizontal(),
            icon_pill_btn(
                if self.breath_anim { "停止呼吸" } else { "呼吸演示" },
                Msg::ToggleBreathAnim,
                self.breath_anim,
            ),
            icon_pill_btn("自转", Msg::ToggleAutoSpin, self.auto_spin),
            icon_pill_btn("3D 准星", Msg::Toggle3dCrosshair, self.show_3d_crosshair),
            icon_pill_btn("切面联动", Msg::ToggleSlicePlanes, self.params_3d.show_slice_planes),
        ]
        .spacing(6)
        .align_y(Alignment::Center)
        .width(Length::Fill);

        if self.params_3d.show_slice_planes {
            controls_row = controls_row
                .push(icon_pill_btn("横", Msg::SetSliceAxis(0), self.params_3d.slice_axis == 0))
                .push(icon_pill_btn("冠", Msg::SetSliceAxis(1), self.params_3d.slice_axis == 1))
                .push(icon_pill_btn("矢", Msg::SetSliceAxis(2), self.params_3d.slice_axis == 2))
                .push(icon_pill_btn("剖开", Msg::ToggleSliceClip, self.params_3d.slice_clip));
        }
        controls_row = controls_row.push(icon_pill_btn("3D 标注", Msg::ToggleCallouts, self.show_callouts));

        let bottom_dock = container(column![chip_row, controls_row].spacing(7))
            .padding([8, 12])
            .width(Length::Fill)
            .style(|_| container::Style {
                background: Some(Background::Color(BG_RAIL)),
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
            background: Some(Background::Color(BG_CANVAS)),
            ..Default::default()
        });

        column![canvas_box, bottom_dock]
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    fn view(&self) -> Element<'_, Msg> {
        let brand_emblem = container(text("Q").size(12.5).color(Color::from_rgb8(9, 16, 14)))
            .width(Length::Fixed(22.0))
            .height(Length::Fixed(22.0))
            .align_x(Alignment::Center)
            .align_y(Alignment::Center)
            .style(|_| container::Style {
                background: Some(Background::Color(EMERALD)),
                border: Border {
                    radius: 6.0.into(),
                    ..Default::default()
                },
                ..Default::default()
            });

        let report_btn = button(
            text("✦ AI 影像报告")
                .size(11.6)
                .color(Color::from_rgb8(9, 16, 14)),
        )
        .padding([5, 13])
        .style(|_, _| button::Style {
            background: Some(Background::Color(EMERALD)),
            text_color: Color::from_rgb8(9, 16, 14),
            border: Border {
                radius: 7.0.into(),
                ..Default::default()
            },
            ..Default::default()
        })
        .on_press(Msg::GenerateAiReport);

        let top_bar = container(
            row![
                brand_emblem,
                text("QuickDICOM").size(14).color(FG_PRIMARY),
                text("Clinical 3D Studio").size(11.2).color(FG_MUTED),
                text("|").size(12).color(Color::from_rgb8(55, 62, 74)),
                icon_pill_btn("打开病例", Msg::PickFolder(false), false),
                icon_pill_btn("+ 追加", Msg::PickFolder(true), false),
                icon_pill_btn("演示 CT", Msg::LoadDemo, false),
                text("|").size(12).color(Color::from_rgb8(55, 62, 74)),
                icon_pill_btn("临床三栏", Msg::SetThreeColumnMode(true), self.three_column_mode),
                icon_pill_btn("2×2 四联", Msg::SetThreeColumnMode(false), !self.three_column_mode),
                space::horizontal(),
                icon_pill_btn("Word 报告", Msg::ExportDocxReport, false),
                icon_pill_btn("Excel", Msg::ExportXlsxReport, false),
                icon_pill_btn("PPT", Msg::ExportPptxReport, false),
                icon_pill_btn("⚙ 模型", Msg::ToggleModelSettings, self.show_model_settings),
                report_btn,
            ]
            .spacing(6)
            .align_y(Alignment::Center),
        )
        .width(Length::Fill)
        .padding([7, 12])
        .style(|_| container::Style {
            background: Some(Background::Color(BG_RAIL)),
            border: Border {
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
                width: 1.0,
                radius: 0.0.into(),
            },
            ..Default::default()
        });

        // Study Tabs + Live Telemetry Strip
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
                        button(
                            text(format!("{title} ({}序列)", study.series.len()))
                                .size(10.6)
                                .color(if is_active {
                                    Color::from_rgb8(9, 16, 14)
                                } else {
                                    FG_PRIMARY
                                })
                        )
                        .padding([2, 7])
                        .style(move |_, _| button::Style {
                            background: None,
                            text_color: if is_active {
                                Color::from_rgb8(9, 16, 14)
                            } else {
                                FG_PRIMARY
                            },
                            ..Default::default()
                        })
                        .on_press(Msg::SwitchStudy(uid_s)),
                        button(text("×").size(11).color(if is_active {
                            Color::from_rgb8(9, 16, 14)
                        } else {
                            FG_MUTED
                        }))
                        .padding([1, 5])
                        .style(|_, _| button::Style {
                            background: None,
                            text_color: FG_MUTED,
                            ..Default::default()
                        })
                        .on_press(Msg::CloseStudy(uid_c)),
                    ]
                    .spacing(2)
                    .align_y(Alignment::Center),
                )
                .padding([2, 4])
                .style(move |_| container::Style {
                    background: Some(Background::Color(if is_active { EMERALD } else { BG_CARD })),
                    border: Border {
                        radius: 6.0.into(),
                        ..Default::default()
                    },
                    ..Default::default()
                }),
            );
        }
        tabs = tabs
            .push(space::horizontal())
            .push(text(&self.status).size(10.6).color(FG_MUTED));
        let tab_strip = container(tabs)
            .width(Length::Fill)
            .padding([4, 12])
            .style(|_| container::Style {
                background: Some(Background::Color(BG_CANVAS)),
                ..Default::default()
            });

        let active_study = self
            .snapshot
            .studies
            .iter()
            .find(|s| Some(s.study_uid.as_str()) == self.snapshot.active_study_uid.as_deref())
            .or_else(|| self.snapshot.studies.first())
            .map(|s| {
                if !s.study_description.trim().is_empty() {
                    s.study_description.as_str()
                } else if !s.patient_id.trim().is_empty() {
                    s.patient_id.as_str()
                } else {
                    s.study_uid.as_str()
                }
            });

        let ai_ui = self.build_ai_ui_state(active_study);

        let right_resizer =
            view_right_drawer_resizer(self.resizing_right_drawer, self.hovered_right_resizer);

        let body_region = self
            .last_analysis
            .as_ref()
            .map(|a| a.body_region)
            .unwrap_or(BodyRegion::Thorax);
        let anatomy_parts = self
            .last_analysis
            .as_ref()
            .map(|a| a.parts.as_slice())
            .unwrap_or(&[]);

        let right_drawer = view_right_inspector_drawer(
            self.inspector_tab,
            self.right_drawer_width,
            &self.nodules,
            self.selected_nodule,
            self.nodule_zoom_handle.as_ref(),
            self.params_3d.layers,
            self.params_3d.solo_layer,
            self.params_3d.solo_part,
            body_region,
            anatomy_parts,
            &self.params_3d.part_scales,
            &self.expanded_layer_groups,
            &self.sidecar_model_summary,
            self.params_3d.palette,
            &self.volume_dims_label,
            ai_ui,
        );

        let main_stage: Element<'_, Msg> = if self.three_column_mode {
            row![
                self.view_left_mpr_strip(),
                self.view_3d_stage(),
                right_resizer,
                right_drawer,
            ]
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
        } else {
            row![
                column![
                    row![
                        self.view_2d_cell(0, "横断面 · AXIAL"),
                        self.view_2d_cell(1, "冠状面 · CORONAL")
                    ]
                    .spacing(6)
                    .height(Length::Fill),
                    row![
                        self.view_2d_cell(2, "矢状面 · SAGITTAL"),
                        self.view_3d_stage()
                    ]
                    .spacing(6)
                    .height(Length::Fill),
                ]
                .spacing(6)
                .padding(6)
                .width(Length::Fill)
                .height(Length::Fill),
                right_resizer,
                right_drawer,
            ]
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
        };

        let main_layout = column![top_bar, tab_strip, main_stage]
            .width(Length::Fill)
            .height(Length::Fill);

        if self.show_model_settings {
            let modal_state = self.build_ai_ui_state(active_study);
            stack![main_layout, view_model_settings_modal(modal_state)]
                .width(Length::Fill)
                .height(Length::Fill)
                .into()
        } else {
            main_layout.into()
        }
    }
    fn subscription(&self) -> iced::Subscription<Msg> {
        let mut subs = vec![iced::event::listen_with(|event, _status, _id| match event {
            Event::Window(window::Event::Resized(size)) => Some(Msg::WindowResized(size.width)),
            _ => None,
        })];
        if self.resizing_right_drawer {
            subs.push(iced::event::listen_with(|event, _status, _id| match event {
                Event::Mouse(mouse::Event::CursorMoved { position }) => {
                    Some(Msg::RightDrawerDragMove(position.x))
                }
                Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left))
                | Event::Window(window::Event::Unfocused) => Some(Msg::EndRightDrawerResize),
                _ => None,
            }));
        }
        if self.breath_anim
            || self.auto_spin
            || self.params_3d.visual_mode == VolumeVisualMode::Nebula
        {
            subs.push(
                iced::time::every(std::time::Duration::from_millis(33)).map(|_| Msg::AnimTick),
            );
        }
        iced::Subscription::batch(subs)
    }
}

#[cfg(target_os = "windows")]
pub(crate) const PLATFORM_UI_FONT: iced::Font = iced::Font::with_name("Microsoft YaHei UI");
#[cfg(target_os = "macos")]
pub(crate) const PLATFORM_UI_FONT: iced::Font = iced::Font::with_name("PingFang SC");
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
pub(crate) const PLATFORM_UI_FONT: iced::Font = iced::Font::DEFAULT;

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
    .subscription(ViewerApp::subscription)
    .title("QuickDICOM — Clinical 3D Studio (WGPU 4× MSAA + Mini QuickAgent)")
    .default_font(PLATFORM_UI_FONT)
    .theme(Theme::Dark)
    .run()
    .map_err(|e| anyhow!("iced viewer failed: {e}"))
}

/// Render zero-window offscreen WGPU screenshots of the real Iced Clinical Studio UI
/// (`findings`, `layers`, `assistant` Mini QuickAgent mode, and `settings` modal).
pub fn capture_headless_ui_screenshot(
    input: Option<&str>,
    tab: &str,
    out_path: &Path,
    width: u32,
    height: u32,
) -> Result<()> {
    use iced::advanced::renderer::Headless as _;
    use iced::{Font, Pixels, Size};
    use iced_runtime::user_interface::{self, UserInterface};
    use qa_mini_agent::ToolTrace;

    let mut app = ViewerApp::boot(input)?;
    // Frame the 3D thorax cleanly inside the center stage
    app.params_3d.camera.yaw_deg = -7.0;
    app.params_3d.camera.pitch_deg = 5.0;
    app.params_3d.camera.distance = 1.66;

    match tab.trim().to_ascii_lowercase().as_str() {
        "layers" => {
            app.inspector_tab = InspectorTab::Layers;
        }
        "solo_lung" => {
            app.inspector_tab = InspectorTab::Layers;
            app.params_3d.solo_layer = Some(0);
            app.params_3d.layers.opacity[0] = 1.0;
            app.expanded_layer_groups.insert(0);
        }
        "solo_bone" => {
            app.inspector_tab = InspectorTab::Layers;
            app.params_3d.solo_layer = Some(4);
            app.params_3d.layers.opacity[4] = 1.0;
            app.expanded_layer_groups.insert(4);
        }
        "realistic_atlas" => {
            app.inspector_tab = InspectorTab::Layers;
            app.params_3d.visual_mode = VolumeVisualMode::Realistic;
            app.params_3d.light_backdrop = true;
            app.params_3d.layers.visible = [true, false, true, false, false, false];
            app.params_3d.layers.opacity = [1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
            app.show_callouts = false;
            app.show_3d_crosshair = false;
            app.params_3d.camera.yaw_deg = -3.0;
            app.params_3d.camera.pitch_deg = 2.0;
            app.params_3d.camera.distance = 1.38;
        }
        "realistic_dark" => {
            app.inspector_tab = InspectorTab::Layers;
            app.params_3d.visual_mode = VolumeVisualMode::Realistic;
            app.params_3d.light_backdrop = false;
            app.params_3d.layers.visible = [true, false, true, false, false, false];
            app.params_3d.layers.opacity = [1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
            app.show_callouts = false;
            app.show_3d_crosshair = false;
            app.params_3d.camera.yaw_deg = -3.0;
            app.params_3d.camera.pitch_deg = 2.0;
            app.params_3d.camera.distance = 1.38;
        }
        "nebula" => {
            app.inspector_tab = InspectorTab::Findings;
            app.params_3d.visual_mode = VolumeVisualMode::Nebula;
            app.params_3d.anim_time = 0.4;
        }
        "assistant" | "agent" | "ai" | "history" => {
            let show_history = tab.trim().eq_ignore_ascii_case("history");
            app.inspector_tab = InspectorTab::Assistant;
            app.right_drawer_width = 430.0;
            app.ai_sessions = ChatSessionStore::default();
            let study_lbl = app.active_study_label();

            // Seed a prior historical session so History count & switcher look authentic
            let old_id = app.ai_sessions.start_new_session(Some("Thorax HRCT Demo".into()));
            app.ai_sessions.push_message(
                ChatMessage {
                    role: ChatRole::User,
                    content: "切到肺窗并导出骨骼 STL 模型".into(),
                    reasoning: None,
                    tools: Vec::new(),
                    attachments: Vec::new(),
                    elapsed_ms: None,
                },
                Some("Thorax HRCT Demo"),
            );
            app.ai_sessions.push_message(
                ChatMessage {
                    role: ChatRole::Assistant,
                    content: "已切换至 **肺窗** (`W 1500 / L -600`) 并导出 `quickdicom_bone.stl`。".into(),
                    reasoning: None,
                    tools: Vec::new(),
                    attachments: Vec::new(),
                    elapsed_ms: Some(1180),
                },
                Some("Thorax HRCT Demo"),
            );
            app.ai_sessions.toggle_pin(&old_id);

            // Seed active rich-Markdown clinical conversation
            app.ai_sessions.start_new_session(study_lbl.clone());
            let n0_desc = app
                .nodules
                .first()
                .map(|n| {
                    format!(
                        "`{}`（{}，等效直径 **{:.1} mm**，体积 `{:.1} mm³`，均值 `{:.0} HU`）",
                        n.id, n.lobe, n.diameter_mm, n.volume_mm3, n.mean_hu
                    )
                })
                .unwrap_or_else(|| "当前序列肺部结构".to_string());
            app.ai_sessions.push_message(
                ChatMessage {
                    role: ChatRole::User,
                    content: "去 /data 目录找到 0068 病例自动打开，对照我传的去年 CT 报告对比最大结节".to_string(),
                    reasoning: None,
                    tools: Vec::new(),
                    attachments: vec!["[文] 2025_年度体检CT报告.docx".to_string()],
                    elapsed_ms: None,
                },
                study_lbl.as_deref(),
            );
            app.ai_sessions.push_message(
                ChatMessage {
                    role: ChatRole::Assistant,
                    content: format!(
                        "### 1. 病灶定位与核心指标\n\
                        已自动加载 `LIDC-IDRI-0068`（261 层薄层 CT），十字准星已锁定 {n0_desc}。\n\n\
                        | 病灶 | 肺叶位置 | 直径 | 密度特征 |\n\
                        | --- | --- | --- | --- |\n\
                        | `N01` | **左肺上叶** | **9.3 mm** | 实性 (`-41 HU`) |\n\
                        | `N02` | 右肺中叶 | 7.8 mm | 实性 (`-40 HU`) |\n\n\
                        ---\n\n\
                        ### 2. 与既往 Word 报告对照\n\
                        - **变化趋势**：去年体检报告记录约 `8.9 mm`，本次实测 **9.3 mm**（变化 `+0.4 mm`，边界清晰）。\n\
                        - **全肺检出**：共检出 **{} 处** 候选结节，双肺血管树走形自然。\n\n\
                        > 仅作辅助影像量化参考，最终临床诊断与随访策略请以主治医师为准。",
                        app.nodules.len()
                    ),
                    reasoning: Some("先读取 Word 报告中的既往直径记录，再调用 dicom_probe_hu 核对当前 3D 体积与均值 HU。".into()),
                    tools: vec![
                        ToolTrace {
                            name: "dicom_browse_folder".into(),
                            args_preview: "path=\"/data\", query=\"0068\"".into(),
                            result_preview: "found lidc-idri-0068/ct (261 dcm)".into(),
                            ok: true,
                        },
                        ToolTrace {
                            name: "dicom_open".into(),
                            args_preview: "path=\"/data/lidc-idri-0068/ct\"".into(),
                            result_preview: "512x512x261 CT loaded".into(),
                            ok: true,
                        },
                        ToolTrace {
                            name: "dicom_probe_hu".into(),
                            args_preview: "focus=N01".into(),
                            result_preview: "mean -41 HU, max 34 HU".into(),
                            ok: true,
                        },
                    ],
                    attachments: Vec::new(),
                    elapsed_ms: Some(2350),
                },
                study_lbl.as_deref(),
            );
            app.ai_sessions_open = show_history;
        }
        "settings" | "model" => {
            app.inspector_tab = InspectorTab::Assistant;
            app.show_model_settings = true;
        }
        _ => {
            app.inspector_tab = InspectorTab::Findings;
        }
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| anyhow!("tokio runtime error: {e}"))?;

    rt.block_on(async move {
        let mut renderer = iced::Renderer::new(Font::DEFAULT, Pixels(14.0), Some("wgpu"))
            .await
            .ok_or_else(|| anyhow!("failed to initialize headless iced wgpu renderer"))?;

        let size = Size::new(width as f32, height as f32);
        let scale = 1.0f32;
        let cursor = mouse::Cursor::Unavailable;
        let mut clipboard = iced_runtime::core::clipboard::Null;
        let theme = Theme::Dark;
        let mut cache = user_interface::Cache::new();

        // Two passes ensure image handles & WGPU mesh shader primitives upload cleanly
        for pass in 0..2 {
            let mut ui = UserInterface::build(app.view(), size, cache, &mut renderer);
            let mut ignored = Vec::new();
            let _ = ui.update(&[], cursor, &mut renderer, &mut clipboard, &mut ignored);
            ui.draw(
                &mut renderer,
                &theme,
                &iced::advanced::renderer::Style {
                    text_color: FG_PRIMARY,
                },
                cursor,
            );
            cache = ui.into_cache();
            if pass == 0 {
                let _ = renderer.screenshot(Size::new(64, 64), scale, BG_CANVAS);
            }
        }

        let rgba = renderer.screenshot(Size::new(width, height), scale, BG_CANVAS);
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let img = ::image::RgbaImage::from_raw(width, height, rgba)
            .ok_or_else(|| anyhow!("screenshot buffer size mismatch"))?;
        img.save(out_path)?;
        Ok(())
    })
}
