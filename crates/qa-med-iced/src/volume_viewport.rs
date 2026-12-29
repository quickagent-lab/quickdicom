//! Real-time WGPU 3D medical volume viewport widget reusing `qa_3d_iced::OrientationCube`
//! (`CubeLabels::ANATOMICAL`: A/P/L/R/S/I), `ProgressiveRefineState`, and interactive
//! 3D screen-space Nodule Callout Pins (`N01 .. N05`).

use std::sync::Arc;
use std::time::Duration;

use iced::mouse;
use iced::wgpu;
use iced::widget::canvas::{
    self, Action as CanvasAction, Canvas, Event as CanvasEvent, Frame, Geometry, Path, Stroke, Text,
};
use iced::widget::shader::{self, Action as ShaderAction, Pipeline, Primitive, Viewport};
use iced::widget::stack;
use iced::{Color, Element, Event, Length, Point, Rectangle, Renderer, Size, Theme};
use qa_3d_core::{Camera3D, StandardView, Vec3};
use qa_3d_iced::{CubeLabels, OrientationCube, ProgressiveRefineState, ViewportDragKind};
use qa_med_core::anatomy::{DetectedNodule, analyze_thorax_anatomy};
use qa_med_core::anatomy_mesh::{AnatomyMeshSet, extract_anatomy_meshes};
use qa_med_core::volume3d::Volume3d;
use qa_med_renderer::{
    AnatomyColorPalette, MedicalMeshPipeline, VolumeRenderParams, layout_nodule_callouts,
};

/// Interactive events emitted by the reusable 3D medical volume viewport.
#[derive(Debug, Clone)]
pub enum VolumeViewportEvent {
    Orbit { dx: f32, dy: f32 },
    Pan { dx: f32, dy: f32 },
    Zoom { delta: f32 },
    SnapAnatomicalView(StandardView),
    SelectNodule(usize),
    PickSurface { ray_origin: [f32; 3], ray_dir: [f32; 3] },
}

pub struct MedicalVolumeGpuPipeline {
    mesh_pipeline: MedicalMeshPipeline,
    cached_key: u64,
    cached_meshes: Option<Arc<AnatomyMeshSet>>,
}

impl Pipeline for MedicalVolumeGpuPipeline {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        Self {
            mesh_pipeline: MedicalMeshPipeline::new(device, queue, format),
            cached_key: 0,
            cached_meshes: None,
        }
    }
}

#[derive(Debug)]
pub struct MedicalVolumePrimitive {
    volume: Arc<Volume3d>,
    meshes: Option<Arc<AnatomyMeshSet>>,
    volume_key: u64,
    params: VolumeRenderParams,
}

impl Primitive for MedicalVolumePrimitive {
    type Pipeline = MedicalVolumeGpuPipeline;

    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        let scale = viewport.scale_factor().max(1.0);
        // Interactive drag renders at 0.58x internal resolution (~3x faster on software/integrated GPUs),
        // then snaps cleanly back to full 1.0x native 4x MSAA 160ms after releasing the mouse!
        let quality = if self.params.refined { 1.0 } else { 0.58 };
        let phys_w = (bounds.width * scale * quality).round().max(16.0) as u32;
        let phys_h = (bounds.height * scale * quality).round().max(16.0) as u32;
        let aspect = (bounds.width / bounds.height.max(1.0)).max(0.1);

        if let Some(ref m) = self.meshes {
            pipeline.mesh_pipeline.ensure_meshes(device, m, self.volume_key);
        } else {
            if pipeline.cached_key != self.volume_key || pipeline.cached_meshes.is_none() {
                let analysis = analyze_thorax_anatomy(&self.volume);
                let built = Arc::new(extract_anatomy_meshes(&self.volume, &analysis));
                pipeline.cached_meshes = Some(built);
                pipeline.cached_key = self.volume_key;
            }
            if let Some(ref m) = pipeline.cached_meshes {
                pipeline.mesh_pipeline.ensure_meshes(device, m, self.volume_key);
            }
        }

        pipeline.mesh_pipeline.ensure_targets(device, phys_w, phys_h);
        if self.params.show_slice_planes {
            pipeline.mesh_pipeline.ensure_slice_texture(
                device,
                queue,
                &self.volume,
                self.volume_key,
                self.params.slice_axis,
                self.params.slice_norm,
            );
        }
        pipeline
            .mesh_pipeline
            .update_params(queue, &self.params, aspect);
    }

    fn render(
        &self,
        pipeline: &Self::Pipeline,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        clip_bounds: &Rectangle<u32>,
    ) {
        pipeline.mesh_pipeline.render_to_target(
            encoder,
            target,
            clip_bounds.x,
            clip_bounds.y,
            clip_bounds.width,
            clip_bounds.height,
        );
    }
}

struct MedicalVolumeShaderProgram<M> {
    volume: Arc<Volume3d>,
    meshes: Option<Arc<AnatomyMeshSet>>,
    volume_key: u64,
    params: VolumeRenderParams,
    signature: u64,
    _marker: std::marker::PhantomData<M>,
}

impl<M: 'static> shader::Program<M> for MedicalVolumeShaderProgram<M> {
    type State = ProgressiveRefineState;
    type Primitive = MedicalVolumePrimitive;

    fn update(
        &self,
        state: &mut Self::State,
        event: &Event,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Option<ShaderAction<M>> {
        if let Event::Window(iced::window::Event::RedrawRequested(now)) = event {
            return match state.on_redraw(
                *now,
                self.signature,
                bounds.width,
                bounds.height,
                1,
                Duration::from_millis(160),
            ) {
                Some(Some(deadline)) => Some(ShaderAction::request_redraw_at(deadline)),
                Some(None) => Some(ShaderAction::request_redraw()),
                None => None,
            };
        }
        None
    }

    fn draw(
        &self,
        state: &Self::State,
        _cursor: mouse::Cursor,
        _bounds: Rectangle,
    ) -> Self::Primitive {
        let mut params = self.params;
        params.refined = state.should_refine(self.signature);
        MedicalVolumePrimitive {
            volume: Arc::clone(&self.volume),
            meshes: self.meshes.as_ref().map(Arc::clone),
            volume_key: self.volume_key,
            params,
        }
    }
}

#[derive(Default)]
struct OverlayState {
    drag: Option<ViewportDragKind>,
    press_pos: Option<Point>,
    last_pos: Option<Point>,
    hovered_face: Option<StandardView>,
}

struct AnatomicalOverlay<F> {
    camera: Camera3D,
    palette: AnatomyColorPalette,
    nodules: Arc<Vec<DetectedNodule>>,
    selected_nodule: Option<usize>,
    show_callouts: bool,
    crosshair_world: Option<[f32; 3]>,
    crosshair_hu: Option<f32>,
    explode_factor: f32,
    volume_max_mm: f32,
    on_event: F,
}

impl<M, F> canvas::Program<M> for AnatomicalOverlay<F>
where
    F: Fn(VolumeViewportEvent) -> M,
{
    type State = OverlayState;

    fn update(
        &self,
        state: &mut Self::State,
        event: &CanvasEvent,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Option<CanvasAction<M>> {
        let local_rect = Rectangle::with_size(bounds.size());
        let cube = OrientationCube::new(self.camera)
            .with_labels(CubeLabels::ANATOMICAL)
            .with_bottom_offset(18.0);

        match event {
            CanvasEvent::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) => {
                let pos = cursor.position_in(bounds)?;
                if let Some(view) = cube.hit(local_rect, pos) {
                    return Some(
                        CanvasAction::publish((self.on_event)(
                            VolumeViewportEvent::SnapAnatomicalView(view),
                        ))
                        .and_capture(),
                    );
                }
                if self.show_callouts && !self.nodules.is_empty() {
                    let callouts = layout_nodule_callouts(
                        &self.camera,
                        &self.nodules,
                        self.explode_factor,
                        bounds.width,
                        bounds.height,
                    );
                    for c in &callouts {
                        let rect = Rectangle::new(
                            Point::new(c.label_px[0], c.label_px[1]),
                            Size::new(118.0, 24.0),
                        );
                        let near_anchor = pos.distance(Point::new(c.anchor_px[0], c.anchor_px[1])) < 14.0;
                        if rect.contains(pos) || near_anchor {
                            return Some(
                                CanvasAction::publish((self.on_event)(
                                    VolumeViewportEvent::SelectNodule(c.index),
                                ))
                                .and_capture(),
                            );
                        }
                    }
                }
                state.drag = Some(ViewportDragKind::Orbit);
                state.press_pos = Some(pos);
                state.last_pos = Some(pos);
                Some(CanvasAction::capture())
            }
            CanvasEvent::Mouse(mouse::Event::ButtonPressed(
                mouse::Button::Right | mouse::Button::Middle,
            )) => {
                let pos = cursor.position_in(bounds)?;
                state.drag = Some(ViewportDragKind::Pan);
                state.press_pos = None;
                state.last_pos = Some(pos);
                Some(CanvasAction::capture())
            }
            CanvasEvent::Mouse(mouse::Event::CursorMoved { .. }) => {
                if let Some(kind) = state.drag {
                    let pos = cursor.position_in(bounds)?;
                    let prev = state.last_pos.replace(pos)?;
                    let dx = pos.x - prev.x;
                    let dy = pos.y - prev.y;
                    let ev = match kind {
                        ViewportDragKind::Orbit => VolumeViewportEvent::Orbit { dx, dy },
                        ViewportDragKind::Pan => VolumeViewportEvent::Pan { dx, dy },
                        _ => return None,
                    };
                    return Some(CanvasAction::publish((self.on_event)(ev)).and_capture());
                }
                let hovered = cursor
                    .position_in(bounds)
                    .and_then(|pos| cube.hit(local_rect, pos));
                if hovered != state.hovered_face {
                    state.hovered_face = hovered;
                    return Some(CanvasAction::request_redraw());
                }
                None
            }
            CanvasEvent::Mouse(mouse::Event::ButtonReleased(btn)) => {
                let was_drag = state.drag.take();
                let press = state.press_pos.take();
                let last = state.last_pos.take();
                if was_drag == Some(ViewportDragKind::Orbit)
                    && *btn == mouse::Button::Left
                    && let (Some(p0), Some(p1)) = (press, last)
                    && p0.distance(p1) < 4.5
                {
                    // Clean single-click on 3D anatomy -> unproject ray for 3D -> 2D localization!
                    let aspect = (bounds.width / bounds.height.max(1.0)).max(0.1);
                    let inv_vp = self.camera.view_proj(aspect).inverse();
                    let ndc_x = (p1.x / bounds.width.max(1.0)) * 2.0 - 1.0;
                    let ndc_y = 1.0 - (p1.y / bounds.height.max(1.0)) * 2.0;
                    let near_h = inv_vp * Vec3::new(ndc_x, ndc_y, 0.0).extend(1.0);
                    let far_h = inv_vp * Vec3::new(ndc_x, ndc_y, 1.0).extend(1.0);
                    if near_h.w.abs() > 1e-6 && far_h.w.abs() > 1e-6 {
                        let p_near = near_h.truncate() / near_h.w;
                        let p_far = far_h.truncate() / far_h.w;
                        let dir = (p_far - p_near).normalize_or_zero();
                        return Some(
                            CanvasAction::publish((self.on_event)(
                                VolumeViewportEvent::PickSurface {
                                    ray_origin: p_near.to_array(),
                                    ray_dir: dir.to_array(),
                                },
                            ))
                            .and_capture(),
                        );
                    }
                }
                if was_drag.is_some() {
                    return Some(CanvasAction::capture());
                }
                None
            }
            CanvasEvent::Mouse(mouse::Event::WheelScrolled { delta }) => {
                let _ = cursor.position_in(bounds)?;
                let lines = match delta {
                    mouse::ScrollDelta::Lines { y, .. } => *y,
                    mouse::ScrollDelta::Pixels { y, .. } => *y / 48.0,
                };
                if lines.abs() > 0.001 {
                    return Some(
                        CanvasAction::publish((self.on_event)(VolumeViewportEvent::Zoom {
                            delta: lines,
                        }))
                        .and_capture(),
                    );
                }
                None
            }
            _ => None,
        }
    }

    fn draw(
        &self,
        state: &Self::State,
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());

        // 1. 3D Nodule Callout Pins (left/right aligned medical atlas callouts)
        if self.show_callouts && !self.nodules.is_empty() && bounds.width > 260.0 {
            let callouts = layout_nodule_callouts(
                &self.camera,
                &self.nodules,
                self.explode_factor,
                bounds.width,
                bounds.height,
            );
            let ([pr, pg, pb], [hr, hg, hb]) = self.palette.callout_accent();
            for c in &callouts {
                let is_sel = self.selected_nodule == Some(c.index);
                let line_col = if is_sel {
                    Color::from_rgb8(hr, hg, hb)
                } else {
                    Color::from_rgba8(pr, pg, pb, 0.85)
                };
                let box_bg = if is_sel {
                    Color::from_rgba8(pr, pg, pb, 0.94)
                } else {
                    Color::from_rgba8(18, 21, 27, 0.88)
                };
                let text_col = if is_sel {
                    Color::from_rgb8(10, 14, 18)
                } else {
                    Color::from_rgb8(241, 245, 249)
                };

                let anchor = Point::new(c.anchor_px[0], c.anchor_px[1]);
                let elbow = Point::new(c.elbow_px[0], c.elbow_px[1]);
                let attach = Point::new(
                    if c.on_right { c.label_px[0] } else { c.label_px[0] + 118.0 },
                    c.label_px[1] + 12.0,
                );

                let leader = Path::new(|b| {
                    b.move_to(anchor);
                    b.line_to(elbow);
                    b.line_to(attach);
                });
                frame.stroke(
                    &leader,
                    Stroke::default()
                        .with_color(line_col)
                        .with_width(if is_sel { 1.8 } else { 1.1 }),
                );
                frame.fill(
                    &Path::circle(anchor, if is_sel { 6.5 } else { 4.5 }),
                    Color::from_rgba8(pr, pg, pb, 0.36),
                );
                frame.fill(
                    &Path::circle(anchor, if is_sel { 3.5 } else { 2.6 }),
                    Color::from_rgb8(hr, hg, hb),
                );

                let box_tl = Point::new(c.label_px[0], c.label_px[1]);
                let box_sz = Size::new(118.0, 24.0);
                let pill = Path::rounded_rectangle(box_tl, box_sz, 5.0.into());
                frame.fill(&pill, box_bg);
                frame.stroke(
                    &pill,
                    Stroke::default()
                        .with_color(line_col)
                        .with_width(if is_sel { 1.5 } else { 1.0 }),
                );
                frame.fill_text(Text {
                    content: format!("{}  {:.1} mm", c.id, c.diameter_mm),
                    position: Point::new(box_tl.x + 59.0, box_tl.y + 12.0),
                    color: text_col,
                    size: iced::Pixels(11.0),
                    align_x: iced::alignment::Horizontal::Center.into(),
                    align_y: iced::alignment::Vertical::Center,
                    ..Text::default()
                });
            }
        }

        // 2. Synchronized 3D MPR Crosshair Beacon (live-synced when clicking/dragging left MPR slices!)
        if let Some(cw) = self.crosshair_world {
            let aspect = (bounds.width / bounds.height.max(1.0)).max(0.1);
            let vp = self.camera.view_proj(aspect);
            let proj = |p: Vec3| -> Option<Point> {
                let clip = vp * p.extend(1.0);
                if clip.w <= 1e-4 {
                    return None;
                }
                let ndc = clip.truncate() / clip.w;
                let sx = (ndc.x * 0.5 + 0.5) * bounds.width;
                let sy = (0.5 - ndc.y * 0.5) * bounds.height;
                Some(Point::new(sx, sy))
            };
            let center3 = Vec3::from_array(cw);
            if let Some(cp) = proj(center3)
                && cp.x >= 0.0
                && cp.x <= bounds.width
                && cp.y >= 0.0
                && cp.y <= bounds.height
            {
                let arm = 0.085f32;
                let axes = [
                    (Vec3::X * arm, Color::from_rgba8(56, 189, 248, 0.90)),  // L-R
                    (Vec3::Y * arm, Color::from_rgba8(16, 225, 152, 0.95)),  // S-I
                    (Vec3::Z * arm, Color::from_rgba8(244, 114, 182, 0.90)), // A-P
                ];
                for (delta, col) in axes {
                    if let (Some(a), Some(b)) = (proj(center3 - delta), proj(center3 + delta)) {
                        let seg = Path::line(a, b);
                        frame.stroke(&seg, Stroke::default().with_color(col).with_width(1.6));
                    }
                }
                // Concentric glowing emerald targeting rings
                frame.stroke(
                    &Path::circle(cp, 12.0),
                    Stroke::default()
                        .with_color(Color::from_rgba8(16, 225, 152, 0.72))
                        .with_width(1.3),
                );
                frame.fill(
                    &Path::circle(cp, 3.4),
                    Color::from_rgb8(167, 243, 208),
                );
                if let Some(hu) = self.crosshair_hu {
                    let pill_tl = Point::new((cp.x + 15.0).min(bounds.width - 94.0), (cp.y - 11.0).max(8.0));
                    let pill = Path::rounded_rectangle(pill_tl, Size::new(82.0, 20.0), 5.0.into());
                    frame.fill(&pill, Color::from_rgba8(12, 16, 22, 0.86));
                    frame.stroke(
                        &pill,
                        Stroke::default()
                            .with_color(Color::from_rgba8(16, 225, 152, 0.65))
                            .with_width(1.0),
                    );
                    frame.fill_text(Text {
                        content: format!("{:.0} HU", hu),
                        position: Point::new(pill_tl.x + 41.0, pill_tl.y + 10.0),
                        color: Color::from_rgb8(167, 243, 208),
                        size: iced::Pixels(10.5),
                        align_x: iced::alignment::Horizontal::Center.into(),
                        align_y: iced::alignment::Vertical::Center,
                        ..Text::default()
                    });
                }
            }
        }

        // 3. Shared Anatomical Orientation Cube (`A / P / L / R / S / I`)
        let cube = OrientationCube::new(self.camera)
            .with_labels(CubeLabels::ANATOMICAL)
            .with_bottom_offset(18.0);
        cube.draw(
            &mut frame,
            Rectangle::with_size(bounds.size()),
            state.hovered_face,
        );

        // 4. Dynamic Physical Millimeter Scale Bar (bottom-left) + Anatomical View Readout
        if bounds.width > 240.0 && bounds.height > 180.0 {
            let aspect = (bounds.width / bounds.height.max(1.0)).max(0.1);
            let vp = self.camera.view_proj(aspect);
            let right_dir = {
                let eye = self.camera.eye();
                let target = Vec3::from_array(self.camera.target);
                let fwd = (target - eye).normalize_or_zero();
                fwd.cross(Vec3::Y).normalize_or_zero()
            };
            let proj_x = |p: Vec3| -> Option<f32> {
                let c = vp * p.extend(1.0);
                (c.w.abs() > 1e-4).then(|| (c.x / c.w * 0.5 + 0.5) * bounds.width)
            };
            let center = Vec3::from_array(self.camera.target);
            if let (Some(x0), Some(x1)) = (proj_x(center), proj_x(center + right_dir * 0.1)) {
                let px_per_world = (x1 - x0).abs() * 10.0;
                let px_per_mm = px_per_world / self.volume_max_mm.max(50.0);
                if px_per_mm > 0.05 {
                    let candidates = [5.0f32, 10.0, 20.0, 50.0, 100.0];
                    let bar_mm = candidates
                        .into_iter()
                        .rfind(|&m| m * px_per_mm <= 110.0)
                        .unwrap_or(5.0);
                    let bar_px = (bar_mm * px_per_mm).clamp(24.0, 118.0);
                    let bx = 18.0f32;
                    let by = bounds.height - 20.0;
                    let bar_path = Path::new(|b| {
                        b.move_to(Point::new(bx, by - 5.0));
                        b.line_to(Point::new(bx, by));
                        b.line_to(Point::new(bx + bar_px, by));
                        b.line_to(Point::new(bx + bar_px, by - 5.0));
                    });
                    frame.stroke(
                        &bar_path,
                        Stroke::default()
                            .with_color(Color::from_rgba8(210, 224, 236, 0.82))
                            .with_width(1.3),
                    );
                    frame.fill_text(Text {
                        content: format!("{:.0} mm", bar_mm),
                        position: Point::new(bx + bar_px * 0.5, by - 12.0),
                        color: Color::from_rgba8(206, 220, 234, 0.88),
                        size: iced::Pixels(10.5),
                        align_x: iced::alignment::Horizontal::Center.into(),
                        align_y: iced::alignment::Vertical::Center,
                        ..Text::default()
                    });
                }
            }

            // Anatomical view direction + zoom % beside orientation cube
            let eye_dir = (self.camera.eye() - Vec3::from_array(self.camera.target)).normalize_or_zero();
            let dir_label = if eye_dir.z.abs() >= eye_dir.x.abs() && eye_dir.z.abs() >= eye_dir.y.abs() {
                if eye_dir.z >= 0.0 { "前视" } else { "后视" }
            } else if eye_dir.x.abs() >= eye_dir.y.abs() {
                if eye_dir.x >= 0.0 { "左侧视" } else { "右侧视" }
            } else if eye_dir.y >= 0.0 {
                "头侧视"
            } else {
                "足侧视"
            };
            let zoom_pct = ((1.72 / self.camera.distance.max(0.25)) * 100.0).round();
            frame.fill_text(Text {
                content: format!("{dir_label} · {zoom_pct:.0}%"),
                position: Point::new(bounds.width - 54.0, bounds.height - 9.0),
                color: Color::from_rgba8(152, 166, 184, 0.85),
                size: iced::Pixels(10.0),
                align_x: iced::alignment::Horizontal::Center.into(),
                align_y: iced::alignment::Vertical::Center,
                ..Text::default()
            });
        }

        vec![frame.into_geometry()]
    }
}

/// Configuration wrapper for embedding a real-time WGPU 4x MSAA 3D DICOM viewport in any Iced app.
pub struct VolumeViewportWidget {
    pub volume: Arc<Volume3d>,
    pub meshes: Option<Arc<AnatomyMeshSet>>,
    pub nodules: Arc<Vec<DetectedNodule>>,
    pub selected_nodule: Option<usize>,
    pub show_callouts: bool,
    pub crosshair_world: Option<[f32; 3]>,
    pub crosshair_hu: Option<f32>,
    pub volume_key: u64,
    pub params: VolumeRenderParams,
    pub signature: u64,
}

/// Render a real-time WGPU 4x MSAA 3D medical mesh viewport layered with interactive 3D Nodule Callouts
/// and the shared `qa-3d-iced` Anatomical Orientation Cube (`A / P / L / R / S / I`).
pub fn volume_3d_view<'a, M: 'static>(
    cfg: VolumeViewportWidget,
    on_event: impl Fn(VolumeViewportEvent) -> M + 'a,
) -> Element<'a, M> {
    let camera = cfg.params.camera;
    let palette = cfg.params.palette;
    let explode_factor = cfg.params.explode_factor;
    let ext = cfg.volume.extent_mm();
    let volume_max_mm = ext[0].max(ext[1]).max(ext[2]).max(50.0);
    let shader_layer = iced::widget::shader(MedicalVolumeShaderProgram {
        volume: cfg.volume,
        meshes: cfg.meshes,
        volume_key: cfg.volume_key,
        params: cfg.params,
        signature: cfg.signature,
        _marker: std::marker::PhantomData,
    })
    .width(Length::Fill)
    .height(Length::Fill);

    let overlay_layer = Canvas::new(AnatomicalOverlay {
        camera,
        palette,
        nodules: cfg.nodules,
        selected_nodule: cfg.selected_nodule,
        show_callouts: cfg.show_callouts,
        crosshair_world: cfg.crosshair_world,
        crosshair_hu: cfg.crosshair_hu,
        explode_factor,
        volume_max_mm,
        on_event,
    })
    .width(Length::Fill)
    .height(Length::Fill);

    stack![shader_layer, overlay_layer]
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
}
