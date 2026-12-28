//! Real-time WGPU 3D medical volume viewport widget reusing `qa_3d_iced::OrientationCube`
//! (`CubeLabels::ANATOMICAL`: A/P/L/R/S/I) and `qa_3d_iced::ProgressiveRefineState`.

use std::sync::Arc;
use std::time::Duration;

use iced::mouse;
use iced::wgpu;
use iced::widget::canvas::{self, Action as CanvasAction, Canvas, Event as CanvasEvent, Frame, Geometry};
use iced::widget::shader::{self, Action as ShaderAction, Pipeline, Primitive, Viewport};
use iced::widget::stack;
use iced::{Element, Event, Length, Point, Rectangle, Renderer, Theme};
use qa_3d_core::{Camera3D, StandardView};
use qa_3d_iced::{CubeLabels, OrientationCube, ProgressiveRefineState, ViewportDragKind};
use qa_med_core::volume3d::Volume3d;
use qa_med_renderer::{MedicalVolumePipeline, VolumeRenderParams};

/// Interactive events emitted by the reusable 3D medical volume viewport.
#[derive(Debug, Clone)]
pub enum VolumeViewportEvent {
    Orbit { dx: f32, dy: f32 },
    Pan { dx: f32, dy: f32 },
    Zoom { delta: f32 },
    SnapAnatomicalView(StandardView),
}

pub struct MedicalVolumeGpuPipeline(MedicalVolumePipeline);

impl Pipeline for MedicalVolumeGpuPipeline {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        Self(MedicalVolumePipeline::new(device, queue, format))
    }
}

#[derive(Debug)]
pub struct MedicalVolumePrimitive {
    volume: Arc<Volume3d>,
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
        _viewport: &Viewport,
    ) {
        let aspect = (bounds.width / bounds.height.max(1.0)).max(0.1);
        pipeline.0.ensure_volume(device, queue, &self.volume, self.volume_key);
        pipeline.0.update_params(queue, &self.params, aspect);
    }

    fn render(
        &self,
        pipeline: &Self::Pipeline,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        clip_bounds: &Rectangle<u32>,
    ) {
        pipeline.0.render(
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
            volume_key: self.volume_key,
            params,
        }
    }
}

#[derive(Default)]
struct OverlayState {
    drag: Option<ViewportDragKind>,
    last_pos: Option<Point>,
    hovered_face: Option<StandardView>,
}

struct AnatomicalOverlay<F> {
    camera: Camera3D,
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
        let cube = OrientationCube::new(self.camera)
            .with_labels(CubeLabels::ANATOMICAL)
            .with_bottom_offset(18.0);

        match event {
            CanvasEvent::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) => {
                let pos = cursor.position_in(bounds)?;
                if let Some(view) = cube.hit(bounds, pos) {
                    return Some(
                        CanvasAction::publish((self.on_event)(
                            VolumeViewportEvent::SnapAnatomicalView(view),
                        ))
                        .and_capture(),
                    );
                }
                state.drag = Some(ViewportDragKind::Orbit);
                state.last_pos = Some(pos);
                Some(CanvasAction::capture())
            }
            CanvasEvent::Mouse(mouse::Event::ButtonPressed(
                mouse::Button::Right | mouse::Button::Middle,
            )) => {
                let pos = cursor.position_in(bounds)?;
                state.drag = Some(ViewportDragKind::Pan);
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
                    .and_then(|pos| cube.hit(bounds, pos));
                if hovered != state.hovered_face {
                    state.hovered_face = hovered;
                    return Some(CanvasAction::request_redraw());
                }
                None
            }
            CanvasEvent::Mouse(mouse::Event::ButtonReleased(_)) => {
                if state.drag.take().is_some() {
                    state.last_pos = None;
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
        let cube = OrientationCube::new(self.camera)
            .with_labels(CubeLabels::ANATOMICAL)
            .with_bottom_offset(18.0);
        cube.draw(
            &mut frame,
            Rectangle::with_size(bounds.size()),
            state.hovered_face,
        );
        vec![frame.into_geometry()]
    }
}

/// Configuration wrapper for embedding a real-time WGPU 3D DICOM volume viewport in any Iced app.
pub struct VolumeViewportWidget {
    pub volume: Arc<Volume3d>,
    pub volume_key: u64,
    pub params: VolumeRenderParams,
    pub signature: u64,
}

/// Render a real-time WGPU 3D medical volume viewport layered with the shared `qa-3d-iced`
/// Anatomical Orientation Cube (`A / P / L / R / S / I`) and Studio3D-consistent camera controls.
pub fn volume_3d_view<'a, M: 'static>(
    cfg: VolumeViewportWidget,
    on_event: impl Fn(VolumeViewportEvent) -> M + 'a,
) -> Element<'a, M> {
    let camera = cfg.params.camera;
    let shader_layer = iced::widget::shader(MedicalVolumeShaderProgram {
        volume: cfg.volume,
        volume_key: cfg.volume_key,
        params: cfg.params,
        signature: cfg.signature,
        _marker: std::marker::PhantomData,
    })
    .width(Length::Fill)
    .height(Length::Fill);

    let overlay_layer = Canvas::new(AnatomicalOverlay { camera, on_event })
        .width(Length::Fill)
        .height(Length::Fill);

    stack![shader_layer, overlay_layer]
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
}
