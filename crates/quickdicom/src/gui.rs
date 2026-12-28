//! Standalone native Iced + WGPU 3D DICOM Workbench GUI (`quickdicom viewer`).
//! Reuses `qa-med-iced` + `qa-3d-iced` (Anatomical A/P/L/R/S/I OrientationCube & Studio3D camera controls).

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Result, anyhow};
use iced::widget::{button, column, container, row, slider, text};
use iced::{Alignment, Background, Border, Color, Element, Length, Theme};
use qa_3d_core::StandardView;
use qa_med_core::isosurface::{IsosurfaceOptions, IsosurfacePreset, export_volume_mesh};
use qa_med_core::model::Volume3dPreset;
use qa_med_core::volume3d::Volume3d;
use qa_med_core::workspace::MedicalWorkspace;
use qa_med_iced::{VolumeViewportEvent, VolumeViewportWidget, volume_3d_view};
use qa_med_renderer::VolumeRenderParams;

#[derive(Debug, Clone)]
enum Msg {
    Viewport(VolumeViewportEvent),
    SetPreset(Volume3dPreset),
    SetClip(f32),
    ToggleOrtho,
    ResetView,
    ExportStl,
}

struct ViewerApp {
    volume: Arc<Volume3d>,
    volume_key: u64,
    params: VolumeRenderParams,
    revision: u64,
    status: String,
}

impl ViewerApp {
    fn boot(input: Option<&str>) -> Result<Self> {
        let ws = MedicalWorkspace::new();
        let label = if let Some(path) = input {
            ws.open_path(std::path::Path::new(path))?;
            format!("Loaded: {path}")
        } else {
            let dir = std::env::temp_dir().join("quickdicom_viewer_demo");
            ws.load_demo_phantom(&dir)?;
            "Built-in Synthetic Chest CT Phantom (3D WGPU)".to_string()
        };
        let (volume_key, volume) = ws
            .volume_for_series(None)
            .ok_or_else(|| anyhow!("No 3D DICOM volume available"))?;
        Ok(Self {
            volume,
            volume_key,
            params: VolumeRenderParams::default(),
            revision: 1,
            status: label,
        })
    }

    fn update(&mut self, msg: Msg) {
        match msg {
            Msg::Viewport(ev) => match ev {
                VolumeViewportEvent::Orbit { dx, dy } => {
                    self.params.camera.orbit(dx, dy);
                }
                VolumeViewportEvent::Pan { dx, dy } => {
                    self.params.camera.pan(dx, dy);
                }
                VolumeViewportEvent::Zoom { delta } => {
                    self.params.camera.zoom(delta);
                }
                VolumeViewportEvent::SnapAnatomicalView(view) => {
                    self.params.camera.set_standard_view(view, Some(true));
                    self.status = format!("Snapped to Anatomical View: {view:?}");
                }
            },
            Msg::SetPreset(p) => {
                self.params.preset = p;
                self.status = format!("3D Transfer Preset: {p:?}");
            }
            Msg::SetClip(c) => {
                self.params.clip_depth = c;
            }
            Msg::ToggleOrtho => {
                self.params.camera.orthographic = !self.params.camera.orthographic;
            }
            Msg::ResetView => {
                self.params = VolumeRenderParams {
                    preset: self.params.preset,
                    ..VolumeRenderParams::default()
                };
                self.params.camera.set_standard_view(StandardView::Iso, Some(false));
            }
            Msg::ExportStl => {
                let out = PathBuf::from("quickdicom_export.stl");
                match export_volume_mesh(
                    &self.volume,
                    IsosurfacePreset::BONE,
                    IsosurfaceOptions::default(),
                    &out,
                ) {
                    Ok(stats) => {
                        self.status = format!(
                            "Exported {} ({} tris)",
                            out.display(),
                            stats.triangle_count
                        );
                    }
                    Err(e) => {
                        self.status = format!("Export failed: {e}");
                    }
                }
            }
        }
        self.revision = self.revision.wrapping_add(1);
    }

    fn view(&self) -> Element<'_, Msg> {
        let presets = [
            ("Bone", Volume3dPreset::Bone),
            ("Thorax", Volume3dPreset::Thorax),
            ("Vessels", Volume3dPreset::Vessels),
            ("Airways", Volume3dPreset::Airways),
            ("Soft", Volume3dPreset::SoftTissue),
            ("Skin", Volume3dPreset::Skin),
        ];

        let mut bar = row![].spacing(6).align_y(Alignment::Center);
        for (label, p) in presets {
            let active = self.params.preset == p;
            bar = bar.push(
                button(text(label).size(12))
                    .padding([5, 10])
                    .style(move |_, _| button::Style {
                        background: Some(Background::Color(if active {
                            Color::from_rgb8(29, 158, 117)
                        } else {
                            Color::from_rgb8(30, 41, 59)
                        })),
                        text_color: Color::WHITE,
                        border: Border {
                            radius: 6.0.into(),
                            width: 1.0,
                            color: Color::from_rgba(1.0, 1.0, 1.0, 0.12),
                        },
                        ..Default::default()
                    })
                    .on_press(Msg::SetPreset(p)),
            );
        }

        let toolbar = container(
            row![
                bar,
                text(format!("Clip {:.0}%", self.params.clip_depth * 100.0))
                    .size(12)
                    .color(Color::from_rgb8(203, 213, 225)),
                slider(0.0_f32..=0.85_f32, self.params.clip_depth, Msg::SetClip)
                    .step(0.01_f32)
                    .width(120),
                button(
                    text(if self.params.camera.orthographic {
                        "Ortho"
                    } else {
                        "Persp"
                    })
                    .size(12)
                )
                .padding([5, 10])
                .on_press(Msg::ToggleOrtho),
                button(text("Reset").size(12))
                    .padding([5, 10])
                    .on_press(Msg::ResetView),
                button(text("Export STL").size(12))
                    .padding([5, 10])
                    .on_press(Msg::ExportStl),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        )
        .width(Length::Fill)
        .padding([8, 12])
        .style(|_| container::Style {
            background: Some(Background::Color(Color::from_rgb8(15, 23, 42))),
            ..Default::default()
        });

        let viewport = volume_3d_view(
            VolumeViewportWidget {
                volume: Arc::clone(&self.volume),
                volume_key: self.volume_key,
                params: self.params,
                signature: self.revision,
            },
            Msg::Viewport,
        );

        let footer = container(
            text(format!(
                "{}  |  LMB Orbit · RMB/MMB Pan · Wheel Zoom · Click A/P/L/R/S/I Cube to Snap",
                self.status
            ))
            .size(11.5)
            .color(Color::from_rgb8(148, 163, 184)),
        )
        .width(Length::Fill)
        .padding([5, 12])
        .style(|_| container::Style {
            background: Some(Background::Color(Color::from_rgb8(10, 15, 28))),
            ..Default::default()
        });

        column![toolbar, viewport, footer]
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }
}

pub fn run_viewer(input: Option<&str>) -> Result<()> {
    let initial = ViewerApp::boot(input)?;
    iced::application(move || ViewerApp {
        volume: Arc::clone(&initial.volume),
        volume_key: initial.volume_key,
        params: initial.params,
        revision: initial.revision,
        status: initial.status.clone(),
    }, ViewerApp::update, ViewerApp::view)
    .title("QuickDICOM — Pure-Rust WGPU 3D Medical Workbench")
    .theme(Theme::Dark)
    .run()
    .map_err(|e| anyhow!("iced viewer failed: {e}"))
}
