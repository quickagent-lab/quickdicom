//! Native Iced WGPU 3D Medical Volume Viewport & Standalone DICOM Workbench.
//!
//! Directly reuses Quick3D's `qa-3d-core::Camera3D` and `qa-3d-iced` widgets:
//! - `OrientationCube` configured with clinical anatomical `A / P / L / R / S / I` labels
//! - `ProgressiveRefineState` (smooth 60fps orbit drag -> idle high-precision volume ray-march)
//! - `Gizmo` / `ViewportDragKind` consistent with Quick3D Studio controls

pub mod volume_viewport;

pub use volume_viewport::{VolumeViewportEvent, VolumeViewportWidget, volume_3d_view};
