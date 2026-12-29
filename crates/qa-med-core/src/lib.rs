#![allow(dead_code)]
//! Pure-Rust DICOM medical imaging core for QuickDICOM & QuickAgent.
//!
//! Provides:
//! - Standard DICOM Part 10 / directory / DICOMDIR / multi-frame decoding (`dicom_io`)
//! - 16-bit calibrated HU / modality pixel buffers & exact physical-mm measurements (`measure`)
//! - Real-time WL/WW, pseudo-color LUTs, transforms, vector annotations & contact-sheet montages (`render`)
//! - 3D orthogonal MPR / thick-slab MIP/MinIP & CPU ray-marched volume rendering (`volume3d`)
//! - Surface Nets isosurface reconstruction & STL/GLB/OBJ export bridged to Quick3D (`isosurface`)
//! - Synthetic dual-timepoint Chest CT DICOM phantom generator (`phantom`)
//! - Multi-viewport synchronized workspace with undo/redo & PHI anonymization (`workspace`)
//! - Loopback Axum HTTP routes shared live between desktop UI and AI tools (`routes`)

pub mod anatomy;
pub mod anatomy_mesh;
pub mod dicom_io;
pub mod isosurface;
pub mod measure;
pub mod model;
pub mod nifti;
pub mod phantom;
pub mod render;
pub mod routes;
pub mod volume3d;
pub mod workspace;

pub use anatomy::{
    AnatomyAnalysis, AnatomyLayer, DetectedNodule, LayerControls, SurfacePickHit,
    analyze_thorax_anatomy, overlay_2d_slice_hud, pick_surface_ray, render_nodule_zoom_rgba,
};
pub use nifti::{
    SidecarModelInventory, discover_sidecar_models, import_nifti_segmentation,
};
pub use anatomy_mesh::{AnatomyLayerMesh, AnatomyMeshSet, extract_anatomy_meshes};
pub use isosurface::{
    IsosurfaceOptions, IsosurfacePreset, IsosurfaceStats, build_quick3d_scene,
    export_mesh_stl_binary, export_volume_mesh, extract_isosurface,
};
pub use model::*;
pub use workspace::{MedicalWorkspace, global_workspace};
