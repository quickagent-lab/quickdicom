---
name: quickdicom
description: Pure-Rust DICOM medical imaging, MPR/MIP, WGPU 3D volume rendering, Surface Nets STL/GLB export bridged to Quick3D, and PHI anonymization via QuickDICOM MCP/CLI.
---

# QuickDICOM Skill

> **Disclaimer**: For research, education, and software development only — not cleared as a clinical diagnostic medical device.

## Workflow

1. **Load Study or Built-in Demo CT**:
   - Call `dicom_open({ path: "/path/to/dicom_dir" })` or `dicom_open({ demo: true })` for the built-in dual-timepoint synthetic Chest CT phantom.
   - Call `dicom_state({})` to verify series IDs, slice counts, physical voxel spacing (`dx/dy/dz` mm), and default WL/WW.
2. **Quad MPR + 3D Inspection**:
   - Call `dicom_set_mpr({ quad_mpr_3d: true })` to configure classic 2×2 Axial / Coronal / Sagittal / 3D VR views.
   - Call `dicom_set_3d({ viewport: 3, preset: "bone" | "thorax" | "vessels" | "airways" | "soft_tissue" | "skin", yaw_deg: -28, pitch_deg: 14, clip: 0.2 })`.
   - Call `dicom_capture({ mode: "layout" })` (or `"windows"` / `"slices"`) to visually inspect the rendered PNG directly.
3. **Quantitative HU & Measurements**:
   - Call `dicom_probe_hu({ x, y })` to sample calibrated Hounsfield Units.
   - Call `dicom_measure({ kind: "ruler" | "recist" | "roi_ellipse" | "angle", points: [...] })`.
4. **3D Isosurface Reconstruction & Quick3D Bridge**:
   - Call `dicom_export_mesh({ preset: "bone", output_path: "bone.stl" })` (or `.glb` / `.obj`) to extract watertight Surface Nets geometry for 3D printing or downstream Quick3D WGSL path tracing & BVH clearance checks.
5. **PHI Anonymization**:
   - Call `dicom_anonymize({ output_path: "anonymized_study.zip" })` before sharing datasets.
