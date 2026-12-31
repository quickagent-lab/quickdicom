//! Real-time WGPU 27 Multi-Layer 3D Medical Volume Renderer sharing `qa_3d_core::Camera3D`.
//!
//! - Uploads `Volume3d` + optional semantic anatomy labels once into a 3D `Rg16Float` GPU texture
//!   (`R = Gaussian-filtered 16-bit HU`, `G = semantic layer ID 0..6`)
//! - Supports 3 real-time visual modes:
//!   - `XRay` (Fresnel translucent lungs/skeleton + glowing vessels, airways & golden nodules)
//!   - `Realistic` (cinematic Blinn-Phong volume rendering with 6 clinical transfer-function LUTs)
//!   - `Nebula` (high-contrast luminous volumetric glow aesthetic)
//! - Supports 6 independent anatomical layer opacities, live Exploded View ("结构拆解"),
//!   synchronized MPR slice-plane overlay ("切面联动"), 4x RGSS anti-aliasing, and 3D callout labels.

pub mod annotate;
pub mod mesh_pipeline;

use anyhow::{Context, Result, anyhow};
use bytemuck::{Pod, Zeroable};
use image::{Rgba, RgbaImage};
use qa_3d_core::Camera3D;
use qa_med_core::anatomy::{LayerControls, analyze_thorax_anatomy};
use qa_med_core::model::{ViewportState, Volume3dPreset};
use qa_med_core::volume3d::Volume3d;

pub use annotate::{
    ProjectedCallout, draw_callouts_onto_image, draw_callouts_with_palette, layout_nodule_callouts,
};
pub use mesh_pipeline::{MedicalMeshPipeline, render_anatomy_meshes_offscreen};

/// Normalize HU `[-1024, +3072]` into `[0.0, 1.0]` for 3D texture lookup.
pub const HU_MIN: f32 = -1024.0;
pub const HU_RANGE: f32 = 4096.0;

#[inline]
pub fn hu_to_norm(hu: f32) -> f32 {
    ((hu - HU_MIN) / HU_RANGE).clamp(0.0, 1.0)
}

/// Real-time 3D visualization mode selectable at the top-left of the 3D stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VolumeVisualMode {
    /// Translucent Fresnel X-Ray anatomy with independent per-organ layers & glowing nodules.
    #[default]
    XRay,
    /// Cinematic Blinn-Phong volume rendering using clinical transfer-function presets.
    Realistic,
    /// Luminous nebula point-glow volumetric visualization.
    Nebula,
}

impl VolumeVisualMode {
    pub fn as_f32(self) -> f32 {
        match self {
            Self::XRay => 0.0,
            Self::Realistic => 1.0,
            Self::Nebula => 2.0,
        }
    }

    pub fn label_cn(self) -> &'static str {
        match self {
            Self::XRay => "透视",
            Self::Realistic => "写实",
            Self::Nebula => "星云",
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct VolumeUniforms {
    pub cam_pos: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub cam_forward: [f32; 4],
    pub volume_half: [f32; 4],
    pub volume_dims: [f32; 4],
    pub hu_window: [f32; 4],
    pub layers_a: [f32; 4],
    pub layers_b: [f32; 4],
    pub slice_norm: [f32; 4],
    pub focus_world: [f32; 4],
}

/// Signature 3D anatomical color palette selectable in QuickDICOM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AnatomyColorPalette {
    /// QuickDICOM signature: Coral-crimson vascular cast + platinum glass pleura + surgical emerald nodules.
    #[default]
    ClinicalCoral,
    /// QuickAgent brand: Surgical emerald-jade vascular tree + pearl airways + warm coral-gold nodules.
    EmeraldMicro,
    /// Classic radiology: Turquoise vessels + ice-blue lung shell + amber-gold nodules.
    ClassicCyan,
}

impl AnatomyColorPalette {
    pub const ALL: [Self; 3] = [Self::ClinicalCoral, Self::EmeraldMicro, Self::ClassicCyan];

    pub fn as_f32(self) -> f32 {
        match self {
            Self::ClinicalCoral => 0.0,
            Self::EmeraldMicro => 1.0,
            Self::ClassicCyan => 2.0,
        }
    }

    pub fn label_cn(self) -> &'static str {
        match self {
            Self::ClinicalCoral => "临床珊瑚",
            Self::EmeraldMicro => "翡翠显微",
            Self::ClassicCyan => "冰蓝经典",
        }
    }

    /// Matching UI swatch colors for `[lung, vessels, airways, heart, bone, nodules]`.
    pub fn layer_swatches(self) -> [[u8; 3]; 6] {
        match self {
            Self::ClinicalCoral => [
                [184, 202, 224], // Platinum-silver pleura
                [236, 82, 104],  // Coral-crimson vessels
                [242, 236, 226], // Champagne ivory airways
                [172, 74, 128],  // Royal wine heart
                [148, 163, 184], // Titanium skeleton
                [16, 225, 152],  // Surgical emerald nodules
            ],
            Self::EmeraldMicro => [
                [126, 206, 184], // Mint-silver pleura
                [24, 206, 148],  // Emerald-jade vessels
                [238, 244, 248], // Pearl airways
                [214, 92, 108],  // Terracotta heart
                [142, 158, 178], // Slate skeleton
                [251, 113, 133], // Vivid rose-coral nodules
            ],
            Self::ClassicCyan => [
                [86, 174, 240],
                [45, 212, 191],
                [236, 244, 252],
                [228, 92, 102],
                [176, 198, 224],
                [251, 182, 36],
            ],
        }
    }

    /// Callout badge / leader accent RGBA `[primary, bright_highlight]` matching the 3D nodule color.
    pub fn callout_accent(self) -> ([u8; 3], [u8; 3]) {
        match self {
            Self::ClinicalCoral => ([16, 185, 129], [110, 231, 183]),
            Self::EmeraldMicro => ([244, 63, 94], [253, 164, 175]),
            Self::ClassicCyan => ([245, 158, 11], [254, 240, 138]),
        }
    }
}

/// Interactive parameters passed to `MedicalVolumePipeline` & `MedicalMeshPipeline`.
#[derive(Debug, Clone, Copy)]
pub struct VolumeRenderParams {
    pub camera: Camera3D,
    pub visual_mode: VolumeVisualMode,
    /// When `true`, renders a high-key pure-white medical atlas studio backdrop & soft studio wrap lighting.
    pub light_backdrop: bool,
    pub palette: AnatomyColorPalette,
    pub preset: Volume3dPreset,
    pub layers: LayerControls,
    pub explode_factor: f32,
    pub show_slice_planes: bool,
    /// Active 3D CT slice orientation (`0 = Axial`, `1 = Coronal`, `2 = Sagittal`).
    pub slice_axis: u8,
    /// When `true` and `show_slice_planes` is enabled, clips away the half of the 3D thorax
    /// facing the camera along `slice_axis` ("剖开").
    pub slice_clip: bool,
    pub slice_norm: [f32; 3],
    /// Smooth breathing phase (`0.0..=1.0`, driven by `0.5 - 0.5*cos(t * 1.42)` when enabled).
    pub breath_phase: f32,
    /// Continuous animation clock (seconds) driving Nebula vertical scanning wave & starlight shimmer.
    pub anim_time: f32,
    /// Optional solo anatomical layer (`Some(0..6)`); hides other layers and renders this layer opaque.
    pub solo_layer: Option<usize>,
    /// Optional solo dynamic sub-organ (`Some((part_id, parent_group_idx))`); isolates one single organ!
    pub solo_part: Option<(u8, usize)>,
    /// Per-part relative opacity/visibility multiplier (`0.0` = hidden, `1.0` = full group opacity)
    /// indexed by `AnatomyPartInfo::part_id` (`1..=63`).
    pub part_scales: [f32; 64],
    pub focus_world: Option<[f32; 3]>,
    pub clip_depth: f32,
    pub refined: bool,
    pub wl_shift: f32,
    pub ww_scale: f32,
    pub opacity_boost: f32,
}

impl VolumeRenderParams {
    /// Compute the active arbitrary clipping plane equation `dot(n, p) + d > 0 -> discard`
    /// shared identically between WGSL fragment clipping and CPU 3D surface ray-picking.
    pub fn active_cut_plane(&self, world_half: [f32; 3]) -> [f32; 4] {
        if !self.show_slice_planes || !self.slice_clip {
            return [0.0; 4];
        }
        let eye = self.camera.eye();
        match self.slice_axis {
            // Axial (world Y = slice_norm[2])
            0 => {
                let y = (self.slice_norm[2].clamp(0.0, 1.0) * 2.0 - 1.0) * world_half[1];
                let k = if eye.y >= y { 1.0 } else { -1.0 };
                [0.0, k, 0.0, -k * y]
            }
            // Coronal (world Z = 1 - slice_norm[1])
            1 => {
                let z = (1.0 - self.slice_norm[1].clamp(0.0, 1.0) * 2.0) * world_half[2];
                let k = if eye.z >= z { 1.0 } else { -1.0 };
                [0.0, 0.0, k, -k * z]
            }
            // Sagittal (world X = slice_norm[0])
            _ => {
                let x = (self.slice_norm[0].clamp(0.0, 1.0) * 2.0 - 1.0) * world_half[0];
                let k = if eye.x >= x { 1.0 } else { -1.0 };
                [k, 0.0, 0.0, -k * x]
            }
        }
    }

    /// Effective per-layer opacities taking `solo_layer` and `solo_part` into account.
    pub fn effective_layer_opacities(&self) -> [f32; 6] {
        if let Some((_pid, group_idx)) = self.solo_part
            && group_idx < 6
        {
            let mut out = [0.0f32; 6];
            out[group_idx] = 1.0;
            return out;
        }
        if let Some(solo) = self.solo_layer
            && solo < 6
        {
            let mut out = [0.0f32; 6];
            out[solo] = 1.0;
            return out;
        }
        self.layers.effective_opacities()
    }

    /// Effective per-part GPU scale factors (`[f32; 64]`) honoring `solo_part`.
    pub fn effective_part_scales(&self) -> [f32; 64] {
        if let Some((pid, _)) = self.solo_part
            && (pid as usize) < 64
        {
            let mut out = [0.0f32; 64];
            out[pid as usize] = 1.0;
            return out;
        }
        self.part_scales
    }
}

impl Default for VolumeRenderParams {
    fn default() -> Self {
        let mut cam = Camera3D::default();
        cam.target = [0.0, 0.0, 0.0];
        cam.distance = 1.72;
        cam.yaw_deg = -8.0;
        cam.pitch_deg = 6.0;
        cam.orthographic = false;
        Self {
            camera: cam,
            visual_mode: VolumeVisualMode::XRay,
            light_backdrop: false,
            palette: AnatomyColorPalette::ClinicalCoral,
            preset: Volume3dPreset::Bone,
            layers: LayerControls::default(),
            explode_factor: 0.0,
            show_slice_planes: false,
            slice_axis: 0,
            slice_clip: false,
            slice_norm: [0.5, 0.5, 0.5],
            breath_phase: 0.0,
            anim_time: 0.0,
            solo_layer: None,
            solo_part: None,
            part_scales: [1.0; 64],
            focus_world: None,
            clip_depth: 0.0,
            refined: true,
            wl_shift: 0.0,
            ww_scale: 1.0,
            opacity_boost: 1.0,
        }
    }
}

/// Build a 256-entry RGBA8 transfer function LUT matching QuickDICOM's 6 clinical presets.
pub fn build_transfer_lut(preset: Volume3dPreset) -> [u8; 256 * 4] {
    let mut lut = [0u8; 256 * 4];
    for i in 0..256 {
        let hu = HU_MIN + (i as f32 / 255.0) * HU_RANGE;
        let (r, g, b, a) = eval_clinical_tf(preset, hu);
        let o = i * 4;
        lut[o] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
        lut[o + 1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
        lut[o + 2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
        lut[o + 3] = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    lut
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn eval_clinical_tf(preset: Volume3dPreset, hu: f32) -> (f32, f32, f32, f32) {
    match preset {
        Volume3dPreset::Bone => {
            if hu < 170.0 {
                (0.0, 0.0, 0.0, 0.0)
            } else {
                let t = smoothstep(170.0, 950.0, hu);
                let a = smoothstep(170.0, 420.0, hu) * 0.58;
                (0.84 + 0.16 * t, 0.78 + 0.18 * t, 0.68 + 0.24 * t, a)
            }
        }
        Volume3dPreset::Thorax => {
            if hu < -760.0 {
                (0.0, 0.0, 0.0, 0.0)
            } else if hu < -120.0 {
                let t = smoothstep(-760.0, -350.0, hu) * (1.0 - smoothstep(-280.0, -120.0, hu));
                (0.32, 0.64, 0.86, t * 0.065)
            } else if hu < 180.0 {
                let t = smoothstep(-80.0, 90.0, hu);
                (0.76, 0.28 + 0.12 * t, 0.26 + 0.08 * t, t * 0.14)
            } else {
                let t = smoothstep(180.0, 850.0, hu);
                (0.92 + 0.08 * t, 0.88 + 0.10 * t, 0.80 + 0.14 * t, 0.52)
            }
        }
        Volume3dPreset::Vessels => {
            if hu < 110.0 {
                (0.0, 0.0, 0.0, 0.0)
            } else if hu < 340.0 {
                let t = smoothstep(110.0, 300.0, hu);
                (0.86, 0.14 + 0.12 * t, 0.16 + 0.10 * t, t * 0.42)
            } else {
                let t = smoothstep(340.0, 900.0, hu);
                (0.95, 0.88, 0.76, 0.35 + 0.25 * t)
            }
        }
        Volume3dPreset::Airways => {
            if hu > -960.0 && hu < -720.0 {
                let t = smoothstep(-960.0, -880.0, hu) * (1.0 - smoothstep(-800.0, -720.0, hu));
                (0.24, 0.84, 0.94, t * 0.28)
            } else if hu > 260.0 {
                (0.78, 0.82, 0.86, 0.10)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            }
        }
        Volume3dPreset::SoftTissue => {
            if hu < -120.0 {
                (0.0, 0.0, 0.0, 0.0)
            } else if hu < 160.0 {
                let t = smoothstep(-120.0, 80.0, hu);
                (0.84, 0.42 + 0.18 * t, 0.38 + 0.12 * t, t * 0.24)
            } else {
                (0.95, 0.90, 0.82, 0.46)
            }
        }
        Volume3dPreset::Skin => {
            if hu < -500.0 {
                (0.0, 0.0, 0.0, 0.0)
            } else {
                let t = smoothstep(-500.0, -80.0, hu);
                (0.88, 0.68 + 0.10 * t, 0.56 + 0.08 * t, t * 0.46)
            }
        }
    }
}

/// Reusable WGPU 3D volume ray-marching pipeline supporting both real-time Iced embedding
/// and standalone headless offscreen PNG export.
pub struct MedicalVolumePipeline {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    vol_sampler: wgpu::Sampler,
    tf_sampler: wgpu::Sampler,
    vol_texture: Option<wgpu::Texture>,
    vol_view: Option<wgpu::TextureView>,
    tf_texture: wgpu::Texture,
    tf_view: wgpu::TextureView,
    bind_group: Option<wgpu::BindGroup>,
    uploaded_volume_key: u64,
    uploaded_preset: Option<Volume3dPreset>,
    volume_dims: [f32; 3],
    volume_half: [f32; 3],
}

impl MedicalVolumePipeline {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quickdicom_volume_raymarch_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("volume_shader.wgsl").into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quickdicom_volume_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quickdicom_volume_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("quickdicom_volume_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quickdicom_volume_uniforms"),
            size: std::mem::size_of::<VolumeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let vol_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("quickdicom_vol_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let tf_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("quickdicom_tf_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let tf_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quickdicom_tf_lut"),
            size: wgpu::Extent3d {
                width: 256,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let tf_view = tf_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let initial_lut = build_transfer_lut(Volume3dPreset::Bone);
        queue.write_texture(
            tf_texture.as_image_copy(),
            &initial_lut,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256 * 4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 256,
                height: 1,
                depth_or_array_layers: 1,
            },
        );

        Self {
            pipeline,
            bgl,
            uniform_buf,
            vol_sampler,
            tf_sampler,
            vol_texture: None,
            vol_view: None,
            tf_texture,
            tf_view,
            bind_group: None,
            uploaded_volume_key: 0,
            uploaded_preset: Some(Volume3dPreset::Bone),
            volume_dims: [1.0; 3],
            volume_half: [0.5; 3],
        }
    }

    /// Upload a `Volume3d` (plus optional semantic anatomy labels `0..6`) into a hardware-filtered
    /// 3D `Rg16Float` GPU texture (`R = Gaussian-filtered HU`, `G = semantic layer ID`).
    pub fn ensure_volume_with_labels(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vol: &Volume3d,
        labels: Option<&[u8]>,
        volume_key: u64,
    ) {
        if self.uploaded_volume_key == volume_key && self.bind_group.is_some() {
            return;
        }
        let nx = vol.nx;
        let ny = vol.ny;
        let nz = vol.nz;
        let total = nx * ny * nz;

        // Separable 3D Gaussian pre-filter on HU suppresses quantum mottle & staircase artifacts
        let mut buf_a: Vec<f32> = vol.voxels.iter().map(|&hu| hu_to_norm(hu as f32)).collect();
        let mut buf_b = vec![0.0f32; total];
        for z in 0..nz {
            let z_off = z * ny * nx;
            for y in 0..ny {
                let row = z_off + y * nx;
                for x in 0..nx {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(nx - 1);
                    buf_b[row + x] =
                        0.22 * buf_a[row + xm] + 0.56 * buf_a[row + x] + 0.22 * buf_a[row + xp];
                }
            }
        }
        for z in 0..nz {
            let z_off = z * ny * nx;
            for y in 0..ny {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(ny - 1);
                for x in 0..nx {
                    buf_a[z_off + y * nx + x] = 0.22 * buf_b[z_off + ym * nx + x]
                        + 0.56 * buf_b[z_off + y * nx + x]
                        + 0.22 * buf_b[z_off + yp * nx + x];
                }
            }
        }
        for z in 0..nz {
            let zm = z.saturating_sub(1);
            let zp = (z + 1).min(nz - 1);
            let plane = ny * nx;
            for i in 0..plane {
                buf_b[z * plane + i] = 0.16 * buf_a[zm * plane + i]
                    + 0.68 * buf_a[z * plane + i]
                    + 0.16 * buf_a[zp * plane + i];
            }
        }

        let computed_labels;
        let label_slice: &[u8] = match labels {
            Some(l) if l.len() == total => l,
            _ => {
                computed_labels = analyze_thorax_anatomy(vol).labels;
                &computed_labels
            }
        };

        // Pack into Rg16Float (4 bytes per voxel: R = HU_norm f16, G = label_id f16)
        let mut rg16_bytes = Vec::with_capacity(total * 4);
        for i in 0..total {
            let r_bits = half::f16::from_f32(buf_b[i]).to_bits();
            let g_bits = half::f16::from_f32(label_slice[i] as f32).to_bits();
            rg16_bytes.extend_from_slice(&r_bits.to_le_bytes());
            rg16_bytes.extend_from_slice(&g_bits.to_le_bytes());
        }

        let size = wgpu::Extent3d {
            width: nx as u32,
            height: ny as u32,
            depth_or_array_layers: nz as u32,
        };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quickdicom_volume_3d_rg16f"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            tex.as_image_copy(),
            &rg16_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(nx as u32 * 4),
                rows_per_image: Some(ny as u32),
            },
            size,
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quickdicom_volume_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.vol_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.tf_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.tf_sampler),
                },
            ],
        });

        let ext = vol.extent_mm();
        let world_ext = [ext[0], ext[2], ext[1]];
        let max_dim = world_ext[0].max(world_ext[1]).max(world_ext[2]).max(1.0);
        self.volume_half = [
            0.5 * world_ext[0] / max_dim,
            0.5 * world_ext[1] / max_dim,
            0.5 * world_ext[2] / max_dim,
        ];
        self.volume_dims = [nx as f32, ny as f32, nz as f32];
        self.vol_texture = Some(tex);
        self.vol_view = Some(view);
        self.bind_group = Some(bg);
        self.uploaded_volume_key = volume_key;
    }

    pub fn ensure_volume(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vol: &Volume3d,
        volume_key: u64,
    ) {
        self.ensure_volume_with_labels(device, queue, vol, None, volume_key);
    }

    pub fn update_params(
        &mut self,
        queue: &wgpu::Queue,
        params: &VolumeRenderParams,
        aspect: f32,
    ) {
        if self.uploaded_preset != Some(params.preset) {
            let lut = build_transfer_lut(params.preset);
            queue.write_texture(
                self.tf_texture.as_image_copy(),
                &lut,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256 * 4),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: 256,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            self.uploaded_preset = Some(params.preset);
        }

        let eye = params.camera.eye();
        let target = glam::Vec3::from_array(params.camera.target);
        let forward = (target - eye).normalize_or_zero();
        let right = forward.cross(glam::Vec3::Y).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();

        let fov_tan = if params.camera.orthographic {
            0.0
        } else {
            (params.camera.fov_y_deg.to_radians() * 0.5).tan()
        };
        let ortho_span = (params.camera.distance * 0.72).max(0.25);
        let step_size = if params.refined { 0.0024 } else { 0.0048 };
        let op = params.layers.effective_opacities();
        let (fx, fy, fz, fw) = match params.focus_world {
            Some([x, y, z]) => (x, y, z, 1.0),
            None => (0.0, 0.0, 0.0, 0.0),
        };

        let uniforms = VolumeUniforms {
            cam_pos: [eye.x, eye.y, eye.z, ortho_span],
            cam_right: [right.x, right.y, right.z, fov_tan],
            cam_up: [up.x, up.y, up.z, aspect.max(0.1)],
            cam_forward: [forward.x, forward.y, forward.z, step_size],
            volume_half: [
                self.volume_half[0],
                self.volume_half[1],
                self.volume_half[2],
                params.clip_depth.clamp(0.0, 0.92),
            ],
            volume_dims: [
                self.volume_dims[0],
                self.volume_dims[1],
                self.volume_dims[2],
                if params.refined { 1.0 } else { 0.0 },
            ],
            hu_window: [
                params.wl_shift,
                params.ww_scale.max(0.05),
                params.opacity_boost.clamp(0.1, 4.0),
                params.visual_mode.as_f32(),
            ],
            layers_a: [op[0], op[1], op[2], op[3]],
            layers_b: [
                op[4],
                op[5],
                params.explode_factor.clamp(0.0, 1.0),
                if params.show_slice_planes { 1.0 } else { 0.0 },
            ],
            slice_norm: [
                params.slice_norm[0].clamp(0.0, 1.0),
                params.slice_norm[1].clamp(0.0, 1.0),
                params.slice_norm[2].clamp(0.0, 1.0),
                0.0,
            ],
            focus_world: [fx, fy, fz, fw],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    pub fn render(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
    ) {
        let Some(bg) = self.bind_group.as_ref() else {
            return;
        };
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("quickdicom_volume_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        rpass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
        rpass.set_scissor_rect(x, y, w, h);
        rpass.set_pipeline(&self.pipeline);
        rpass.set_bind_group(0, bg, &[]);
        rpass.draw(0..3, 0..1);
    }
}

/// Render a 3D volume offscreen via WGPU (with optional pre-computed semantic anatomy labels
/// and automatic CPU `rayon` fallback when no GPU adapter is present).
pub fn render_volume_offscreen(
    vol: &Volume3d,
    params: &VolumeRenderParams,
    width: u32,
    height: u32,
) -> Result<(RgbaImage, &'static str)> {
    render_volume_offscreen_with_labels(vol, None, params, width, height)
}

pub fn render_volume_offscreen_with_labels(
    vol: &Volume3d,
    labels: Option<&[u8]>,
    params: &VolumeRenderParams,
    width: u32,
    height: u32,
) -> Result<(RgbaImage, &'static str)> {
    let w = width.clamp(64, 2048);
    let h = height.clamp(64, 2048);
    match render_volume_wgpu_offscreen(vol, labels, params, w, h) {
        Ok(img) => Ok((img, "wgpu-rg16f-semantic")),
        Err(_) => {
            let mut vp = ViewportState::empty(0);
            vp.vr_preset = params.preset;
            vp.vr_yaw_deg = params.camera.yaw_deg as f64;
            vp.vr_pitch_deg = params.camera.pitch_deg as f64;
            vp.vr_clip = params.clip_depth as f64;
            let img = vol.render_volume_3d_rgba_quality(&vp, w, h, !params.refined);
            Ok((img, "cpu-rayon-fallback"))
        }
    }
}

fn render_volume_wgpu_offscreen(
    vol: &Volume3d,
    labels: Option<&[u8]>,
    params: &VolumeRenderParams,
    width: u32,
    height: u32,
) -> Result<RgbaImage> {
    let instance = wgpu::Instance::default();
    let adapter = pollster_block(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .or_else(|_| {
        pollster_block(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
        }))
    })
    .map_err(|e| anyhow!("no wgpu adapter available: {e}"))?;

    let (device, queue) = pollster_block(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("quickdicom_offscreen_device"),
        ..Default::default()
    }))
    .context("request wgpu device failed")?;

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut pipeline = MedicalVolumePipeline::new(&device, &queue, format);
    pipeline.ensure_volume_with_labels(&device, &queue, vol, labels, 1);
    pipeline.update_params(&queue, params, width as f32 / height as f32);

    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("quickdicom_offscreen_color"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let unpadded_bpr = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("quickdicom_readback"),
        size: (padded_bpr * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("quickdicom_offscreen_encoder"),
    });
    pipeline.render(&mut encoder, &color_view, 0, 0, width, height);
    encoder.copy_texture_to_buffer(
        color_tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .context("GPU readback channel closed")?
        .context("GPU readback map failed")?;

    let mapped = slice.get_mapped_range();
    let mut img = RgbaImage::new(width, height);
    for y in 0..height {
        let row = &mapped[(y * padded_bpr) as usize..(y * padded_bpr + unpadded_bpr) as usize];
        for x in 0..width {
            let o = (x * 4) as usize;
            img.put_pixel(x, y, Rgba([row[o], row[o + 1], row[o + 2], row[o + 3]]));
        }
    }
    drop(mapped);
    readback.unmap();
    Ok(img)
}

pub(crate) fn pollster_block<F: std::future::Future>(fut: F) -> F::Output {
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    let mut fut = std::pin::pin!(fut);
    loop {
        match fut.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(v) => return v,
            std::task::Poll::Pending => std::thread::yield_now(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qa_med_core::anatomy_mesh::extract_anatomy_meshes;
    use qa_med_core::workspace::MedicalWorkspace;

    #[test]
    fn offscreen_volume_and_msaa_mesh_render_non_empty_images() {
        let dir = tempfile::tempdir().unwrap();
        let ws = MedicalWorkspace::new();
        ws.load_demo_phantom(dir.path()).unwrap();
        let (_, vol) = ws.volume_for_series(None).unwrap();
        let analysis = analyze_thorax_anatomy(&vol);
        let meshes = extract_anatomy_meshes(&vol, &analysis);
        let mut params = VolumeRenderParams::default();
        params.visual_mode = VolumeVisualMode::XRay;
        let (mesh_img, mesh_backend) =
            render_anatomy_meshes_offscreen(&vol, &meshes, &params, 256, 256).unwrap();
        assert_eq!(mesh_img.dimensions(), (256, 256));
        let bright = mesh_img
            .pixels()
            .filter(|p| p[0] > 60 || p[1] > 60 || p[2] > 60)
            .count();
        assert!(
            bright > 500,
            "expected visible 4x MSAA mesh render via {mesh_backend}, got {bright} bright pixels"
        );
    }
}
