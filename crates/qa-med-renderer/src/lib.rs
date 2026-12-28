//! Real-time WGPU 27 3D medical volume renderer sharing `qa_3d_core::Camera3D`.
//!
//! - Uploads `qa_med_core::volume3d::Volume3d` once into a hardware-interpolated `R16Float` 3D texture
//! - Swaps 256x1 RGBA8 clinical transfer-function LUTs in <0.05 ms without re-uploading voxels
//! - Supports direct embedding inside `iced::widget::shader::Primitive` as well as headless
//!   offscreen PNG rendering (with automatic CPU `rayon` fallback when no GPU adapter is present)

use anyhow::{Context, Result, anyhow};
use bytemuck::{Pod, Zeroable};
use image::{Rgba, RgbaImage};
use qa_3d_core::Camera3D;
use qa_med_core::model::{Volume3dPreset, ViewportState};
use qa_med_core::volume3d::Volume3d;

/// Normalize HU `[-1024, +3072]` into `[0.0, 1.0]` for 3D texture lookup.
pub const HU_MIN: f32 = -1024.0;
pub const HU_RANGE: f32 = 4096.0;

#[inline]
pub fn hu_to_norm(hu: f32) -> f32 {
    ((hu - HU_MIN) / HU_RANGE).clamp(0.0, 1.0)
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
}

/// Interactive parameters passed to `MedicalVolumePipeline`.
#[derive(Debug, Clone, Copy)]
pub struct VolumeRenderParams {
    pub camera: Camera3D,
    pub preset: Volume3dPreset,
    pub clip_depth: f32,
    pub refined: bool,
    pub wl_shift: f32,
    pub ww_scale: f32,
    pub opacity_boost: f32,
}

impl Default for VolumeRenderParams {
    fn default() -> Self {
        let mut cam = Camera3D::default();
        cam.target = [0.0, 0.0, 0.0];
        cam.distance = 2.45;
        cam.yaw_deg = -26.0;
        cam.pitch_deg = 14.0;
        cam.orthographic = false;
        Self {
            camera: cam,
            preset: Volume3dPreset::Bone,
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
                // Translucent lung parenchyma
                let t = smoothstep(-760.0, -350.0, hu) * (1.0 - smoothstep(-280.0, -120.0, hu));
                (0.32, 0.64, 0.86, t * 0.065)
            } else if hu < 180.0 {
                // Heart / mediastinal soft tissue
                let t = smoothstep(-80.0, 90.0, hu);
                (0.76, 0.28 + 0.12 * t, 0.26 + 0.08 * t, t * 0.14)
            } else {
                // Crisp bone cage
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

/// Reusable WGPU 3D volume ray-marching pipeline (can run inside Iced `shader::Primitive`
/// or standalone headless offscreen renderers).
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

    /// Upload a `Volume3d` into a hardware-filtered 3D `R16Float` GPU texture (cached by `volume_key`).
    /// Uses 16-bit half-float precision (zero 8-bit HU quantization banding).
    pub fn ensure_volume(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vol: &Volume3d,
        volume_key: u64,
    ) {
        if self.uploaded_volume_key == volume_key && self.bind_group.is_some() {
            return;
        }
        // Apply a fast separable 3D Gaussian pre-filter [0.22, 0.56, 0.22] along X/Y/Z
        // to suppress CT quantum mottle & hard binary voxel staircasing before uploading R16Float.
        let nx = vol.nx;
        let ny = vol.ny;
        let nz = vol.nz;
        let total = nx * ny * nz;
        let mut buf_a: Vec<f32> = vol.voxels.iter().map(|&hu| hu_to_norm(hu as f32)).collect();
        let mut buf_b = vec![0.0f32; total];
        // Pass X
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
        // Pass Y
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
        // Pass Z (gentle 0.16/0.68/0.16 preserves thin ribs while smoothing slice ridges)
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

        let mut f16_bytes = Vec::with_capacity(total * 2);
        for &n in &buf_b {
            let bits = half::f16::from_f32(n).to_bits();
            f16_bytes.extend_from_slice(&bits.to_le_bytes());
        }

        let size = wgpu::Extent3d {
            width: vol.nx as u32,
            height: vol.ny as u32,
            depth_or_array_layers: vol.nz as u32,
        };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quickdicom_volume_3d_f16"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            tex.as_image_copy(),
            &f16_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(vol.nx as u32 * 2),
                rows_per_image: Some(vol.ny as u32),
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
        // World extent mapping: X=ext[0], Y=ext[2] (Superior/Inferior), Z=ext[1] (Anterior/Posterior)
        let world_ext = [ext[0], ext[2], ext[1]];
        let max_dim = world_ext[0].max(world_ext[1]).max(world_ext[2]).max(1.0);
        self.volume_half = [
            0.5 * world_ext[0] / max_dim,
            0.5 * world_ext[1] / max_dim,
            0.5 * world_ext[2] / max_dim,
        ];
        self.volume_dims = [vol.nx as f32, vol.ny as f32, vol.nz as f32];
        self.vol_texture = Some(tex);
        self.vol_view = Some(view);
        self.bind_group = Some(bg);
        self.uploaded_volume_key = volume_key;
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
        let step_size = if params.refined { 0.0022 } else { 0.0045 };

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
                0.0,
            ],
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

/// Render a 3D volume offscreen via WGPU (automatically falls back to `qa_med_core` CPU rayon
/// ray-marching if no WGPU adapter is available on a headless server).
pub fn render_volume_offscreen(
    vol: &Volume3d,
    params: &VolumeRenderParams,
    width: u32,
    height: u32,
) -> Result<(RgbaImage, &'static str)> {
    let w = width.clamp(64, 2048);
    let h = height.clamp(64, 2048);
    match render_volume_wgpu_offscreen(vol, params, w, h) {
        Ok(img) => Ok((img, "wgpu-3d-texture")),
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
    pipeline.ensure_volume(&device, &queue, vol, 1);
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

fn pollster_block<F: std::future::Future>(fut: F) -> F::Output {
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
    use qa_med_core::workspace::MedicalWorkspace;

    #[test]
    fn offscreen_volume_renders_non_empty_bone_image() {
        let dir = tempfile::tempdir().unwrap();
        let ws = MedicalWorkspace::new();
        ws.load_demo_phantom(dir.path()).unwrap();
        let (_, vol) = ws.volume_for_series(None).unwrap();
        let params = VolumeRenderParams::default();
        let (img, backend) = render_volume_offscreen(&vol, &params, 256, 256).unwrap();
        assert_eq!(img.dimensions(), (256, 256));
        let bright_pixels = img
            .pixels()
            .filter(|p| p[0] > 90 || p[1] > 90 || p[2] > 90)
            .count();
        assert!(
            bright_pixels > 500,
            "expected visible bone rendering via {backend}, got {bright_pixels} bright pixels"
        );
    }
}
