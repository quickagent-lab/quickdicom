//! Real-time WGPU 27 4x MSAA Multi-Layer Smooth Anatomical Mesh Renderer.
//!
//! Renders `AnatomyMeshSet` (6 Taubin-smoothed Surface Nets meshes: Lung, Vessels, Airways,
//! Heart, Bone, Nodules) with:
//! - Hardware 4x MSAA anti-aliasing + `Depth32Float` depth testing
//! - Two-pass depth-sorted composition (Opaque Core Pass + Translucent Fresnel Glass Pass)
//! - 3 visual modes: `XRay` (Fresnel glass + turquoise vascular coral), `Realistic` (Studio PBR),
//!   and `Nebula` (Additive holographic glow)
//! - Zero-rebuild GPU vertex-shader Exploded View ("结构拆解")
//! - Live textured 3D Axial CT Slice Plane overlay ("切面联动")

use anyhow::{Context, Result, anyhow};
use bytemuck::{Pod, Zeroable};
use image::{Rgba, RgbaImage};
use qa_med_core::anatomy::AnatomyLayer;
use qa_med_core::anatomy_mesh::{AnatomyLayerMesh, AnatomyMeshSet};
use qa_med_core::volume3d::Volume3d;

use crate::{VolumeRenderParams, VolumeVisualMode, pollster_block};

const MSAA_SAMPLES: u32 = 4;
const INTERNAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AnatomyGpuVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    meta: [f32; 3], // [layer_id (1..6), side_sign (-1, 0, +1), part_id (0..63)]
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MeshUniforms {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_forward: [f32; 4],
    focus_and_op: [f32; 4],
    layer_and_slice: [f32; 4],
    palette_info: [f32; 4],
    cut_plane: [f32; 4],
    part_scales: [[f32; 4]; 16],
}

struct GpuLayerBuffers {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    index_count: u32,
    pbuf: wgpu::Buffer,
    particle_count: u32,
}

struct MsaaTargets {
    width: u32,
    height: u32,
    _msaa_color: wgpu::Texture,
    msaa_color_view: wgpu::TextureView,
    _msaa_depth: wgpu::Texture,
    msaa_depth_view: wgpu::TextureView,
    resolved_color: wgpu::Texture,
    resolved_color_view: wgpu::TextureView,
    blit_bg: wgpu::BindGroup,
}

/// Reusable WGPU 4x MSAA multi-layer smooth anatomical mesh renderer supporting both
/// native Iced viewport embedding and standalone offscreen PNG rendering.
pub struct MedicalMeshPipeline {
    bg_pipeline: wgpu::RenderPipeline,
    opaque_pipeline: wgpu::RenderPipeline,
    glass_pipeline: wgpu::RenderPipeline,
    nebula_pipeline: wgpu::RenderPipeline,
    nebula_points_pipeline: wgpu::RenderPipeline,
    slice_pipeline: wgpu::RenderPipeline,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    slice_bgl: wgpu::BindGroupLayout,
    slice_sampler: wgpu::Sampler,
    /// 6 per-layer uniform buffers + bind groups (`0..6`) so each layer has independent opacity
    /// within a single command encoder pass.
    layer_uniform_bufs: [wgpu::Buffer; 6],
    layer_uniform_bgs: [wgpu::BindGroup; 6],
    layer_meshes: [Option<GpuLayerBuffers>; 6],
    uploaded_mesh_key: u64,
    world_half: [f32; 3],
    // Cached Render Targets
    targets: Option<MsaaTargets>,
    // Cached 3-axis CT slice plane texture
    slice_tex: Option<wgpu::Texture>,
    slice_bg: Option<wgpu::BindGroup>,
    uploaded_slice_key: (u64, u8, usize),
    // Last frame render state
    last_mode: VolumeVisualMode,
    last_opacities: [f32; 6],
    last_show_slice: bool,
}

impl MedicalMeshPipeline {
    pub fn new(device: &wgpu::Device, _queue: &wgpu::Queue, output_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quickdicom_mesh_shader_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("mesh_shader.wgsl").into()),
        });

        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quickdicom_mesh_uniform_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let slice_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quickdicom_slice_tex_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quickdicom_blit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let mesh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quickdicom_mesh_layout"),
            bind_group_layouts: &[&uniform_bgl],
            push_constant_ranges: &[],
        });

        let slice_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quickdicom_slice_layout"),
            bind_group_layouts: &[&uniform_bgl, &slice_bgl],
            push_constant_ranges: &[],
        });

        let blit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quickdicom_blit_layout"),
            bind_group_layouts: &[&blit_bgl],
            push_constant_ranges: &[],
        });

        let v_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 12,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 24,
                shader_location: 2,
            },
        ];
        let v_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<AnatomyGpuVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &v_attrs,
        };

        let msaa_state = wgpu::MultisampleState {
            count: MSAA_SAMPLES,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };

        // 1. Background surgical vignette pipeline (depth test OFF, write OFF)
        let bg_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("quickdicom_mesh_bg_pipeline"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_bg"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_bg"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: INTERNAL_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            multiview: None,
            cache: None,
        });

        // 2. Opaque Core Pass (depth write ON, depth test LessEqual)
        let opaque_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("quickdicom_mesh_opaque_pipeline"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                buffers: &[v_layout.clone()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: INTERNAL_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            multiview: None,
            cache: None,
        });

        // 3. Translucent Fresnel Glass Pass (depth test ON, depth write OFF, smooth alpha blend)
        let glass_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("quickdicom_mesh_glass_pipeline"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                buffers: &[v_layout.clone()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: INTERNAL_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            multiview: None,
            cache: None,
        });

        // 4. Nebula Additive Hologram Pass (depth write OFF, additive SrcAlpha + One)
        let nebula_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("quickdicom_mesh_nebula_pipeline"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                buffers: &[v_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: INTERNAL_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            multiview: None,
            cache: None,
        });

        // 4b. Nebula Starlight Point-Cloud Particle Pipeline (Instanced Additive Billboards)
        let particle_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<AnatomyGpuVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &v_attrs,
        };
        let nebula_points_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("quickdicom_nebula_points_pipeline"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_nebula_point"),
                buffers: &[particle_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_nebula_point"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: INTERNAL_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            multiview: None,
            cache: None,
        });

        // 5. Synchronized 3-Axis CT Slice Plane Pass
        let slice_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("quickdicom_slice_plane_pipeline"),
            layout: Some(&slice_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_slice"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_slice"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: INTERNAL_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            multiview: None,
            cache: None,
        });

        // 6. Resolved MSAA -> Output Surface Blit Pipeline
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("quickdicom_blit_pipeline"),
            layout: Some(&blit_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_blit"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_blit"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: output_format,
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

        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("quickdicom_blit_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let slice_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("quickdicom_slice_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let layer_uniform_bufs: [wgpu::Buffer; 6] = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("quickdicom_mesh_ubuf_{i}")),
                size: std::mem::size_of::<MeshUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let layer_uniform_bgs: [wgpu::BindGroup; 6] = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("quickdicom_mesh_ubg_{i}")),
                layout: &uniform_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: layer_uniform_bufs[i].as_entire_binding(),
                }],
            })
        });

        Self {
            bg_pipeline,
            opaque_pipeline,
            glass_pipeline,
            nebula_pipeline,
            nebula_points_pipeline,
            slice_pipeline,
            blit_pipeline,
            blit_bgl,
            blit_sampler,
            slice_bgl,
            slice_sampler,
            layer_uniform_bufs,
            layer_uniform_bgs,
            layer_meshes: [None, None, None, None, None, None],
            uploaded_mesh_key: 0,
            world_half: [0.5; 3],
            targets: None,
            slice_tex: None,
            slice_bg: None,
            uploaded_slice_key: (0, 0, usize::MAX),
            last_mode: VolumeVisualMode::XRay,
            last_opacities: [1.0; 6],
            last_show_slice: false,
        }
    }

    /// Upload all 6 extracted `AnatomyMeshSet` layers to GPU vertex/index buffers once per study.
    pub fn ensure_meshes(
        &mut self,
        device: &wgpu::Device,
        meshes: &AnatomyMeshSet,
        mesh_key: u64,
    ) {
        if self.uploaded_mesh_key == mesh_key {
            return;
        }
        self.world_half = meshes.world_half;
        for (i, layer_mesh) in meshes.layers.iter().enumerate() {
            self.layer_meshes[i] = upload_layer_mesh(device, layer_mesh);
        }
        self.uploaded_mesh_key = mesh_key;
    }

    /// Upload the active CT slice (`0 = Axial`, `1 = Coronal`, `2 = Sagittal`, lung window WC -600, WW 1500).
    pub fn ensure_slice_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vol: &Volume3d,
        vol_key: u64,
        slice_axis: u8,
        slice_norm: [f32; 3],
    ) {
        let axis = slice_axis.min(2);
        let idx = match axis {
            0 => ((slice_norm[2].clamp(0.0, 1.0) * vol.nz.saturating_sub(1) as f32).round() as usize)
                .min(vol.nz.saturating_sub(1)),
            1 => ((slice_norm[1].clamp(0.0, 1.0) * vol.ny.saturating_sub(1) as f32).round() as usize)
                .min(vol.ny.saturating_sub(1)),
            _ => ((slice_norm[0].clamp(0.0, 1.0) * vol.nx.saturating_sub(1) as f32).round() as usize)
                .min(vol.nx.saturating_sub(1)),
        };
        if self.uploaded_slice_key == (vol_key, axis, idx) && self.slice_bg.is_some() {
            return;
        }
        let low = -600.0 - 750.0;
        let inv_ww = 1.0 / 1500.0;
        let (w, h, rgba) = match axis {
            0 => {
                let w = vol.nx as u32;
                let h = vol.ny as u32;
                let plane = vol.nx * vol.ny;
                let slice = &vol.voxels[idx * plane..(idx + 1) * plane];
                let mut out = Vec::with_capacity(plane * 4);
                for &hu in slice {
                    let g = (((hu as f32 - low) * inv_ww).clamp(0.0, 1.0) * 255.0).round() as u8;
                    out.extend_from_slice(&[g, g, g, 255]);
                }
                (w, h, out)
            }
            1 => {
                let w = vol.nx as u32;
                let h = vol.nz as u32;
                let plane = vol.nx * vol.ny;
                let mut out = Vec::with_capacity((w * h * 4) as usize);
                for row in 0..vol.nz {
                    let z = vol.nz - 1 - row; // S -> I top-to-bottom
                    let row_off = z * plane + idx * vol.nx;
                    for x in 0..vol.nx {
                        let hu = vol.voxels[row_off + x];
                        let g = (((hu as f32 - low) * inv_ww).clamp(0.0, 1.0) * 255.0).round() as u8;
                        out.extend_from_slice(&[g, g, g, 255]);
                    }
                }
                (w, h, out)
            }
            _ => {
                let w = vol.ny as u32;
                let h = vol.nz as u32;
                let plane = vol.nx * vol.ny;
                let mut out = Vec::with_capacity((w * h * 4) as usize);
                for row in 0..vol.nz {
                    let z = vol.nz - 1 - row;
                    let z_off = z * plane;
                    for y in 0..vol.ny {
                        let hu = vol.voxels[z_off + y * vol.nx + idx];
                        let g = (((hu as f32 - low) * inv_ww).clamp(0.0, 1.0) * 255.0).round() as u8;
                        out.extend_from_slice(&[g, g, g, 255]);
                    }
                }
                (w, h, out)
            }
        };

        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quickdicom_3axis_slice_tex"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            tex.as_image_copy(),
            &rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            size,
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quickdicom_3axis_slice_bg"),
            layout: &self.slice_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.slice_sampler),
                },
            ],
        });
        self.slice_tex = Some(tex);
        self.slice_bg = Some(bg);
        self.uploaded_slice_key = (vol_key, axis, idx);
    }

    pub fn ensure_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.clamp(16, 4096);
        let h = height.clamp(16, 4096);
        if let Some(ref t) = self.targets
            && t.width == w
            && t.height == h
        {
            return;
        }
        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let msaa_color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quickdicom_msaa_color"),
            size,
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: INTERNAL_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let msaa_color_view = msaa_color.create_view(&wgpu::TextureViewDescriptor::default());

        let msaa_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quickdicom_msaa_depth"),
            size,
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let msaa_depth_view = msaa_depth.create_view(&wgpu::TextureViewDescriptor::default());

        let resolved_color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quickdicom_resolved_color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: INTERNAL_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let resolved_color_view = resolved_color.create_view(&wgpu::TextureViewDescriptor::default());

        let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quickdicom_blit_bg"),
            layout: &self.blit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&resolved_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
            ],
        });

        self.targets = Some(MsaaTargets {
            width: w,
            height: h,
            _msaa_color: msaa_color,
            msaa_color_view,
            _msaa_depth: msaa_depth,
            msaa_depth_view,
            resolved_color,
            resolved_color_view,
            blit_bg,
        });
    }

    pub fn update_params(
        &mut self,
        queue: &wgpu::Queue,
        params: &VolumeRenderParams,
        aspect: f32,
    ) {
        let vp = params.camera.view_proj(aspect.max(0.1));
        let eye = params.camera.eye();
        let target = glam::Vec3::from_array(params.camera.target);
        let forward = (target - eye).normalize_or_zero();
        let right = forward.cross(glam::Vec3::Y).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();

        let opacities = params.effective_layer_opacities();
        self.last_mode = params.visual_mode;
        self.last_opacities = opacities;
        self.last_show_slice = params.show_slice_planes;

        let (fx, fy, fz, f_active) = match params.focus_world {
            Some([x, y, z]) => (x, y, z, 1.0),
            None => (0.0, 0.0, 0.0, 0.0),
        };
        let slice_axis = params.slice_axis.min(2);
        let slice_coord_world = match slice_axis {
            0 => (params.slice_norm[2].clamp(0.0, 1.0) * 2.0 - 1.0) * self.world_half[1],
            1 => (1.0 - params.slice_norm[1].clamp(0.0, 1.0) * 2.0) * self.world_half[2],
            _ => (params.slice_norm[0].clamp(0.0, 1.0) * 2.0 - 1.0) * self.world_half[0],
        };
        let cut_plane = params.active_cut_plane(self.world_half);
        let scales = params.effective_part_scales();
        let mut part_scales = [[1.0f32; 4]; 16];
        for g in 0..16 {
            let b = g * 4;
            part_scales[g] = [scales[b], scales[b + 1], scales[b + 2], scales[b + 3]];
        }

        let mode_encoded =
            params.visual_mode.as_f32() + if params.light_backdrop { 0.5 } else { 0.0 };
        for i in 0..6 {
            let u = MeshUniforms {
                view_proj: vp.to_cols_array_2d(),
                cam_pos: [eye.x, eye.y, eye.z, mode_encoded],
                cam_right: [right.x, right.y, right.z, params.explode_factor.clamp(0.0, 1.0)],
                cam_up: [up.x, up.y, up.z, params.clip_depth.clamp(0.0, 0.92)],
                cam_forward: [forward.x, forward.y, forward.z, f_active],
                focus_and_op: [fx, fy, fz, opacities[i]],
                layer_and_slice: [
                    self.world_half[0],
                    self.world_half[1],
                    self.world_half[2],
                    slice_coord_world,
                ],
                palette_info: [
                    params.palette.as_f32(),
                    params.breath_phase.clamp(0.0, 1.0),
                    params.anim_time,
                    slice_axis as f32,
                ],
                cut_plane,
                part_scales,
            };
            queue.write_buffer(&self.layer_uniform_bufs[i], 0, bytemuck::bytes_of(&u));
        }
    }

    /// Record the 4x MSAA multi-layer scene render pass into the internal `resolved_color` texture.
    pub fn render_scene_msaa(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(ref targets) = self.targets else {
            return;
        };
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("quickdicom_msaa_scene_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.msaa_color_view,
                resolve_target: Some(&targets.resolved_color_view),
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.02,
                        g: 0.035,
                        b: 0.06,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Discard,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.msaa_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        // 1. Background surgical radial gradient
        rpass.set_pipeline(&self.bg_pipeline);
        rpass.set_bind_group(0, &self.layer_uniform_bgs[0], &[]);
        rpass.draw(0..3, 0..1);

        let draw_layer = |rpass: &mut wgpu::RenderPass<'_>,
                          pipeline: &wgpu::RenderPipeline,
                          layer: AnatomyLayer| {
            let idx = layer.index();
            if self.last_opacities[idx] <= 0.005 {
                return;
            }
            let Some(ref gpu) = self.layer_meshes[idx] else {
                return;
            };
            rpass.set_pipeline(pipeline);
            rpass.set_bind_group(0, &self.layer_uniform_bgs[idx], &[]);
            rpass.set_vertex_buffer(0, gpu.vbuf.slice(..));
            rpass.set_index_buffer(gpu.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..gpu.index_count, 0, 0..1);
        };

        match self.last_mode {
            VolumeVisualMode::XRay => {
                // Pass A: Crisp opaque anatomical cores (depth write ON).
                // When a normally translucent shell (Bone/Heart/Lung) is raised >= 82% (or Soloed),
                // promote it into the opaque depth-written pass so 100% renders bright & sculptural!
                draw_layer(&mut rpass, &self.opaque_pipeline, AnatomyLayer::Nodules);
                draw_layer(&mut rpass, &self.opaque_pipeline, AnatomyLayer::Vessels);
                draw_layer(&mut rpass, &self.opaque_pipeline, AnatomyLayer::Airways);
                for shell in [AnatomyLayer::Bone, AnatomyLayer::Heart, AnatomyLayer::Lung] {
                    if self.last_opacities[shell.index()] >= 0.82 {
                        draw_layer(&mut rpass, &self.opaque_pipeline, shell);
                    }
                }

                // Pass B: Translucent Fresnel glass shells (depth test ON, depth write OFF)
                // Order: Skeleton -> Heart -> Synchronized Slice Plane -> Crystal-clear Lung Shell
                if self.last_opacities[AnatomyLayer::Bone.index()] < 0.82 {
                    draw_layer(&mut rpass, &self.glass_pipeline, AnatomyLayer::Bone);
                }
                if self.last_opacities[AnatomyLayer::Heart.index()] < 0.82 {
                    draw_layer(&mut rpass, &self.glass_pipeline, AnatomyLayer::Heart);
                }
                if self.last_show_slice
                    && let Some(ref sbg) = self.slice_bg
                {
                    rpass.set_pipeline(&self.slice_pipeline);
                    rpass.set_bind_group(0, &self.layer_uniform_bgs[0], &[]);
                    rpass.set_bind_group(1, sbg, &[]);
                    rpass.draw(0..6, 0..1);
                }
                if self.last_opacities[AnatomyLayer::Lung.index()] < 0.82 {
                    draw_layer(&mut rpass, &self.glass_pipeline, AnatomyLayer::Lung);
                }
            }
            VolumeVisualMode::Realistic => {
                // Studio PBR solid anatomy with organic fleshy lung lobes (solid at >= 72%)
                draw_layer(&mut rpass, &self.opaque_pipeline, AnatomyLayer::Nodules);
                draw_layer(&mut rpass, &self.opaque_pipeline, AnatomyLayer::Vessels);
                draw_layer(&mut rpass, &self.opaque_pipeline, AnatomyLayer::Airways);
                draw_layer(&mut rpass, &self.opaque_pipeline, AnatomyLayer::Heart);
                draw_layer(&mut rpass, &self.opaque_pipeline, AnatomyLayer::Bone);
                if self.last_opacities[AnatomyLayer::Lung.index()] >= 0.72 {
                    draw_layer(&mut rpass, &self.opaque_pipeline, AnatomyLayer::Lung);
                }
                if self.last_show_slice
                    && let Some(ref sbg) = self.slice_bg
                {
                    rpass.set_pipeline(&self.slice_pipeline);
                    rpass.set_bind_group(0, &self.layer_uniform_bgs[0], &[]);
                    rpass.set_bind_group(1, sbg, &[]);
                    rpass.draw(0..6, 0..1);
                }
                if self.last_opacities[AnatomyLayer::Lung.index()] < 0.72 {
                    draw_layer(&mut rpass, &self.glass_pipeline, AnatomyLayer::Lung);
                }
            }
            VolumeVisualMode::Nebula => {
                // Luminous additive holographic glow + starlight point-cloud particles & scan wave
                for layer in [
                    AnatomyLayer::Bone,
                    AnatomyLayer::Heart,
                    AnatomyLayer::Lung,
                    AnatomyLayer::Airways,
                    AnatomyLayer::Vessels,
                    AnatomyLayer::Nodules,
                ] {
                    draw_layer(&mut rpass, &self.nebula_pipeline, layer);
                }
                if self.last_show_slice
                    && let Some(ref sbg) = self.slice_bg
                {
                    rpass.set_pipeline(&self.slice_pipeline);
                    rpass.set_bind_group(0, &self.layer_uniform_bgs[0], &[]);
                    rpass.set_bind_group(1, sbg, &[]);
                    rpass.draw(0..6, 0..1);
                }
                for layer in [
                    AnatomyLayer::Bone,
                    AnatomyLayer::Heart,
                    AnatomyLayer::Lung,
                    AnatomyLayer::Airways,
                    AnatomyLayer::Vessels,
                    AnatomyLayer::Nodules,
                ] {
                    let idx = layer.index();
                    if self.last_opacities[idx] <= 0.005 {
                        continue;
                    }
                    if let Some(ref gpu) = self.layer_meshes[idx]
                        && gpu.particle_count > 0
                    {
                        rpass.set_pipeline(&self.nebula_points_pipeline);
                        rpass.set_bind_group(0, &self.layer_uniform_bgs[idx], &[]);
                        rpass.set_vertex_buffer(0, gpu.pbuf.slice(..));
                        rpass.draw(0..6, 0..gpu.particle_count);
                    }
                }
            }
        }
    }

    /// Render the 4x MSAA scene and blit cleanly into an Iced viewport sub-rectangle.
    pub fn render_to_target(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
    ) {
        let Some(ref targets) = self.targets else {
            return;
        };
        self.render_scene_msaa(encoder);
        let mut blit_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("quickdicom_msaa_blit_pass"),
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
        blit_pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
        blit_pass.set_scissor_rect(x, y, w, h);
        blit_pass.set_pipeline(&self.blit_pipeline);
        blit_pass.set_bind_group(0, &targets.blit_bg, &[]);
        blit_pass.draw(0..3, 0..1);
    }
}

fn upload_layer_mesh(device: &wgpu::Device, mesh: &AnatomyLayerMesh) -> Option<GpuLayerBuffers> {
    if mesh.is_empty() {
        return None;
    }
    let verts: Vec<AnatomyGpuVertex> = mesh
        .positions
        .iter()
        .enumerate()
        .map(|(i, &pos)| {
            let normal = mesh.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
            let side = mesh.side_signs.get(i).copied().unwrap_or(0.0);
            let pid = mesh.part_ids.get(i).copied().unwrap_or(0) as f32;
            AnatomyGpuVertex {
                pos,
                normal,
                meta: [mesh.layer as f32, side, pid],
            }
        })
        .collect();

    let vbuf = create_init_buffer(
        device,
        &format!("quickdicom_mesh_vbuf_{}", mesh.layer),
        bytemuck::cast_slice(&verts),
        wgpu::BufferUsages::VERTEX,
    );
    let ibuf = create_init_buffer(
        device,
        &format!("quickdicom_mesh_ibuf_{}", mesh.layer),
        bytemuck::cast_slice(&mesh.indices),
        wgpu::BufferUsages::INDEX,
    );
    // Uniformly sample up to 16,000 starlight particles per layer for Nebula particle cloud
    let max_particles = if mesh.layer == 1 { 22_000usize } else { 14_000usize };
    let stride = (verts.len() / max_particles).max(1);
    let particles: Vec<AnatomyGpuVertex> = verts.iter().step_by(stride).copied().collect();
    let particle_count = particles.len() as u32;
    let pbuf = create_init_buffer(
        device,
        &format!("quickdicom_mesh_pbuf_{}", mesh.layer),
        bytemuck::cast_slice(&particles),
        wgpu::BufferUsages::VERTEX,
    );
    Some(GpuLayerBuffers {
        vbuf,
        ibuf,
        index_count: mesh.indices.len() as u32,
        pbuf,
        particle_count,
    })
}

fn create_init_buffer(
    device: &wgpu::Device,
    label: &str,
    data: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let aligned_len = ((data.len() + 3) & !3).max(4);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: aligned_len as u64,
        usage,
        mapped_at_creation: true,
    });
    {
        let mut view = buf.slice(..).get_mapped_range_mut();
        view[..data.len()].copy_from_slice(data);
    }
    buf.unmap();
    buf
}

/// Offscreen 4x MSAA WGPU rendering of a 6-layer `AnatomyMeshSet` (with optional live axial CT
/// slice plane) into an `RgbaImage`.
pub fn render_anatomy_meshes_offscreen(
    vol: &Volume3d,
    meshes: &AnatomyMeshSet,
    params: &VolumeRenderParams,
    width: u32,
    height: u32,
) -> Result<(RgbaImage, &'static str)> {
    let w = width.clamp(64, 2048);
    let h = height.clamp(64, 2048);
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
        label: Some("quickdicom_mesh_offscreen_device"),
        ..Default::default()
    }))
    .context("request wgpu device failed")?;

    let mut pipeline = MedicalMeshPipeline::new(&device, &queue, INTERNAL_FORMAT);
    pipeline.ensure_meshes(&device, meshes, 1);
    pipeline.ensure_targets(&device, w, h);
    if params.show_slice_planes {
        pipeline.ensure_slice_texture(
            &device,
            &queue,
            vol,
            1,
            params.slice_axis,
            params.slice_norm,
        );
    }
    pipeline.update_params(&queue, params, w as f32 / h as f32);

    let unpadded_bpr = w * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("quickdicom_mesh_readback"),
        size: (padded_bpr * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("quickdicom_mesh_offscreen_encoder"),
    });
    pipeline.render_scene_msaa(&mut encoder);
    let resolved = &pipeline
        .targets
        .as_ref()
        .expect("msaa targets initialized")
        .resolved_color;
    encoder.copy_texture_to_buffer(
        resolved.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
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
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        let row = &mapped[(y * padded_bpr) as usize..(y * padded_bpr + unpadded_bpr) as usize];
        for x in 0..w {
            let o = (x * 4) as usize;
            img.put_pixel(x, y, Rgba([row[o], row[o + 1], row[o + 2], row[o + 3]]));
        }
    }
    drop(mapped);
    readback.unmap();
    Ok((img, "wgpu-4x-msaa-mesh"))
}
