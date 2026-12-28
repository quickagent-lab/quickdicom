// QuickDICOM Anti-Aliased Real-Time 3D Volume Ray-Marching Shader (WGPU / WGSL)
// Features:
//   - R16Float 3D texture (zero 8-bit HU banding)
//   - Cubic-Hermite smoothstep voxel pre-filtering (eliminates coarse slice staircase artifacts)
//   - World-space isotropic central-difference gradients (physically accurate normals for anisotropic CT)
//   - 4x Rotated-Grid Super-Sampling (RGSS) anti-aliasing in refined mode + crisp 1x full-res 60fps drag
//   - Shares Quick3D right-handed Y-up Camera3D convention:
//     +X = Patient Left (L), +Y = Patient Superior (S), +Z = Patient Anterior (A)

struct Uniforms {
    cam_pos: vec4<f32>,      // xyz = eye pos (normalized volume space), w = ortho_span
    cam_right: vec4<f32>,    // xyz = camera right basis, w = fov_tan (0 => ortho)
    cam_up: vec4<f32>,       // xyz = camera up basis, w = aspect
    cam_forward: vec4<f32>,  // xyz = camera forward basis, w = step_size
    volume_half: vec4<f32>,  // xyz = half physical extent normalized so max_dim = 1.0, w = clip_depth (0..1)
    volume_dims: vec4<f32>,  // xyz = (nx, ny, nz), w = quality_flag (0 = interactive 60fps, 1 = refined 4x SSAA)
    hu_window: vec4<f32>,    // x = wl_shift, y = ww_scale, z = opacity_boost, w = reserved
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var vol_tex: texture_3d<f32>;
@group(0) @binding(2) var vol_sampler: sampler;
@group(0) @binding(3) var tf_tex: texture_2d<f32>;
@group(0) @binding(4) var tf_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn intersect_box(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let inv_d = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let tmax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    return vec2<f32>(max(tmin, 0.0), tmax);
}

fn world_to_uvw(p: vec3<f32>) -> vec3<f32> {
    let h = u.volume_half.xyz;
    let u_x = (p.x + h.x) / (2.0 * h.x);
    let u_y = (h.z - p.z) / (2.0 * h.z);
    let u_z = (p.y + h.y) / (2.0 * h.y);
    return vec3<f32>(u_x, u_y, u_z);
}

// Native hardware trilinear sample on pre-filtered R16Float 3D volume (continuous C1 derivatives!)
fn sample_raw_smooth(uvw: vec3<f32>) -> f32 {
    return textureSampleLevel(vol_tex, vol_sampler, uvw, 0.0).r;
}

fn sample_norm_hu(uvw: vec3<f32>) -> f32 {
    let raw = sample_raw_smooth(uvw);
    return clamp((raw - 0.5) * u.hu_window.y + 0.5 + u.hu_window.x, 0.0, 1.0);
}

// Isotropic world-space gradient: respects real physical (dx, dy, dz) anisotropy cleanly!
fn compute_gradient_world(p: vec3<f32>, eps: f32) -> vec3<f32> {
    let gx = sample_raw_smooth(world_to_uvw(p + vec3<f32>(eps, 0.0, 0.0)))
           - sample_raw_smooth(world_to_uvw(p - vec3<f32>(eps, 0.0, 0.0)));
    let gy = sample_raw_smooth(world_to_uvw(p + vec3<f32>(0.0, eps, 0.0)))
           - sample_raw_smooth(world_to_uvw(p - vec3<f32>(0.0, eps, 0.0)));
    let gz = sample_raw_smooth(world_to_uvw(p + vec3<f32>(0.0, 0.0, eps)))
           - sample_raw_smooth(world_to_uvw(p - vec3<f32>(0.0, 0.0, eps)));
    return vec3<f32>(gx, gy, gz);
}

fn trace_ray(uv: vec2<f32>, jitter_seed: vec2<f32>) -> vec3<f32> {
    let bg_top = vec3<f32>(0.028, 0.044, 0.072);
    let bg_bot = vec3<f32>(0.056, 0.078, 0.118);
    let bg = mix(bg_top, bg_bot, clamp(uv.y, 0.0, 1.0));

    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    var ro: vec3<f32>;
    var rd: vec3<f32>;

    if (u.cam_right.w <= 0.0001) {
        let span = u.cam_pos.w;
        ro = u.cam_pos.xyz
           + u.cam_right.xyz * (ndc.x * span * 0.5 * u.cam_up.w)
           + u.cam_up.xyz * (ndc.y * span * 0.5);
        rd = normalize(u.cam_forward.xyz);
    } else {
        let tan_half = u.cam_right.w;
        ro = u.cam_pos.xyz;
        rd = normalize(
            u.cam_forward.xyz
            + u.cam_right.xyz * (ndc.x * tan_half * u.cam_up.w)
            + u.cam_up.xyz * (ndc.y * tan_half)
        );
    }

    let bmin = -u.volume_half.xyz;
    let bmax = u.volume_half.xyz;
    let hit = intersect_box(ro, rd, bmin, bmax);
    if (hit.y <= hit.x) {
        return bg;
    }

    let clip_frac = clamp(u.volume_half.w, 0.0, 0.92);
    let t_start = hit.x + (hit.y - hit.x) * clip_frac;
    let t_end = hit.y;
    let step_len = max(u.cam_forward.w, 0.0018);

    // Interleaved gradient noise jitter removes wood-grain slicing artifacts
    let ign = fract(52.9829189 * fract(dot(jitter_seed, vec2<f32>(0.06711056, 0.00583715))));
    var t = t_start + ign * step_len;

    let key_light = normalize(u.cam_right.xyz * 0.44 + u.cam_up.xyz * 0.62 - u.cam_forward.xyz * 0.65);
    let fill_light = normalize(-u.cam_right.xyz * 0.55 - u.cam_up.xyz * 0.25 - u.cam_forward.xyz * 0.80);
    let rim_light = normalize(-u.cam_right.xyz * 0.72 + u.cam_up.xyz * 0.28 + u.cam_forward.xyz * 0.55);

    // Smooth world-space gradient span (~1.25 voxels) suppresses high-frequency voxel staircasing
    let grad_eps = max(min(u.volume_half.x, min(u.volume_half.y, u.volume_half.z)) * 0.055, 0.0085);

    var acc = vec4<f32>(0.0);
    let max_steps = select(360u, 840u, u.volume_dims.w > 0.5);

    for (var i: u32 = 0u; i < max_steps; i = i + 1u) {
        if (t >= t_end || acc.a >= 0.988) {
            break;
        }
        let p = ro + rd * t;
        let uvw = world_to_uvw(p);
        let hu_norm = sample_norm_hu(uvw);
        let tf = textureSampleLevel(tf_tex, tf_sampler, vec2<f32>(hu_norm, 0.5), 0.0);

        if (tf.a > 0.003) {
            let grad = compute_gradient_world(p, grad_eps);
            let gmag = length(grad);
            var shaded = tf.rgb * 0.70;
            if (gmag > 0.003) {
                let n = -grad / gmag;
                let ndotl = abs(dot(n, key_light));
                let fill = max(dot(n, fill_light), 0.0) * 0.24;
                let rim = pow(1.0 - abs(dot(n, -rd)), 2.2) * max(dot(n, rim_light), 0.15);
                let half_vec = normalize(key_light - rd);
                let spec = pow(abs(dot(n, half_vec)), 32.0) * 0.34;
                let diff = 0.24 + 0.74 * ndotl + fill;
                shaded = min(
                    tf.rgb * diff + vec3<f32>(spec) + vec3<f32>(0.18, 0.24, 0.32) * rim * 0.48,
                    vec3<f32>(1.0)
                );
            }
            let alpha = 1.0 - pow(1.0 - clamp(tf.a * u.hu_window.z, 0.0, 0.99), step_len * 185.0);
            let w = (1.0 - acc.a) * alpha;
            acc = vec4<f32>(acc.rgb + shaded * w, acc.a + w);
        }
        t = t + step_len;
    }

    return acc.rgb + bg * (1.0 - acc.a);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let duv_x = dpdx(in.uv);
    let duv_y = dpdy(in.uv);

    if (u.volume_dims.w > 0.5) {
        // 4x Rotated Grid Super-Sampling (RGSS) for razor-smooth anti-aliased edges
        let c0 = trace_ray(in.uv + duv_x * -0.375 + duv_y * -0.125, in.pos.xy + vec2<f32>(0.13, 0.29));
        let c1 = trace_ray(in.uv + duv_x *  0.125 + duv_y * -0.375, in.pos.xy + vec2<f32>(0.61, 0.17));
        let c2 = trace_ray(in.uv + duv_x *  0.375 + duv_y *  0.125, in.pos.xy + vec2<f32>(0.83, 0.71));
        let c3 = trace_ray(in.uv + duv_x * -0.125 + duv_y *  0.375, in.pos.xy + vec2<f32>(0.37, 0.89));
        return vec4<f32>((c0 + c1 + c2 + c3) * 0.25, 1.0);
    }

    let c = trace_ray(in.uv, in.pos.xy);
    return vec4<f32>(c, 1.0);
}
