// QuickDICOM Real-Time 3D Volume Ray-Marching Shader (WGPU / WGSL)
// Shares Quick3D right-handed Y-up Camera3D convention:
//   +X = Patient Left (L), -X = Patient Right (R)
//   +Y = Patient Superior (S, Head), -Y = Patient Inferior (I, Feet)
//   +Z = Patient Anterior (A, Front), -Z = Patient Posterior (P, Back)

struct Uniforms {
    cam_pos: vec4<f32>,      // xyz = eye pos (normalized volume space), w = ortho_span
    cam_right: vec4<f32>,    // xyz = camera right basis, w = fov_tan (0 => ortho)
    cam_up: vec4<f32>,       // xyz = camera up basis, w = aspect
    cam_forward: vec4<f32>,  // xyz = camera forward basis, w = step_size
    volume_half: vec4<f32>,  // xyz = half physical extent normalized so max_dim = 1.0, w = clip_depth (0..1)
    volume_dims: vec4<f32>,  // xyz = (nx, ny, nz), w = quality_flag (0 = interactive, 1 = refined)
    hu_window: vec4<f32>,    // x = wl_shift, y = ww_scale, z = opacity_boost, w = preset_id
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
    // Map world (+X=L, +Y=S->Z_dicom, +Z=A->inv Y_dicom) into [0,1]^3 DICOM texture coords
    let u_x = (p.x + h.x) / (2.0 * h.x);
    let u_y = (h.z - p.z) / (2.0 * h.z);
    let u_z = (p.y + h.y) / (2.0 * h.y);
    return vec3<f32>(u_x, u_y, u_z);
}

fn sample_norm_hu(uvw: vec3<f32>) -> f32 {
    let raw = textureSampleLevel(vol_tex, vol_sampler, uvw, 0.0).r;
    // Apply interactive window shift / scale around neutral mapping
    return clamp((raw - 0.5) * u.hu_window.y + 0.5 + u.hu_window.x, 0.0, 1.0);
}

fn compute_gradient(uvw: vec3<f32>) -> vec3<f32> {
    let d = 1.0 / max(u.volume_dims.xyz, vec3<f32>(1.0));
    let gx = textureSampleLevel(vol_tex, vol_sampler, uvw + vec3<f32>(d.x, 0.0, 0.0), 0.0).r
           - textureSampleLevel(vol_tex, vol_sampler, uvw - vec3<f32>(d.x, 0.0, 0.0), 0.0).r;
    let gy_tex = textureSampleLevel(vol_tex, vol_sampler, uvw + vec3<f32>(0.0, d.y, 0.0), 0.0).r
               - textureSampleLevel(vol_tex, vol_sampler, uvw - vec3<f32>(0.0, d.y, 0.0), 0.0).r;
    let gz_tex = textureSampleLevel(vol_tex, vol_sampler, uvw + vec3<f32>(0.0, 0.0, d.z), 0.0).r
               - textureSampleLevel(vol_tex, vol_sampler, uvw - vec3<f32>(0.0, 0.0, d.z), 0.0).r;
    // Convert texture-space gradient back to world (+X=u_x, +Y=u_z, +Z=-u_y)
    return vec3<f32>(gx, gz_tex, -gy_tex);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Clinical dark slate-blue studio vignette background
    let bg_top = vec3<f32>(0.028, 0.044, 0.072);
    let bg_bot = vec3<f32>(0.058, 0.082, 0.125);
    let bg = mix(bg_top, bg_bot, in.uv.y);

    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    var ro: vec3<f32>;
    var rd: vec3<f32>;

    if (u.cam_right.w <= 0.0001) {
        // Orthographic projection (exact clinical scale)
        let span = u.cam_pos.w;
        ro = u.cam_pos.xyz
           + u.cam_right.xyz * (ndc.x * span * 0.5 * u.cam_up.w)
           + u.cam_up.xyz * (ndc.y * span * 0.5);
        rd = normalize(u.cam_forward.xyz);
    } else {
        // Perspective projection matching Quick3D Camera3D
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
        return vec4<f32>(bg, 1.0);
    }

    // Apply interactive front clip plane along camera view ray
    let clip_frac = clamp(u.volume_half.w, 0.0, 0.92);
    let t_start = hit.x + (hit.y - hit.x) * clip_frac;
    let t_end = hit.y;
    let step_len = max(u.cam_forward.w, 0.0025);

    // Interleaved gradient noise jitter removes wood-grain slicing artifacts
    let ign = fract(52.9829189 * fract(dot(in.pos.xy, vec2<f32>(0.06711056, 0.00583715))));
    var t = t_start + ign * step_len;

    let key_light = normalize(u.cam_right.xyz * 0.45 + u.cam_up.xyz * 0.62 - u.cam_forward.xyz * 0.65);
    let rim_light = normalize(-u.cam_right.xyz * 0.72 + u.cam_up.xyz * 0.25 + u.cam_forward.xyz * 0.55);

    var acc = vec4<f32>(0.0);
    let max_steps = select(260u, 520u, u.volume_dims.w > 0.5);

    for (var i: u32 = 0u; i < max_steps; i = i + 1u) {
        if (t >= t_end || acc.a >= 0.985) {
            break;
        }
        let p = ro + rd * t;
        let uvw = world_to_uvw(p);
        let hu_norm = sample_norm_hu(uvw);
        let tf = textureSampleLevel(tf_tex, tf_sampler, vec2<f32>(hu_norm, 0.5), 0.0);

        if (tf.a > 0.004) {
            let grad = compute_gradient(uvw);
            let gmag = length(grad);
            var shaded = tf.rgb * 0.72;
            if (gmag > 0.005) {
                let n = -grad / gmag;
                let ndotl = abs(dot(n, key_light));
                let rim = max(dot(n, rim_light), 0.0);
                let half_vec = normalize(key_light - rd);
                let spec = pow(abs(dot(n, half_vec)), 28.0) * 0.40;
                let diff = 0.25 + 0.78 * ndotl;
                shaded = min(
                    tf.rgb * diff + vec3<f32>(spec) + vec3<f32>(0.14, 0.18, 0.24) * rim * 0.55,
                    vec3<f32>(1.0)
                );
            }
            let alpha = 1.0 - pow(1.0 - clamp(tf.a * u.hu_window.z, 0.0, 0.99), step_len * 180.0);
            let w = (1.0 - acc.a) * alpha;
            acc = vec4<f32>(acc.rgb + shaded * w, acc.a + w);
        }
        t = t + step_len;
    }

    let final_rgb = acc.rgb + bg * (1.0 - acc.a);
    return vec4<f32>(final_rgb, 1.0);
}
