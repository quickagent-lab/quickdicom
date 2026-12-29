// QuickDICOM Multi-Layer Anti-Aliased 3D Volume Ray-Marching Shader (WGPU / WGSL)
// Features:
//   - Rg16Float 3D texture: R = Gaussian-filtered 16-bit HU, G = Semantic Anatomy Layer (0..6)
//   - 3 visual modes:
//       0 = X-Ray / Fresnel Translucent Anatomy (translucent lungs/ribs + glowing vessels, airways & nodules)
//       1 = Realistic Cinematic Blinn-Phong Volume Rendering (clinical LUT)
//       2 = Nebula Luminous Density Glow (high-contrast additive/alpha point-cloud aesthetic)
//   - 6 independent anatomical layer opacities (Lung, Vessels, Airways, Heart, Bone, Nodules)
//   - Live Exploded View ("结构拆解") separating lungs, skeleton, heart & vessels smoothly
//   - Live MPR Slice Plane Overlay ("切面联动") synchronized with 2D Axial/Coronal/Sagittal views
//   - 4x Rotated-Grid Super-Sampling (RGSS) anti-aliasing in refined mode

struct Uniforms {
    cam_pos: vec4<f32>,        // xyz = eye pos, w = ortho_span
    cam_right: vec4<f32>,      // xyz = camera right basis, w = fov_tan (0 => ortho)
    cam_up: vec4<f32>,         // xyz = camera up basis, w = aspect
    cam_forward: vec4<f32>,    // xyz = camera forward basis, w = step_size
    volume_half: vec4<f32>,    // xyz = half physical extent (max_dim = 1.0), w = clip_depth
    volume_dims: vec4<f32>,    // xyz = (nx, ny, nz), w = quality_flag (0 = 60fps drag, 1 = 4x SSAA)
    hu_window: vec4<f32>,      // x = wl_shift, y = ww_scale, z = opacity_boost, w = visual_mode (0=XRay,1=Realistic,2=Nebula)
    layers_a: vec4<f32>,       // x = lung, y = vessels, z = airways, w = heart
    layers_b: vec4<f32>,       // x = bone, y = nodules, z = explode_factor (0..1), w = show_slice_planes (0/1)
    slice_norm: vec4<f32>,     // xyz = crosshair_norm (nx, ny, nz), w = selected_nodule_pulse
    focus_world: vec4<f32>,    // xyz = selected nodule world pos, w = active_flag (1 if selected)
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

fn in_unit_cube(uvw: vec3<f32>) -> bool {
    return all(uvw >= vec3<f32>(0.0)) && all(uvw <= vec3<f32>(1.0));
}

fn sample_vol(uvw: vec3<f32>) -> vec2<f32> {
    // Hardware trilinear on R (smooth 16-bit HU) + exact nearest texel load on G (zero cross-label halo!)
    let hu = textureSampleLevel(vol_tex, vol_sampler, uvw, 0.0).r;
    let dims = max(u.volume_dims.xyz, vec3<f32>(1.0));
    let coord = vec3<i32>(clamp(floor(uvw * dims), vec3<f32>(0.0), dims - vec3<f32>(1.0)));
    let lid = textureLoad(vol_tex, coord, 0).g;
    return vec2<f32>(hu, lid);
}

fn sample_hu_only(uvw: vec3<f32>) -> f32 {
    return textureSampleLevel(vol_tex, vol_sampler, uvw, 0.0).r;
}

// Sample anatomy with optional Exploded View displacement:
// - Bone shells shift slightly outward/posteriorly
// - Left & Right lungs gently spread laterally
// - Heart shifts anteriorly/inferiorly
// - Airways stay anchored at center so internal vasculature & nodules become unobstructed
fn sample_exploded_layer(p: vec3<f32>, explode: f32) -> vec2<f32> {
    if (explode <= 0.005) {
        let uvw = world_to_uvw(p);
        if (!in_unit_cube(uvw)) {
            return vec2<f32>(0.0, 0.0);
        }
        return sample_vol(uvw);
    }

    // Check high-priority central structures first (Airways, Nodules, Vessels)
    let side = select(-1.0, 1.0, p.x >= 0.0);

    // 1. Airways (anchored at center)
    let uvw_c = world_to_uvw(p);
    if (in_unit_cube(uvw_c)) {
        let s = sample_vol(uvw_c);
        let lid = u32(round(s.y));
        if (lid == 3u) {
            return s;
        }
    }

    // 2. Heart (shifted anteriorly +Z and slightly inferiorly -Y)
    let p_heart = p - vec3<f32>(0.02 * explode, -0.06 * explode, 0.16 * explode);
    let uvw_h = world_to_uvw(p_heart);
    if (in_unit_cube(uvw_h)) {
        let s = sample_vol(uvw_h);
        if (u32(round(s.y)) == 4u) {
            return s;
        }
    }

    // 3. Vessels & Nodules (mild lateral spread so they float cleanly between trachea & outer lung shell)
    let p_vess = p - vec3<f32>(side * 0.12 * explode, 0.0, 0.0);
    let uvw_v = world_to_uvw(p_vess);
    if (in_unit_cube(uvw_v)) {
        let s = sample_vol(uvw_v);
        let lid = u32(round(s.y));
        if (lid == 2u || lid == 6u) {
            return s;
        }
    }

    // 4. Lung outer shell (wider lateral spread)
    let p_lung = p - vec3<f32>(side * 0.24 * explode, 0.0, 0.0);
    let uvw_l = world_to_uvw(p_lung);
    if (in_unit_cube(uvw_l)) {
        let s = sample_vol(uvw_l);
        if (u32(round(s.y)) == 1u) {
            return s;
        }
    }

    // 5. Thoracic skeleton (retreats posteriorly -Z and slightly superiorly)
    let p_bone = p - vec3<f32>(0.0, 0.03 * explode, -0.18 * explode);
    let uvw_b = world_to_uvw(p_bone);
    if (in_unit_cube(uvw_b)) {
        let s = sample_vol(uvw_b);
        if (u32(round(s.y)) == 5u) {
            return s;
        }
    }

    return vec2<f32>(0.0, 0.0);
}

fn compute_gradient_world(p: vec3<f32>, eps: f32) -> vec3<f32> {
    let gx = sample_hu_only(world_to_uvw(p + vec3<f32>(eps, 0.0, 0.0)))
           - sample_hu_only(world_to_uvw(p - vec3<f32>(eps, 0.0, 0.0)));
    let gy = sample_hu_only(world_to_uvw(p + vec3<f32>(0.0, eps, 0.0)))
           - sample_hu_only(world_to_uvw(p - vec3<f32>(0.0, eps, 0.0)));
    let gz = sample_hu_only(world_to_uvw(p + vec3<f32>(0.0, 0.0, eps)))
           - sample_hu_only(world_to_uvw(p - vec3<f32>(0.0, 0.0, eps)));
    return vec3<f32>(gx, gy, gz);
}

fn layer_opacity(lid: u32) -> f32 {
    if (lid == 1u) { return u.layers_a.x; } // Lung
    if (lid == 2u) { return u.layers_a.y; } // Vessels
    if (lid == 3u) { return u.layers_a.z; } // Airways
    if (lid == 4u) { return u.layers_a.w; } // Heart
    if (lid == 5u) { return u.layers_b.x; } // Bone
    if (lid == 6u) { return u.layers_b.y; } // Nodules
    return 0.0;
}

fn trace_ray(uv: vec2<f32>, jitter_seed: vec2<f32>) -> vec3<f32> {
    // Deep clinical dark-teal radial vignette background
    let d_center = length(uv - vec2<f32>(0.5, 0.48));
    let bg_inner = vec3<f32>(0.036, 0.058, 0.088);
    let bg_outer = vec3<f32>(0.016, 0.025, 0.042);
    let bg = mix(bg_inner, bg_outer, smoothstep(0.05, 0.85, d_center));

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

    let explode = clamp(u.layers_b.z, 0.0, 1.0);
    let pad = vec3<f32>(0.28 * explode, 0.08 * explode, 0.22 * explode);
    let bmin = -u.volume_half.xyz - pad;
    let bmax = u.volume_half.xyz + pad;
    let hit = intersect_box(ro, rd, bmin, bmax);
    if (hit.y <= hit.x) {
        return bg;
    }

    let clip_frac = clamp(u.volume_half.w, 0.0, 0.92);
    let t_start = hit.x + (hit.y - hit.x) * clip_frac;
    let t_end = hit.y;
    let step_len = max(u.cam_forward.w, 0.0020);
    let mode = u32(round(u.hu_window.w)); // 0 = XRay/Fresnel, 1 = Realistic, 2 = Nebula

    let ign = fract(52.9829189 * fract(dot(jitter_seed, vec2<f32>(0.06711056, 0.00583715))));
    var t = t_start + ign * step_len;

    let key_light = normalize(u.cam_right.xyz * 0.42 + u.cam_up.xyz * 0.60 - u.cam_forward.xyz * 0.68);
    let fill_light = normalize(-u.cam_right.xyz * 0.55 - u.cam_up.xyz * 0.25 - u.cam_forward.xyz * 0.80);
    let rim_light = normalize(-u.cam_right.xyz * 0.70 + u.cam_up.xyz * 0.30 + u.cam_forward.xyz * 0.55);
    let grad_eps = max(min(u.volume_half.x, min(u.volume_half.y, u.volume_half.z)) * 0.042, 0.0065);

    // Optional MPR synchronized Axial slice plane coordinate in world space
    let show_slices = u.layers_b.w > 0.5;
    let axial_y = (u.slice_norm.z * 2.0 - 1.0) * u.volume_half.y;

    var acc = vec4<f32>(0.0);
    let max_steps = select(340u, 760u, u.volume_dims.w > 0.5);

    for (var i: u32 = 0u; i < max_steps; i = i + 1u) {
        if (t >= t_end || acc.a >= 0.988) {
            break;
        }
        let p = ro + rd * t;

        // Optional translucent MPR axial cutting plane visualization ("切面联动")
        if (show_slices && abs(p.y - axial_y) < step_len * 0.65) {
            if (abs(p.x) < u.volume_half.x * 0.98 && abs(p.z) < u.volume_half.z * 0.98) {
                let edge = max(abs(p.x) / u.volume_half.x, abs(p.z) / u.volume_half.z);
                let is_border = smoothstep(0.93, 0.98, edge);
                let plane_col = mix(vec3<f32>(0.18, 0.82, 0.76), vec3<f32>(0.45, 0.96, 0.90), is_border);
                let plane_a = mix(0.055, 0.32, is_border);
                let wp = (1.0 - acc.a) * plane_a;
                acc = vec4<f32>(acc.rgb + plane_col * wp, acc.a + wp);
            }
        }

        let sample_rg = sample_exploded_layer(p, explode);
        let hu_raw = sample_rg.x;
        let lid = u32(round(sample_rg.y));

        if (mode == 1u) {
            // ── Mode 1: Realistic Cinematic Volume Rendering (R16Float + 1D Clinical LUT) ──
            let hu_norm = clamp((hu_raw - 0.5) * u.hu_window.y + 0.5 + u.hu_window.x, 0.0, 1.0);
            let tf = textureSampleLevel(tf_tex, tf_sampler, vec2<f32>(hu_norm, 0.5), 0.0);
            let lop = select(1.0, layer_opacity(lid), lid >= 1u && lid <= 6u);
            let eff_a = tf.a * lop;
            if (eff_a > 0.003) {
                let grad = compute_gradient_world(p, grad_eps);
                let gmag = length(grad);
                var shaded = tf.rgb * 0.72;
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
                // Highlight nodules gently even in Realistic mode when enabled
                if (lid == 6u && u.layers_b.y > 0.05) {
                    shaded = mix(shaded, vec3<f32>(1.0, 0.76, 0.18), 0.72);
                }
                let alpha = 1.0 - pow(1.0 - clamp(eff_a * u.hu_window.z, 0.0, 0.99), step_len * 185.0);
                let w = (1.0 - acc.a) * alpha;
                acc = vec4<f32>(acc.rgb + shaded * w, acc.a + w);
            }
        } else {
            // ── Mode 0 (X-Ray / Fresnel Translucent Anatomy) & Mode 2 (Nebula Glow) ──
            let lop = layer_opacity(lid);
            if (lid >= 1u && lid <= 6u && lop > 0.005) {
                let grad = compute_gradient_world(p, grad_eps);
                let gmag = length(grad);
                let has_normal = gmag > 0.0025;
                let n = select(vec3<f32>(0.0, 1.0, 0.0), -grad / max(gmag, 1e-5), has_normal);
                let ndotv = abs(dot(n, -rd));
                let fresnel = pow(1.0 - ndotv, 1.85);
                let ndotl = abs(dot(n, key_light));
                let half_vec = normalize(key_light - rd);
                let spec = pow(abs(dot(n, half_vec)), 28.0);

                var col = vec3<f32>(0.0);
                var density = 0.0;

                if (lid == 1u) {
                    // Lung lobes: silky translucent blue-cyan X-ray shell (Fresnel rim glow!)
                    col = mix(vec3<f32>(0.14, 0.36, 0.58), vec3<f32>(0.42, 0.80, 1.0), fresnel);
                    let edge_boost = select(0.14, 0.06 + fresnel * 1.55, has_normal);
                    density = lop * edge_boost * select(0.048, 0.085, mode == 2u);
                } else if (lid == 2u) {
                    // Pulmonary vascular tree: luminous cyan-turquoise branching corals
                    let base = vec3<f32>(0.14, 0.82, 0.88);
                    col = base * (0.48 + 0.62 * ndotl) + vec3<f32>(0.42, 0.96, 1.0) * (fresnel * 0.45 + spec * 0.40);
                    density = lop * select(0.46, 0.58, mode == 2u);
                } else if (lid == 3u) {
                    // Trachea & bronchi: crisp pearlescent white airway tree
                    let base = vec3<f32>(0.88, 0.94, 0.99);
                    col = base * (0.50 + 0.55 * ndotl) + vec3<f32>(1.0) * (spec * 0.48 + fresnel * 0.25);
                    density = lop * select(0.48, 0.52, mode == 2u);
                } else if (lid == 4u) {
                    // Heart & great vessels: subtle translucent crimson silhouette
                    let base = vec3<f32>(0.82, 0.28, 0.34);
                    col = mix(base * (0.38 + 0.48 * ndotl), vec3<f32>(0.96, 0.46, 0.52), fresnel * 0.55);
                    density = lop * (0.032 + fresnel * 0.14);
                } else if (lid == 5u) {
                    // Thoracic skeleton: ghosted cool silver-blue Fresnel contour (never hides lungs!)
                    let base = vec3<f32>(0.52, 0.62, 0.76);
                    col = mix(base * (0.32 + 0.52 * ndotl), vec3<f32>(0.82, 0.90, 0.98), fresnel * 0.70);
                    density = lop * (0.025 + fresnel * 0.16);
                } else if (lid == 6u) {
                    // Pulmonary nodules: glowing golden-amber beacons (always unmistakable!)
                    let is_focused = u.focus_world.w > 0.5
                        && length(p - u.focus_world.xyz) < 0.085;
                    let core = select(vec3<f32>(1.0, 0.72, 0.14), vec3<f32>(1.0, 0.88, 0.32), is_focused);
                    col = core * (0.72 + 0.45 * ndotl) + vec3<f32>(1.0, 0.95, 0.68) * (spec * 0.55 + fresnel * 0.35);
                    density = lop * select(0.82, 0.98, is_focused);
                }

                if (mode == 2u) {
                    // Nebula mode: subtle starlight sparkle modulation + luminous additive-like glow
                    let sparkle = fract(sin(dot(floor(p * 115.0), vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);
                    let boost = mix(0.65, 1.55, smoothstep(0.72, 0.98, sparkle));
                    col = min(col * boost * 1.18, vec3<f32>(1.35));
                }

                let alpha = 1.0 - pow(1.0 - clamp(density * u.hu_window.z, 0.0, 0.99), step_len * 180.0);
                let w = (1.0 - acc.a) * alpha;
                acc = vec4<f32>(acc.rgb + min(col, vec3<f32>(1.0)) * w, acc.a + w);
            }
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
        let c0 = trace_ray(in.uv + duv_x * -0.375 + duv_y * -0.125, in.pos.xy + vec2<f32>(0.13, 0.29));
        let c1 = trace_ray(in.uv + duv_x *  0.125 + duv_y * -0.375, in.pos.xy + vec2<f32>(0.61, 0.17));
        let c2 = trace_ray(in.uv + duv_x *  0.375 + duv_y *  0.125, in.pos.xy + vec2<f32>(0.83, 0.71));
        let c3 = trace_ray(in.uv + duv_x * -0.125 + duv_y *  0.375, in.pos.xy + vec2<f32>(0.37, 0.89));
        return vec4<f32>((c0 + c1 + c2 + c3) * 0.25, 1.0);
    }

    let c = trace_ray(in.uv, in.pos.xy);
    return vec4<f32>(c, 1.0);
}
