// QuickDICOM WGPU 27 4x MSAA Multi-Layer Smooth Anatomical Mesh Shader
// Supports 3 visual modes (XRay Fresnel Glass, Realistic Studio PBR, Nebula Hologram)
// x 3 signature color palettes (ClinicalCoral, EmeraldMicro, ClassicCyan),
// GPU-accelerated Exploded View ("结构拆解"), and Synchronized Axial CT Slice Plane ("切面联动").

struct MeshUniforms {
    view_proj: mat4x4<f32>,
    // xyz = camera eye, w = visual_mode (0 = XRay, 1 = Realistic, 2 = Nebula)
    cam_pos: vec4<f32>,
    // xyz = camera right, w = explode_factor (0..1)
    cam_right: vec4<f32>,
    // xyz = camera up, w = clip_depth (0..1)
    cam_up: vec4<f32>,
    // xyz = camera forward, w = focus_active (0 or 1)
    cam_forward: vec4<f32>,
    // xyz = selected nodule world pos, w = layer_opacity
    focus_and_op: vec4<f32>,
    // xyz = world_half (x, y, z), w = active slice coordinate along slice_axis
    layer_and_slice: vec4<f32>,
    // x = palette (0..2), y = breath_phase (0..1), z = anim_time (sec), w = slice_axis (0=Ax, 1=Cor, 2=Sag)
    palette_info: vec4<f32>,
    // Arbitrary slice-clip plane: dot(cut_plane.xyz, world_pos) + cut_plane.w > 0 -> discard
    cut_plane: vec4<f32>,
    // Per-part dynamic opacity/visibility multiplier (`0..=63`)
    part_scales: array<vec4<f32>, 16>,
};

fn part_scale_at(pid: u32) -> f32 {
    if (pid == 0u || pid >= 64u) {
        return 1.0;
    }
    let v = u.part_scales[pid >> 2u];
    let lane = pid & 3u;
    if (lane == 0u) {
        return v.x;
    } else if (lane == 1u) {
        return v.y;
    } else if (lane == 2u) {
        return v.z;
    }
    return v.w;
}

@group(0) @binding(0)
var<uniform> u: MeshUniforms;

// ── Background Surgical Graphite Vignette Pass ───────────────────────────────

struct BgOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bg(@builtin(vertex_index) idx: u32) -> BgOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    var out: BgOut;
    out.pos = vec4<f32>(p[idx], 0.9999, 1.0);
    out.uv = vec2<f32>(p[idx].x * 0.5 + 0.5, 0.5 - p[idx].y * 0.5);
    return out;
}

@fragment
fn fs_bg(in: BgOut) -> @location(0) vec4<f32> {
    let d = length(in.uv - vec2<f32>(0.5, 0.48));
    let mode = floor(u.cam_pos.w + 0.1);
    let light_bg = fract(u.cam_pos.w + 0.01) > 0.2;
    let pal = u.palette_info.x;

    if (light_bg) {
        // High-key medical atlas studio pure-white cyclorama with ultra-subtle soft vignette
        let t = smoothstep(0.0, 0.95, d);
        let col = mix(vec3<f32>(0.995, 0.996, 0.998), vec3<f32>(0.935, 0.945, 0.962), t);
        return vec4<f32>(col, 1.0);
    }

    // QuickDICOM neutral surgical graphite backdrop (distinct from navy-blue web clones)
    var center = vec3<f32>(0.072, 0.080, 0.094);
    var edge   = vec3<f32>(0.028, 0.032, 0.038);
    if (pal > 1.5) {
        // ClassicCyan deep slate-navy
        center = vec3<f32>(0.055, 0.090, 0.145);
        edge   = vec3<f32>(0.020, 0.032, 0.055);
    } else if (pal > 0.5) {
        // EmeraldMicro dark obsidian-jade tint
        center = vec3<f32>(0.046, 0.076, 0.074);
        edge   = vec3<f32>(0.018, 0.028, 0.030);
    }

    if (mode > 1.5) {
        center = center * 0.62;
        edge = edge * 0.55;
    } else if (mode > 0.5) {
        center = vec3<f32>(0.096, 0.104, 0.118);
        edge   = vec3<f32>(0.034, 0.038, 0.044);
    }
    let t = smoothstep(0.0, 0.85, d);
    let col = mix(center, edge, t);
    return vec4<f32>(col, 1.0);
}

// ── 3D Anatomical Mesh Vertex & Fragment Shader ──────────────────────────────

struct MeshIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tag: vec3<f32>, // x = layer_id (1..6), y = side_sign (-1, 0, +1), z = part_id (0..63)
};

struct MeshOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) layer_id: f32,
    @location(3) part_scale: f32,
    @location(4) local_pos: vec3<f32>,
    @location(5) side_sign: f32,
};

fn explode_offset(layer_id: i32, side_sign: f32, explode: f32) -> vec3<f32> {
    if (explode <= 0.001) {
        return vec3<f32>(0.0);
    }
    if (layer_id == 1) {
        return vec3<f32>(side_sign * 0.24 * explode, 0.0, 0.02 * explode);
    } else if (layer_id == 2 || layer_id == 6) {
        return vec3<f32>(side_sign * 0.12 * explode, 0.0, 0.05 * explode);
    } else if (layer_id == 3) {
        return vec3<f32>(0.0, 0.09 * explode, 0.02 * explode);
    } else if (layer_id == 4) {
        return vec3<f32>(0.02 * explode, -0.08 * explode, 0.14 * explode);
    } else if (layer_id == 5) {
        return vec3<f32>(0.0, 0.01 * explode, -0.20 * explode);
    }
    return vec3<f32>(0.0);
}

fn breath_offset(pos: vec3<f32>, layer_id: i32, breath: f32) -> vec3<f32> {
    if (breath <= 0.0001) {
        return vec3<f32>(0.0);
    }
    var weight = 0.0;
    if (layer_id == 1 || layer_id == 2 || layer_id == 6) {
        weight = 1.0;
    } else if (layer_id == 3) {
        weight = 0.65;
    } else if (layer_id == 4) {
        weight = 0.35;
    }
    if (weight <= 0.0) {
        return vec3<f32>(0.0);
    }
    let q = clamp((0.45 - pos.y) / 0.90, 0.0, 1.0);
    return breath * weight * vec3<f32>(pos.x * 0.036, -q * q * 0.044, pos.z * 0.052);
}

@vertex
fn vs_mesh(in: MeshIn) -> MeshOut {
    let lid = i32(round(in.tag.x));
    let p_scale = part_scale_at(u32(max(round(in.tag.z), 0.0)));
    let b_off = breath_offset(in.pos, lid, u.palette_info.y);
    let e_off = explode_offset(lid, in.tag.y, u.cam_right.w);
    let wp = in.pos + b_off + e_off;
    var out: MeshOut;
    if (p_scale <= 0.005) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    } else {
        out.clip_pos = u.view_proj * vec4<f32>(wp, 1.0);
    }
    out.world_pos = wp;
    out.world_normal = normalize(in.normal);
    out.layer_id = in.tag.x;
    out.part_scale = p_scale;
    out.local_pos = in.pos;
    out.side_sign = in.tag.y;
    return out;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// ── UV-Free 3D Procedural Biological Tissue & Cartilage Micro-Relief ─────────

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q = q + dot(q, q.yxz + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn hash33(p: vec3<f32>) -> vec3<f32> {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q = q + dot(q, q.yxz + 33.33);
    return fract((q.xxy + q.yxx) * q.zyx);
}

fn vnoise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

fn fbm3(p: vec3<f32>) -> f32 {
    var v = 0.0;
    var amp = 0.5;
    var q = p;
    for (var i = 0; i < 4; i = i + 1) {
        v = v + amp * vnoise3(q);
        q = q * 2.06 + vec3<f32>(13.7, -9.2, 5.4);
        amp = amp * 0.5;
    }
    return v;
}

// 3D Cellular Voronoi (returns x = F1 cell center distance, y = F2 - F1 polygonal lobule edge)
fn worley3(p: vec3<f32>) -> vec2<f32> {
    let n = floor(p);
    let f = fract(p);
    var f1 = 8.0;
    var f2 = 8.0;
    for (var z = -1; z <= 1; z = z + 1) {
        for (var y = -1; y <= 1; y = y + 1) {
            for (var x = -1; x <= 1; x = x + 1) {
                let g = vec3<f32>(f32(x), f32(y), f32(z));
                let o = hash33(n + g);
                let r = g + o - f;
                let d = dot(r, r);
                if (d < f1) {
                    f2 = f1;
                    f1 = d;
                } else if (d < f2) {
                    f2 = d;
                }
            }
        }
    }
    let d1 = sqrt(f1);
    let d2 = sqrt(f2);
    return vec2<f32>(d1, d2 - d1);
}

fn lung_fissure_dist(lp: vec3<f32>, world_half: vec3<f32>, side_sign: f32) -> f32 {
    let np = lp / max(world_half, vec3<f32>(0.01));
    let warp = (vnoise3(lp * 12.0) - 0.5) * 0.024;
    let ax = abs(np.x);
    let lat_dip = max(ax - 0.20, 0.0);
    if (side_sign < 0.0) {
        // Right lung: gently arched horizontal fissure dipping naturally toward lateral costal edge
        let y_h = 0.14 - 0.26 * lat_dip * lat_dip - 0.14 * lat_dip - 0.08 * max(-np.z, 0.0) + warp;
        return abs(np.y - y_h);
    } else {
        // Left lung: graceful oblique fissure sweeping downward laterally
        let y_o = 0.15 - 0.28 * lat_dip * lat_dip - 0.16 * lat_dip - 0.12 * (np.z - 0.12) + warp;
        return abs(np.y - y_o);
    }
}

fn lung_micro_height(lp: vec3<f32>, world_half: vec3<f32>, side_sign: f32) -> f32 {
    let p = lp * 10.0;
    // Subtle taut visceral pleural micro-undulation (avoid lumpy cauliflower relief)
    let macro_u = fbm3(p * 1.15) * 0.22;
    let fine_u  = vnoise3(p * 6.5) * 0.20 + vnoise3(p * 17.5) * 0.14;
    let df = lung_fissure_dist(lp, world_half, side_sign);
    let groove = (1.0 - smoothstep(0.0010, 0.0065, df)) * 0.22;
    return macro_u + fine_u - groove;
}

fn trachea_ring_eval(lp: vec3<f32>) -> vec2<f32> {
    // Align rings perpendicular to vertical trachea and ~42-deg diverging main bronchi
    let bronchus_t = smoothstep(0.028, 0.078, abs(lp.x));
    let axis_coord = mix(lp.y, lp.y * 0.62 - abs(lp.x) * 0.78, bronchus_t);
    let wobble = (vnoise3(lp * 20.0) - 0.5) * 0.85;
    let phase = axis_coord * 365.0 + wobble;
    let s = 0.5 + 0.5 * sin(phase);
    let ridge = pow(s, 0.45); // wide plump pearlescent C-cartilage bands with narrow delicate grooves
    let fiber = vnoise3(vec3<f32>(lp.x * 64.0, lp.y * 18.0, lp.z * 64.0));
    let height = ridge * 0.86 + fiber * 0.14;
    return vec2<f32>(ridge, height);
}

fn perturb_normal_from_grad(N: vec3<f32>, grad: vec3<f32>, strength: f32) -> vec3<f32> {
    let surf_grad = grad - N * dot(grad, N);
    return normalize(N - surf_grad * strength);
}

@fragment
fn fs_mesh(in: MeshOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    if (abs(u.cut_plane.x) + abs(u.cut_plane.y) + abs(u.cut_plane.z) > 0.001) {
        if (dot(u.cut_plane.xyz, in.world_pos) + u.cut_plane.w > 0.002) {
            discard;
        }
    }
    let clip_d = u.cam_up.w;
    if (clip_d > 0.005) {
        let proj = dot(in.world_pos, -u.cam_forward.xyz);
        let cut_plane = 0.52 - clip_d * 1.04;
        if (proj > cut_plane) {
            discard;
        }
    }

    let layer_op = u.focus_and_op.w * clamp(in.part_scale, 0.0, 1.0);
    if (layer_op <= 0.005) {
        discard;
    }

    let lid = i32(round(in.layer_id));
    let mode = floor(u.cam_pos.w + 0.1);
    let light_bg = fract(u.cam_pos.w + 0.01) > 0.2;
    let pal = u.palette_info.x;

    var N = normalize(in.world_normal);
    if (!is_front) {
        N = -N;
    }
    let V = normalize(u.cam_pos.xyz - in.world_pos);
    let ndotv = clamp(dot(N, V), 0.0, 1.0);

    let L_key  = normalize(-u.cam_forward.xyz * 0.68 + u.cam_right.xyz * 0.44 + u.cam_up.xyz * 0.58);
    let L_fill = normalize(-u.cam_forward.xyz * 0.45 - u.cam_right.xyz * 0.72 - u.cam_up.xyz * 0.25);
    let L_rim  = normalize( u.cam_forward.xyz * 0.55 + u.cam_up.xyz * 0.80);

    let diff_key  = max(dot(N, L_key), 0.0);
    let diff_fill = max(dot(N, L_fill), 0.0);
    let wrap_key  = clamp(dot(N, L_key) * 0.55 + 0.45, 0.0, 1.0);
    let H_key     = normalize(L_key + V);
    let spec_36   = pow(max(dot(N, H_key), 0.0), 36.0);
    let spec_18   = pow(max(dot(N, H_key), 0.0), 18.0);
    let rim_top   = pow(1.0 - ndotv, 2.2) * (0.45 + 0.55 * max(dot(N, L_rim), 0.0));
    let depth_rel = clamp(dot(in.world_pos, -u.cam_forward.xyz) * 0.9 + 0.55, 0.25, 1.15);

    // ── MODE 2: NEBULA (Holographic Starlight Additive) ──────────────────────
    if (mode > 1.5) {
        var col = vec3<f32>(0.72, 0.82, 0.94);
        var power = 2.0;
        var base_fill = 0.05;
        if (lid == 1) {
            col = select(
                select(vec3<f32>(0.68, 0.78, 0.92), vec3<f32>(0.24, 0.82, 0.68), pal > 0.5),
                vec3<f32>(0.24, 0.62, 1.00),
                pal > 1.5
            );
            power = 2.5;
            base_fill = 0.025;
        } else if (lid == 2) {
            col = select(
                select(vec3<f32>(0.98, 0.30, 0.44), vec3<f32>(0.10, 0.92, 0.64), pal > 0.5),
                vec3<f32>(0.12, 0.88, 0.92),
                pal > 1.5
            );
            power = 1.6;
            base_fill = 0.11;
        } else if (lid == 3) {
            col = vec3<f32>(0.92, 0.90, 0.86);
            power = 1.7;
            base_fill = 0.11;
        } else if (lid == 4) {
            col = select(vec3<f32>(0.72, 0.28, 0.68), vec3<f32>(0.96, 0.30, 0.52), pal > 0.5);
            power = 2.0;
            base_fill = 0.06;
        } else if (lid == 5) {
            col = vec3<f32>(0.54, 0.60, 0.72);
            power = 2.4;
            base_fill = 0.02;
        } else if (lid == 6) {
            col = select(
                select(vec3<f32>(0.10, 1.00, 0.65), vec3<f32>(1.00, 0.38, 0.52), pal > 0.5),
                vec3<f32>(1.00, 0.80, 0.20),
                pal > 1.5
            );
            power = 1.1;
            base_fill = 0.58;
        }
        let fres = pow(1.0 - ndotv, power);
        let wave_y = 0.42 * sin(u.palette_info.z * 1.15);
        let dy = in.world_pos.y - wave_y;
        let scan = exp(-dy * dy * 42.0);
        let solid_t = smoothstep(0.50, 0.98, layer_op);
        let glow = (base_fill * (0.45 + 0.95 * solid_t) + fres * (0.24 + 0.28 * solid_t) + scan * 0.08)
            * (0.58 + 0.42 * depth_rel);
        let max_a = select(mix(0.36, 0.82, solid_t), 0.90, lid == 6);
        let alpha = clamp(glow * layer_op, 0.0, max_a);
        return vec4<f32>((col + vec3<f32>(0.14, 0.72, 0.88) * scan * 0.28) * (0.68 + 0.36 * fres + 0.28 * solid_t), alpha);
    }

    // ── MODE 1: REALISTIC (Photorealistic Biological Anatomy PBR) ────────────
    if (mode > 0.5) {
        let lp = in.local_pos;
        let wh = u.layer_and_slice.xyz;
        let studio_boost = select(1.0, 1.16, light_bg);

        if (lid == 1) {
            // Photorealistic Fleshy Lung Parenchyma:
            // 3D secondary lobule network + venous/anthracotic mottling + interlobar fissure +
            // 3D tangent-projected micro-bump + warm SSS wrap + wet pleural clearcoat!
            let solid_t = smoothstep(0.32, 0.78, layer_op);
            let p = lp * 10.0;

            // Multi-scale biological pigmentation (taut satin pleura + delicate mottling)
            let mottle_broad = fbm3(p * 0.82 + vec3<f32>(2.1, -1.3, 4.7));
            let mottle_mid   = fbm3(p * 2.25 + vec3<f32>(-5.4, 3.2, 1.8));
            let mottle_fine  = fbm3(p * 6.0  + vec3<f32>(7.2, -2.9, -3.1));
            let lobule       = worley3(p * 4.2);
            let septa_net    = 1.0 - smoothstep(0.015, 0.12, lobule.y); // hairline polygonal lobular borders
            let capillary    = 1.0 - smoothstep(0.00, 0.065, abs(fbm3(p * 4.8) - 0.5));
            let speck        = smoothstep(0.79, 0.94, vnoise3(p * 13.0)) * smoothstep(0.48, 0.78, mottle_mid);

            // Razor-thin curved anatomical interlobar fissure crease
            let df = lung_fissure_dist(lp, wh, in.side_sign);
            let fissure_line = 1.0 - smoothstep(0.0010, 0.0052, df);
            let fissure_ao   = 1.0 - smoothstep(0.0020, 0.022, df) * 0.22;

            // Base fleshy parenchyma tones matching anatomical medical atlas photography
            let flesh_light = vec3<f32>(0.94, 0.65, 0.61); // creamy salmon-peach highlight
            let flesh_mid   = vec3<f32>(0.80, 0.39, 0.41); // classic pulmonary pink-rose
            let flesh_deep  = vec3<f32>(0.48, 0.18, 0.21); // rich venous berry-maroon mottling
            let carbon_tint = vec3<f32>(0.22, 0.13, 0.14); // subtle anthracotic septal flecks

            var albedo = mix(flesh_deep, flesh_mid, smoothstep(0.22, 0.66, mottle_broad));
            albedo = mix(albedo, flesh_light, smoothstep(0.44, 0.80, mottle_mid) * 0.64);
            albedo = albedo * (0.92 + 0.16 * mottle_fine);
            // Delicate lobular borders & fine subpleural capillary mottling
            albedo = mix(albedo, flesh_deep * 0.84, septa_net * 0.20 + capillary * 0.18);
            albedo = mix(albedo, carbon_tint, speck * 0.48);
            // Hair-fine interlobar fissure seam
            albedo = mix(albedo * fissure_ao, vec3<f32>(0.18, 0.07, 0.08), fissure_line * 0.68);

            // Delicate 3D analytical surface-gradient bump (preserves taut smooth lung volume!)
            let eps = 0.0038;
            let h0 = lung_micro_height(lp, wh, in.side_sign);
            let hx = lung_micro_height(lp + vec3<f32>(eps, 0.0, 0.0), wh, in.side_sign);
            let hy = lung_micro_height(lp + vec3<f32>(0.0, eps, 0.0), wh, in.side_sign);
            let hz = lung_micro_height(lp + vec3<f32>(0.0, 0.0, eps), wh, in.side_sign);
            let grad = vec3<f32>(hx - h0, hy - h0, hz - h0) / eps;
            let Nb = perturb_normal_from_grad(N, grad, 0.0085);

            // Photographic studio 3-point lighting + warm biological subsurface scattering (SSS)
            let b_ndotl_key  = max(dot(Nb, L_key), 0.0);
            let b_wrap_key   = clamp((dot(Nb, L_key) + 0.42) / 1.42, 0.0, 1.0);
            let b_ndotl_fill = max(dot(Nb, L_fill), 0.0);
            let b_ndotv      = clamp(dot(Nb, V), 0.0, 1.0);
            let b_fres       = pow(1.0 - b_ndotv, 2.5);

            // Warm ruby-orange terminator scattering (form shadows roll smoothly into deep rose)
            let sss_band = pow(clamp(1.0 - abs(dot(Nb, L_key)), 0.0, 1.0), 2.2) * (0.40 + 0.60 * b_wrap_key);
            let sss_rim  = pow(1.0 - b_ndotv, 3.0) * (0.35 + 0.65 * max(dot(Nb, L_rim), 0.0));
            let sss_col  = vec3<f32>(0.85, 0.24, 0.22) * (sss_band * 0.20 + sss_rim * 0.16);

            // Dual-lobe wet serous pleural specular (soft vertical softbox sheen + fine moist glint)
            let spec_soft = pow(max(dot(Nb, H_key), 0.0), 16.0);
            let spec_wet  = pow(max(dot(Nb, H_key), 0.0), 82.0);
            let wet_mask  = (0.58 + 0.42 * smoothstep(0.30, 0.72, mottle_fine)) * (1.0 - fissure_line * 0.85);

            let hemi_lo = select(vec3<f32>(0.20, 0.11, 0.13), vec3<f32>(0.34, 0.22, 0.24), light_bg);
            let hemi_hi = select(vec3<f32>(0.46, 0.40, 0.42), vec3<f32>(0.62, 0.58, 0.60), light_bg);
            let hemi_l  = mix(hemi_lo, hemi_hi, Nb.y * 0.5 + 0.5);

            let lit = albedo * (hemi_l
                + vec3<f32>(1.08, 1.02, 0.98) * (b_wrap_key * 0.56 + b_ndotl_key * 0.58)
                + vec3<f32>(0.76, 0.78, 0.84) * b_ndotl_fill * 0.30) * studio_boost
                + sss_col
                + vec3<f32>(1.00, 0.90, 0.88) * spec_soft * 0.18 * wet_mask
                + vec3<f32>(1.00, 0.98, 0.97) * spec_wet * 0.42 * wet_mask
                + vec3<f32>(0.96, 0.78, 0.78) * b_fres * select(0.16, 0.07, light_bg);

            let solid_col = aces_tonemap(lit);
            let fres = pow(1.0 - ndotv, 2.2);
            let glass_col = mix(vec3<f32>(0.76, 0.48, 0.52), vec3<f32>(0.96, 0.82, 0.84), fres);
            let col = mix(glass_col, solid_col, solid_t);
            let glass_a = (0.06 + 0.58 * fres) * layer_op * 0.72;
            let a = clamp(mix(glass_a, 1.0, solid_t), 0.0, 1.0);
            return vec4<f32>(col, a);
        }

        if (lid == 3) {
            // Photorealistic Trachea & Main Bronchi: delicate pale-peach C-cartilage rings
            // + soft warm-rose annular grooves driven primarily by 3D ring bump & AO!
            let r0 = trachea_ring_eval(lp);
            let ridge = r0.x;
            let eps = 0.0022;
            let rx = trachea_ring_eval(lp + vec3<f32>(eps, 0.0, 0.0)).y;
            let ry = trachea_ring_eval(lp + vec3<f32>(0.0, eps, 0.0)).y;
            let rz = trachea_ring_eval(lp + vec3<f32>(0.0, 0.0, eps)).y;
            let grad = vec3<f32>(rx - r0.y, ry - r0.y, rz - r0.y) / eps;
            let Nb = perturb_normal_from_grad(N, grad, 0.014);

            let mott = fbm3(lp * 20.0);
            let cart_col  = vec3<f32>(0.95, 0.77, 0.73); // soft pearlescent-peach cartilage ring
            let groove_c  = vec3<f32>(0.78, 0.47, 0.47); // delicate warm-rose annular groove (photo-natural)
            let albedo = mix(groove_c, cart_col, smoothstep(0.12, 0.78, ridge))
                * (0.93 + 0.14 * mott);

            let b_wrap = clamp((dot(Nb, L_key) + 0.48) / 1.48, 0.0, 1.0);
            let b_diff = max(dot(Nb, L_key), 0.0);
            let b_fill = max(dot(Nb, L_fill), 0.0);
            let b_spec = pow(max(dot(Nb, H_key), 0.0), 42.0);
            let b_ao   = 0.84 + 0.16 * ridge;
            let hemi_t = mix(
                select(vec3<f32>(0.24, 0.15, 0.17), vec3<f32>(0.42, 0.30, 0.32), light_bg),
                select(vec3<f32>(0.50, 0.44, 0.46), vec3<f32>(0.70, 0.64, 0.66), light_bg),
                Nb.y * 0.5 + 0.5
            );
            let lit = albedo * b_ao * (hemi_t
                + vec3<f32>(1.06, 1.01, 0.98) * (b_wrap * 0.52 + b_diff * 0.50)
                + vec3<f32>(0.80, 0.82, 0.88) * b_fill * 0.32) * studio_boost
                + vec3<f32>(1.00, 0.94, 0.92) * b_spec * (0.16 + 0.26 * ridge)
                + vec3<f32>(0.88, 0.34, 0.32) * pow(1.0 - clamp(dot(Nb, V), 0.0, 1.0), 2.8) * 0.12;
            let solid_a = smoothstep(0.0, 0.12, layer_op);
            return vec4<f32>(aces_tonemap(lit), solid_a);
        }

        // Remaining Realistic PBR Organs (Vessels, Heart, Bone, Nodules) with subtle 3D organic grain
        let grain = fbm3(lp * 14.0);
        var albedo = vec3<f32>(0.88, 0.84, 0.76);
        var spec_str = 0.34;
        var spec_pow = 36.0;
        if (lid == 2) {
            // Pulmonary Vessels: rich wet vascular ruby-coral
            albedo = select(
                select(vec3<f32>(0.78, 0.18, 0.24), vec3<f32>(0.10, 0.70, 0.50), pal > 0.5),
                vec3<f32>(0.16, 0.66, 0.76),
                pal > 1.5
            ) * (0.86 + 0.24 * grain);
            spec_str = 0.52;
            spec_pow = 54.0;
        } else if (lid == 4) {
            // Heart & Great Vessels: glossy crimson myocardium with faint epicardial fat marbling
            let fat = smoothstep(0.64, 0.84, fbm3(lp * 8.5));
            let myo = vec3<f32>(0.62, 0.15, 0.19) * (0.85 + 0.26 * grain);
            albedo = mix(myo, vec3<f32>(0.88, 0.66, 0.44), fat * 0.36);
            spec_str = 0.56;
            spec_pow = 64.0;
        } else if (lid == 5) {
            // Thoracic Skeleton: realistic warm cortical ivory bone
            albedo = mix(vec3<f32>(0.80, 0.74, 0.64), vec3<f32>(0.93, 0.89, 0.81), grain);
            spec_str = 0.24;
            spec_pow = 28.0;
        } else if (lid == 6) {
            albedo = select(
                select(vec3<f32>(0.08, 0.88, 0.56), vec3<f32>(0.96, 0.30, 0.44), pal > 0.5),
                vec3<f32>(0.98, 0.72, 0.14),
                pal > 1.5
            );
            spec_str = 0.56;
            spec_pow = 48.0;
        }
        let hemi = mix(
            select(vec3<f32>(0.20, 0.20, 0.24), vec3<f32>(0.38, 0.38, 0.42), light_bg),
            select(vec3<f32>(0.44, 0.46, 0.50), vec3<f32>(0.66, 0.66, 0.70), light_bg),
            N.y * 0.5 + 0.5
        );
        let spec_v = pow(max(dot(N, H_key), 0.0), spec_pow);
        let lit = albedo * (hemi + vec3<f32>(1.08, 1.02, 0.96) * (wrap_key * 0.45 + diff_key * 0.62)
            + vec3<f32>(0.72, 0.78, 0.88) * diff_fill * 0.36) * studio_boost
            + vec3<f32>(1.0, 0.98, 0.94) * spec_v * spec_str
            + vec3<f32>(0.85, 0.86, 0.92) * rim_top * select(0.22, 0.10, light_bg);
        let solid_a = smoothstep(0.0, 0.12, layer_op);
        return vec4<f32>(aces_tonemap(lit), solid_a);
    }

    // ── MODE 0: X-RAY FRESNEL GLASS (3 Original Palettes) ────────────────────
    if (lid == 2) {
        // Pulmonary Vessels (opaque glossy vascular coral tree)
        var base_c = vec3<f32>(0.86, 0.16, 0.28); // ClinicalCoral: rich anatomical ruby-coral
        var hi_c   = vec3<f32>(1.00, 0.42, 0.50);
        var shadow = vec3<f32>(0.26, 0.03, 0.08);
        var fill_t = vec3<f32>(0.64, 0.18, 0.34);
        if (pal > 1.5) {
            base_c = vec3<f32>(0.14, 0.68, 0.82);
            hi_c   = vec3<f32>(0.42, 0.92, 0.96);
            shadow = vec3<f32>(0.05, 0.26, 0.40);
            fill_t = vec3<f32>(0.22, 0.62, 0.85);
        } else if (pal > 0.5) {
            base_c = vec3<f32>(0.08, 0.74, 0.52); // EmeraldMicro: surgical jade-emerald
            hi_c   = vec3<f32>(0.36, 0.96, 0.76);
            shadow = vec3<f32>(0.03, 0.26, 0.20);
            fill_t = vec3<f32>(0.16, 0.64, 0.58);
        }
        let diffuse = mix(shadow, base_c, wrap_key) * (0.76 + 0.34 * depth_rel);
        let fres = pow(1.0 - ndotv, 1.85);
        let lit = diffuse
            + hi_c * (diff_key * 0.34 + fres * 0.46)
            + vec3<f32>(1.0, 0.96, 0.96) * spec_36 * 0.48
            + fill_t * diff_fill * 0.24;
        return vec4<f32>(aces_tonemap(lit), clamp(layer_op, 0.0, 1.0));
    } else if (lid == 3) {
        // Trachea & Main Bronchi: warm champagne ivory (ClinicalCoral) or crisp pearl
        let base_c = select(vec3<f32>(0.90, 0.87, 0.82), vec3<f32>(0.86, 0.91, 0.96), pal > 0.5);
        let shadow = select(vec3<f32>(0.38, 0.36, 0.38), vec3<f32>(0.34, 0.44, 0.54), pal > 0.5);
        let fres = pow(1.0 - ndotv, 2.2);
        let lit = mix(shadow, base_c, wrap_key) * (0.82 + 0.25 * depth_rel)
            + vec3<f32>(1.0, 0.99, 0.97) * (spec_18 * 0.34 + fres * 0.28)
            + vec3<f32>(0.64, 0.72, 0.84) * diff_fill * 0.18;
        return vec4<f32>(aces_tonemap(lit), clamp(layer_op, 0.0, 1.0));
    } else if (lid == 6) {
        // Pulmonary Nodules: Electric Surgical Emerald (ClinicalCoral), Vivid Rose (EmeraldMicro), Gold (ClassicCyan)
        let fres = pow(1.0 - ndotv, 1.45);
        let focus_boost = select(
            0.0,
            smoothstep(0.08, 0.01, length(in.world_pos - u.focus_and_op.xyz)),
            u.cam_forward.w > 0.5
        );
        var core_lo = vec3<f32>(0.02, 0.68, 0.44);
        var core_hi = vec3<f32>(0.24, 1.00, 0.72);
        var rim_c   = vec3<f32>(0.72, 1.00, 0.88);
        if (pal > 1.5) {
            core_lo = vec3<f32>(0.88, 0.48, 0.06);
            core_hi = vec3<f32>(1.00, 0.82, 0.22);
            rim_c   = vec3<f32>(1.00, 0.96, 0.68);
        } else if (pal > 0.5) {
            core_lo = vec3<f32>(0.88, 0.16, 0.34);
            core_hi = vec3<f32>(1.00, 0.48, 0.58);
            rim_c   = vec3<f32>(1.00, 0.84, 0.88);
        }
        let core = mix(core_lo, core_hi, wrap_key);
        let lit = core * (1.20 + 0.38 * focus_boost)
            + rim_c * (spec_36 * 0.56 + fres * 0.58);
        return vec4<f32>(aces_tonemap(lit), clamp(layer_op, 0.0, 1.0));
    } else if (lid == 4) {
        // Heart & Great Vessels: translucent at default 46%, bright sculptural 3D surface toward 100%
        let fres = pow(1.0 - ndotv, 1.70);
        let solid_t = smoothstep(0.48, 0.98, layer_op);
        let lo = select(vec3<f32>(0.48, 0.18, 0.38), vec3<f32>(0.72, 0.22, 0.30), pal > 0.5);
        let hi = select(vec3<f32>(0.86, 0.48, 0.72), vec3<f32>(1.00, 0.54, 0.60), pal > 0.5);
        let col = mix(lo, hi, max(fres, diff_key * 0.55 * solid_t)) * (0.72 + 0.46 * wrap_key + 0.26 * solid_t)
            + vec3<f32>(0.98, 0.84, 0.92) * spec_18 * (0.24 + 0.22 * solid_t)
            + vec3<f32>(0.86, 0.70, 0.84) * rim_top * (0.18 + 0.22 * solid_t);
        let glass_a = (0.18 + 0.60 * fres) * layer_op;
        let a = clamp(mix(glass_a, 1.0, solid_t), 0.0, 1.0);
        return vec4<f32>(aces_tonemap(col), a);
    } else if (lid == 5) {
        // Thoracic Skeleton: ghosted Fresnel contour at default 30%, bright solid ivory-titanium bone toward 100%
        let fres = pow(1.0 - ndotv, 2.20);
        let solid_t = smoothstep(0.45, 0.98, layer_op);
        let lo = select(vec3<f32>(0.54, 0.58, 0.66), vec3<f32>(0.48, 0.64, 0.82), pal > 1.5);
        let hi = select(vec3<f32>(0.90, 0.92, 0.96), vec3<f32>(0.84, 0.94, 1.00), pal > 1.5);
        let bone_solid = vec3<f32>(0.88, 0.84, 0.77);
        let glass_col = mix(lo, hi, fres) * (0.70 + 0.45 * wrap_key)
            + vec3<f32>(0.96, 0.97, 1.0) * (spec_36 * 0.18 + rim_top * 0.22);
        let solid_col = bone_solid * (0.34 + 0.54 * wrap_key + 0.52 * diff_key)
            + vec3<f32>(0.68, 0.76, 0.88) * diff_fill * 0.24
            + vec3<f32>(1.0, 0.98, 0.95) * (spec_36 * 0.36 + rim_top * 0.28);
        let col = mix(glass_col, solid_col, solid_t);
        let glass_a = (0.032 + 0.68 * fres) * layer_op;
        let a = clamp(mix(glass_a, 1.0, solid_t), 0.0, 1.0);
        return vec4<f32>(aces_tonemap(col), a);
    } else {
        // Lung Lobes (lid == 1): crystal-clear glass shell at default 42%, bright sculpted 3D lobes toward 100%
        let fres = pow(1.0 - ndotv, 2.15);
        let solid_t = smoothstep(0.45, 0.98, layer_op);
        var inner_tint = vec3<f32>(0.52, 0.60, 0.72);
        var rim_tint   = vec3<f32>(0.88, 0.94, 1.00);
        if (pal > 1.5) {
            inner_tint = vec3<f32>(0.28, 0.62, 0.92);
            rim_tint   = vec3<f32>(0.68, 0.94, 1.00);
        } else if (pal > 0.5) {
            inner_tint = vec3<f32>(0.28, 0.70, 0.62);
            rim_tint   = vec3<f32>(0.72, 0.98, 0.90);
        }
        let glass_col = mix(inner_tint, rim_tint, fres) * (0.86 + 0.28 * wrap_key)
            + vec3<f32>(0.92, 0.96, 1.0) * rim_top * 0.36;
        let solid_col = mix(inner_tint * 0.88, rim_tint, 0.24 + 0.42 * fres)
            * (0.36 + 0.54 * wrap_key + 0.50 * diff_key)
            + vec3<f32>(0.68, 0.78, 0.92) * diff_fill * 0.24
            + vec3<f32>(0.96, 0.98, 1.0) * (spec_18 * 0.30 + rim_top * 0.38);
        let col = mix(glass_col, solid_col, solid_t);
        let glass_a = (0.042 + 0.82 * fres) * layer_op;
        let a = clamp(mix(glass_a, 1.0, solid_t), 0.0, 1.0);
        return vec4<f32>(aces_tonemap(col), a);
    }
}

// ── Nebula Starlight Point-Cloud Particle Pass (Additive Billboards) ─────────

struct ParticleOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) ndotv: f32,
    @location(3) seed: f32,
    @location(4) layer_id: f32,
    @location(5) part_scale: f32,
};

@vertex
fn vs_nebula_point(@builtin(vertex_index) vidx: u32, in: MeshIn) -> ParticleOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let q = quad[vidx];
    let lid = i32(round(in.tag.x));
    let p_scale = part_scale_at(u32(max(round(in.tag.z), 0.0)));
    let b_off = breath_offset(in.pos, lid, u.palette_info.y);
    let e_off = explode_offset(lid, in.tag.y, u.cam_right.w);
    let seed = fract(sin(dot(in.pos, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);
    let jitter = normalize(in.normal) * ((seed - 0.5) * select(0.004, 0.012, lid == 1));
    let center = in.pos + b_off + e_off + jitter;

    let size = (0.0018 + 0.0020 * seed) * select(1.0, 1.45, lid == 6);
    let wp = center + (u.cam_right.xyz * q.x + u.cam_up.xyz * q.y) * size;

    let V = normalize(u.cam_pos.xyz - center);
    let ndotv = abs(dot(normalize(in.normal), V));

    var out: ParticleOut;
    if (p_scale <= 0.005) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    } else {
        out.clip_pos = u.view_proj * vec4<f32>(wp, 1.0);
    }
    out.uv = q;
    out.world_pos = center;
    out.ndotv = ndotv;
    out.seed = seed;
    out.layer_id = in.tag.x;
    out.part_scale = p_scale;
    return out;
}

@fragment
fn fs_nebula_point(in: ParticleOut) -> @location(0) vec4<f32> {
    let r = length(in.uv);
    if (r > 1.0) {
        discard;
    }
    if (abs(u.cut_plane.x) + abs(u.cut_plane.y) + abs(u.cut_plane.z) > 0.001) {
        if (dot(u.cut_plane.xyz, in.world_pos) + u.cut_plane.w > 0.002) {
            discard;
        }
    }
    let layer_op = u.focus_and_op.w * clamp(in.part_scale, 0.0, 1.0);
    if (layer_op <= 0.005) {
        discard;
    }
    let lid = i32(round(in.layer_id));
    let t = u.palette_info.z;
    let wave_y = 0.44 * sin(t * 1.15);
    let dy = in.world_pos.y - wave_y;
    let scan = exp(-dy * dy * 48.0);
    let shimmer = 0.84 + 0.16 * sin(4.2 * t + in.seed * 37.0);
    let rim = 1.0 - clamp(in.ndotv, 0.0, 1.0);

    var col = mix(vec3<f32>(0.10, 0.56, 0.96), vec3<f32>(0.16, 0.96, 0.92), in.seed);
    if (lid == 2) {
        col = mix(vec3<f32>(0.96, 0.34, 0.50), vec3<f32>(0.24, 0.92, 0.88), u.palette_info.x * 0.5);
    } else if (lid == 3) {
        col = vec3<f32>(0.86, 0.94, 0.98);
    } else if (lid == 4) {
        col = vec3<f32>(0.84, 0.38, 0.72);
    } else if (lid == 5) {
        col = vec3<f32>(0.42, 0.56, 0.74);
    } else if (lid == 6) {
        col = vec3<f32>(0.16, 1.00, 0.72);
    }
    let base_gain = select(0.11, select(0.24, 0.55, lid == 6), lid == 1 || lid == 6);
    let light = layer_op * base_gain * (0.14 + 0.32 * in.seed + 0.48 * rim + scan * 0.85) * shimmer;
    let a = clamp((1.0 - r * r) * light, 0.0, 0.72);
    return vec4<f32>(col + vec3<f32>(0.18, 0.84, 0.96) * scan * 0.26, a);
}

// ── Synchronized 3-Axis CT Slice Plane ("切面联动": Axial / Coronal / Sagittal) ──

@group(1) @binding(0)
var slice_tex: texture_2d<f32>;

@group(1) @binding(1)
var slice_samp: sampler;

struct SliceOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_slice(@builtin(vertex_index) idx: u32) -> SliceOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let c = corners[idx];
    let hx = u.layer_and_slice.x;
    let hy = u.layer_and_slice.y;
    let hz = u.layer_and_slice.z;
    let pos_w = u.layer_and_slice.w;
    let axis = u.palette_info.w;

    var wp = vec3<f32>(c.x * hx, pos_w, -c.y * hz); // 0 = Axial
    if (axis > 1.5) {
        // 2 = Sagittal (fixed X = pos_w, u = A->P = -Z, v = S->I = -Y)
        wp = vec3<f32>(pos_w, -c.y * hy, -c.x * hz);
    } else if (axis > 0.5) {
        // 1 = Coronal (fixed Z = pos_w, u = R->L = +X, v = S->I = -Y)
        wp = vec3<f32>(c.x * hx, -c.y * hy, pos_w);
    }
    var out: SliceOut;
    out.clip_pos = u.view_proj * vec4<f32>(wp, 1.0);
    out.uv = c * 0.5 + vec2<f32>(0.5);
    return out;
}

@fragment
fn fs_slice(in: SliceOut) -> @location(0) vec4<f32> {
    let border = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
    if (border < 0.012) {
        return vec4<f32>(0.08, 0.84, 0.58, 0.90); // QuickAgent Emerald slice frame
    }
    let g = textureSample(slice_tex, slice_samp, in.uv).r;
    let a = smoothstep(0.06, 0.24, g) * 0.52;
    if (a < 0.02) {
        return vec4<f32>(0.10, 0.36, 0.30, 0.06);
    }
    let col = mix(vec3<f32>(0.22, 0.28, 0.30), vec3<f32>(0.92, 0.96, 0.96), g);
    return vec4<f32>(col, a);
}

// ── Fullscreen Resolved MSAA -> Target Blit Pass ─────────────────────────────

@group(0) @binding(0)
var blit_tex: texture_2d<f32>;

@group(0) @binding(1)
var blit_samp: sampler;

@vertex
fn vs_blit(@builtin(vertex_index) idx: u32) -> BgOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    var out: BgOut;
    out.pos = vec4<f32>(p[idx], 0.0, 1.0);
    out.uv = vec2<f32>(p[idx].x * 0.5 + 0.5, 0.5 - p[idx].y * 0.5);
    return out;
}

@fragment
fn fs_blit(in: BgOut) -> @location(0) vec4<f32> {
    return textureSample(blit_tex, blit_samp, in.uv);
}
