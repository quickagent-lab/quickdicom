// QuickDICOM WGPU 27 4x MSAA Multi-Layer Smooth Anatomical Mesh Shader
// Supports X-Ray Fresnel Glass, Realistic Studio PBR, Nebula Hologram,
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
    // x = layer_id (1..6), y = slice_y_world, z = world_half_x, w = world_half_z
    layer_and_slice: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: MeshUniforms;

// ── Background Surgical Vignette Pass ────────────────────────────────────────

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
    let mode = u.cam_pos.w;
    var center = vec3<f32>(0.055, 0.090, 0.145);
    var edge   = vec3<f32>(0.020, 0.032, 0.055);
    if (mode > 1.5) {
        // Nebula deep space backdrop
        center = vec3<f32>(0.030, 0.045, 0.105);
        edge   = vec3<f32>(0.010, 0.014, 0.032);
    } else if (mode > 0.5) {
        // Realistic studio charcoal-navy
        center = vec3<f32>(0.085, 0.108, 0.142);
        edge   = vec3<f32>(0.028, 0.036, 0.052);
    }
    let t = smoothstep(0.0, 0.85, d);
    let col = mix(center, edge, t);
    return vec4<f32>(col, 1.0);
}

// ── 3D Anatomical Mesh Vertex & Fragment Shader ──────────────────────────────

struct MeshIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tag: vec2<f32>, // x = layer_id (1..6), y = side_sign (-1, 0, +1)
};

struct MeshOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) layer_id: f32,
};

fn explode_offset(layer_id: i32, side_sign: f32, explode: f32) -> vec3<f32> {
    if (explode <= 0.001) {
        return vec3<f32>(0.0);
    }
    if (layer_id == 1) {
        // Lung lobes open outward like glass wings
        return vec3<f32>(side_sign * 0.24 * explode, 0.0, 0.02 * explode);
    } else if (layer_id == 2 || layer_id == 6) {
        // Pulmonary vascular tree & nodules glide gently outward together
        return vec3<f32>(side_sign * 0.12 * explode, 0.0, 0.05 * explode);
    } else if (layer_id == 3) {
        // Airways lift slightly superiorly
        return vec3<f32>(0.0, 0.09 * explode, 0.02 * explode);
    } else if (layer_id == 4) {
        // Heart shifts anterior-inferior to reveal posterior hilum
        return vec3<f32>(0.02 * explode, -0.08 * explode, 0.14 * explode);
    } else if (layer_id == 5) {
        // Thoracic skeleton recedes posteriorly
        return vec3<f32>(0.0, 0.01 * explode, -0.20 * explode);
    }
    return vec3<f32>(0.0);
}

@vertex
fn vs_mesh(in: MeshIn) -> MeshOut {
    let lid = i32(round(in.tag.x));
    let off = explode_offset(lid, in.tag.y, u.cam_right.w);
    let wp = in.pos + off;
    var out: MeshOut;
    out.clip_pos = u.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.world_normal = normalize(in.normal);
    out.layer_id = in.tag.x;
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

@fragment
fn fs_mesh(in: MeshOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    // Optional front clipping plane along camera view axis
    let clip_d = u.cam_up.w;
    if (clip_d > 0.005) {
        let proj = dot(in.world_pos, -u.cam_forward.xyz);
        let cut_plane = 0.52 - clip_d * 1.04;
        if (proj > cut_plane) {
            discard;
        }
    }

    let layer_op = u.focus_and_op.w;
    if (layer_op <= 0.005) {
        discard;
    }

    let lid = i32(round(in.layer_id));
    let mode = u.cam_pos.w;
    var N = normalize(in.world_normal);
    if (!is_front) {
        N = -N;
    }
    let V = normalize(u.cam_pos.xyz - in.world_pos);
    let ndotv = clamp(dot(N, V), 0.0, 1.0);

    // View-relative 3-point surgical studio lights (consistent clarity from every orbit angle)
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

    // Gentle front-to-back depth cueing so foreground branches pop in 3D relief
    let depth_rel = clamp(dot(in.world_pos, -u.cam_forward.xyz) * 0.9 + 0.55, 0.25, 1.15);

    // ── MODE 2: NEBULA (Holographic Starlight Additive) ──────────────────────
    if (mode > 1.5) {
        var col = vec3<f32>(0.25, 0.72, 1.0);
        var power = 2.0;
        var base_fill = 0.05;
        if (lid == 1) {
            col = vec3<f32>(0.24, 0.62, 1.00);
            power = 2.5;
            base_fill = 0.025;
        } else if (lid == 2) {
            col = vec3<f32>(0.12, 0.88, 0.92);
            power = 1.6;
            base_fill = 0.11;
        } else if (lid == 3) {
            col = vec3<f32>(0.78, 0.88, 1.00);
            power = 1.7;
            base_fill = 0.11;
        } else if (lid == 4) {
            col = vec3<f32>(0.96, 0.30, 0.52);
            power = 2.0;
            base_fill = 0.06;
        } else if (lid == 5) {
            col = vec3<f32>(0.42, 0.54, 0.92);
            power = 2.4;
            base_fill = 0.02;
        } else if (lid == 6) {
            col = vec3<f32>(1.00, 0.80, 0.20);
            power = 1.1;
            base_fill = 0.55;
        }
        let fres = pow(1.0 - ndotv, power);
        let glow = (base_fill + fres * 0.62) * (0.58 + 0.42 * depth_rel);
        let alpha = clamp(glow * layer_op, 0.0, 0.92);
        return vec4<f32>(col * (0.72 + 0.45 * fres), alpha);
    }

    // ── MODE 1: REALISTIC (Anatomical Studio PBR) ────────────────────────────
    if (mode > 0.5) {
        if (lid == 1) {
            // Subtle translucent glass pleura so internal solid anatomy stays visible
            let fres = pow(1.0 - ndotv, 2.5);
            let col = mix(vec3<f32>(0.42, 0.72, 0.92), vec3<f32>(0.78, 0.92, 1.0), fres);
            let a = clamp((0.03 + 0.55 * fres) * layer_op * 0.55, 0.0, 0.75);
            return vec4<f32>(col, a);
        }
        var albedo = vec3<f32>(0.86, 0.82, 0.74);
        var spec_str = 0.30;
        if (lid == 2) {
            albedo = vec3<f32>(0.18, 0.70, 0.78);
            spec_str = 0.42;
        } else if (lid == 3) {
            albedo = vec3<f32>(0.87, 0.85, 0.82);
            spec_str = 0.28;
        } else if (lid == 4) {
            albedo = vec3<f32>(0.74, 0.22, 0.26);
            spec_str = 0.36;
        } else if (lid == 5) {
            albedo = vec3<f32>(0.90, 0.86, 0.77);
            spec_str = 0.26;
        } else if (lid == 6) {
            albedo = vec3<f32>(0.98, 0.72, 0.14);
            spec_str = 0.50;
        }
        let hemi = mix(vec3<f32>(0.18, 0.21, 0.26), vec3<f32>(0.42, 0.46, 0.52), N.y * 0.5 + 0.5);
        let lit = albedo * (hemi + vec3<f32>(1.08, 1.02, 0.96) * diff_key * 0.90
            + vec3<f32>(0.58, 0.75, 0.95) * diff_fill * 0.36)
            + vec3<f32>(1.0, 0.98, 0.94) * spec_36 * spec_str
            + vec3<f32>(0.68, 0.84, 1.0) * rim_top * 0.24;
        // Solid opaque studio PBR when layer is enabled (avoid dark grey 30%-alpha bone!)
        let solid_a = smoothstep(0.0, 0.12, layer_op);
        return vec4<f32>(aces_tonemap(lit), solid_a);
    }

    // ── MODE 0: X-RAY FRESNEL GLASS ("肺影" Signature Aesthetic) ─────────────
    if (lid == 2) {
        // Pulmonary Vessels: luminous cyan-turquoise branching coral (opaque crisp core)
        let base_c = vec3<f32>(0.14, 0.68, 0.82);
        let hi_c   = vec3<f32>(0.42, 0.92, 0.96);
        let shadow = vec3<f32>(0.05, 0.26, 0.40);
        let diffuse = mix(shadow, base_c, wrap_key) * (0.75 + 0.35 * depth_rel);
        let fres = pow(1.0 - ndotv, 1.85);
        let lit = diffuse
            + hi_c * (diff_key * 0.35 + fres * 0.48)
            + vec3<f32>(0.85, 0.98, 1.0) * spec_36 * 0.48
            + vec3<f32>(0.22, 0.62, 0.85) * diff_fill * 0.25;
        return vec4<f32>(aces_tonemap(lit), clamp(layer_op, 0.0, 1.0));
    } else if (lid == 3) {
        // Trachea & Main Bronchi: sculptural pearlescent ivory-white
        let base_c = vec3<f32>(0.84, 0.90, 0.96);
        let shadow = vec3<f32>(0.34, 0.44, 0.56);
        let fres = pow(1.0 - ndotv, 2.2);
        let lit = mix(shadow, base_c, wrap_key) * (0.82 + 0.25 * depth_rel)
            + vec3<f32>(1.0, 1.0, 1.0) * (spec_18 * 0.34 + fres * 0.30)
            + vec3<f32>(0.55, 0.72, 0.92) * diff_fill * 0.20;
        return vec4<f32>(aces_tonemap(lit), clamp(layer_op, 0.0, 1.0));
    } else if (lid == 6) {
        // Pulmonary Nodules: vivid golden-amber beacon with glowing rim
        let fres = pow(1.0 - ndotv, 1.5);
        let focus_boost = select(
            0.0,
            smoothstep(0.08, 0.01, length(in.world_pos - u.focus_and_op.xyz)),
            u.cam_forward.w > 0.5
        );
        let core = mix(vec3<f32>(0.88, 0.48, 0.06), vec3<f32>(1.0, 0.82, 0.22), wrap_key);
        let lit = core * (1.15 + 0.35 * focus_boost)
            + vec3<f32>(1.0, 0.96, 0.68) * (spec_36 * 0.55 + fres * 0.55);
        return vec4<f32>(aces_tonemap(lit), clamp(layer_op, 0.0, 1.0));
    } else if (lid == 4) {
        // Heart & Great Vessels: translucent rose-crimson glass behind vessels
        let fres = pow(1.0 - ndotv, 1.65);
        let col = mix(vec3<f32>(0.68, 0.20, 0.28), vec3<f32>(0.96, 0.48, 0.54), fres)
            * (0.68 + 0.42 * wrap_key)
            + vec3<f32>(1.0, 0.72, 0.76) * spec_18 * 0.24;
        let a = clamp((0.18 + 0.62 * fres) * layer_op, 0.0, 0.86);
        return vec4<f32>(aces_tonemap(col), a);
    } else if (lid == 5) {
        // Thoracic Skeleton: delicate ghostly cool-silver X-ray Fresnel contour
        let fres = pow(1.0 - ndotv, 2.25);
        let col = mix(vec3<f32>(0.42, 0.58, 0.78), vec3<f32>(0.80, 0.91, 1.0), fres)
            * (0.62 + 0.42 * wrap_key)
            + vec3<f32>(0.88, 0.95, 1.0) * spec_36 * 0.16;
        let a = clamp((0.03 + 0.68 * fres) * layer_op, 0.0, 0.82);
        return vec4<f32>(aces_tonemap(col), a);
    } else {
        // Lung Lobes (lid == 1): crystal-clear ice-blue Fresnel glass envelope!
        let fres = pow(1.0 - ndotv, 2.15);
        let inner_tint = vec3<f32>(0.22, 0.56, 0.88);
        let rim_tint   = vec3<f32>(0.62, 0.90, 1.00);
        let col = mix(inner_tint, rim_tint, fres) * (0.82 + 0.28 * wrap_key)
            + vec3<f32>(0.82, 0.96, 1.0) * rim_top * 0.36;
        let a = clamp((0.045 + 0.86 * fres) * layer_op, 0.0, 0.90);
        return vec4<f32>(aces_tonemap(col), a);
    }
}

// ── Synchronized 3D Axial CT Slice Plane ("切面联动") ────────────────────────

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
    let y = u.layer_and_slice.y;
    let hx = u.layer_and_slice.z;
    let hz = u.layer_and_slice.w;
    // Map uv: u in [0,1] -> X in [-hx, +hx], v in [0,1] -> Z in [+hz, -hz] (DICOM Y = 0 is Anterior +Z)
    let wp = vec3<f32>(c.x * hx, y, -c.y * hz);
    var out: SliceOut;
    out.clip_pos = u.view_proj * vec4<f32>(wp, 1.0);
    out.uv = c * 0.5 + vec2<f32>(0.5);
    return out;
}

@fragment
fn fs_slice(in: SliceOut) -> @location(0) vec4<f32> {
    let border = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
    if (border < 0.012) {
        return vec4<f32>(0.18, 0.88, 0.82, 0.85);
    }
    let g = textureSample(slice_tex, slice_samp, in.uv).r;
    // Make exterior black CT background transparent so only the patient cross-section floats!
    let a = smoothstep(0.06, 0.24, g) * 0.52;
    if (a < 0.02) {
        return vec4<f32>(0.12, 0.55, 0.62, 0.07);
    }
    let col = mix(vec3<f32>(0.18, 0.36, 0.46), vec3<f32>(0.88, 0.96, 1.0), g);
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
