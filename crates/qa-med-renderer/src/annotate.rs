//! 3D Screen-Space Nodule Callout Pins, Scale Bar & Anatomical Axis Triad
//! shared by both offscreen showcase rendering and interactive Iced overlay projection.

use glam::Vec3;
use image::{Rgba, RgbaImage};
use qa_3d_core::Camera3D;
use qa_med_core::anatomy::DetectedNodule;

/// Projected 2D layout for one 3D nodule callout pin (`N01 .. N05`).
#[derive(Debug, Clone)]
pub struct ProjectedCallout {
    pub index: usize,
    pub id: String,
    pub lobe: String,
    pub diameter_mm: f32,
    pub volume_mm3: f32,
    pub anchor_px: [f32; 2],
    pub elbow_px: [f32; 2],
    pub label_px: [f32; 2],
    pub on_right: bool,
    pub visible: bool,
}

/// Project all detected 3D nodules onto screen space and compute collision-free left/right
/// callout leader lines (matching the clean left/right aligned medical atlas aesthetic).
pub fn layout_nodule_callouts(
    camera: &Camera3D,
    nodules: &[DetectedNodule],
    explode_factor: f32,
    width: f32,
    height: f32,
) -> Vec<ProjectedCallout> {
    let aspect = (width / height.max(1.0)).max(0.1);
    let vp = camera.view_proj(aspect);

    let mut raw: Vec<(usize, &DetectedNodule, [f32; 2])> = Vec::new();
    for (idx, n) in nodules.iter().enumerate() {
        let side = if n.world_pos[0] >= 0.0 { 1.0 } else { -1.0 };
        let wp = Vec3::new(
            n.world_pos[0] + side * 0.12 * explode_factor,
            n.world_pos[1],
            n.world_pos[2] + 0.05 * explode_factor,
        );
        let clip = vp * wp.extend(1.0);
        if clip.w <= 1e-4 {
            continue;
        }
        let ndc = clip.truncate() / clip.w;
        let sx = (ndc.x * 0.5 + 0.5) * width;
        let sy = (0.5 - ndc.y * 0.5) * height;
        if sx >= 20.0 && sx <= width - 20.0 && sy >= 20.0 && sy <= height - 20.0 {
            raw.push((idx, n, [sx, sy]));
        }
    }

    let mut left_group: Vec<(usize, &DetectedNodule, [f32; 2])> = Vec::new();
    let mut right_group: Vec<(usize, &DetectedNodule, [f32; 2])> = Vec::new();
    for item in raw {
        if item.2[0] < width * 0.5 {
            left_group.push(item);
        } else {
            right_group.push(item);
        }
    }
    left_group.sort_by(|a, b| a.2[1].total_cmp(&b.2[1]));
    right_group.sort_by(|a, b| a.2[1].total_cmp(&b.2[1]));

    let mut out = Vec::new();
    let min_gap = 46.0f32;
    let margin_x = (width * 0.045).clamp(22.0, 48.0);

    let mut assign_side = |group: Vec<(usize, &DetectedNodule, [f32; 2])>, on_right: bool| {
        let mut prev_y = 72.0f32;
        for (idx, n, anchor) in group {
            let ly = anchor[1].clamp(76.0, height - 88.0).max(prev_y);
            prev_y = ly + min_gap;
            let label_x = if on_right {
                width - margin_x - 118.0
            } else {
                margin_x
            };
            let elbow_x = if on_right {
                (label_x - 24.0).max(anchor[0] + 18.0)
            } else {
                (label_x + 118.0 + 24.0).min(anchor[0] - 18.0)
            };
            out.push(ProjectedCallout {
                index: idx,
                id: n.id.clone(),
                lobe: n.lobe.clone(),
                diameter_mm: n.diameter_mm,
                volume_mm3: n.volume_mm3,
                anchor_px: anchor,
                elbow_px: [elbow_x, ly + 11.0],
                label_px: [label_x, ly],
                on_right,
                visible: true,
            });
        }
    };

    assign_side(left_group, false);
    assign_side(right_group, true);
    out.sort_by_key(|c| c.index);
    out
}

/// Draw crisp leader lines, palette-matched beacons, badge boxes, and a bottom-left scale bar
/// directly onto an offscreen rendered `RgbaImage`.
pub fn draw_callouts_onto_image(
    img: &mut RgbaImage,
    camera: &Camera3D,
    nodules: &[DetectedNodule],
    selected_idx: Option<usize>,
    explode_factor: f32,
) {
    draw_callouts_with_palette(
        img,
        camera,
        nodules,
        selected_idx,
        explode_factor,
        crate::AnatomyColorPalette::ClinicalCoral,
    );
}

pub fn draw_callouts_with_palette(
    img: &mut RgbaImage,
    camera: &Camera3D,
    nodules: &[DetectedNodule],
    selected_idx: Option<usize>,
    explode_factor: f32,
    palette: crate::AnatomyColorPalette,
) {
    let (w, h) = img.dimensions();
    let callouts = layout_nodule_callouts(camera, nodules, explode_factor, w as f32, h as f32);
    let ([pr, pg, pb], [hr, hg, hb]) = palette.callout_accent();

    let scale = if w >= 720 { 2i32 } else { 1i32 };
    let bw = 74 * scale;
    let bh = 18 * scale;

    for c in &callouts {
        let is_sel = selected_idx == Some(c.index);
        let line_col = if is_sel {
            Rgba([hr, hg, hb, 255])
        } else {
            Rgba([pr, pg, pb, 215])
        };
        let box_bg = if is_sel {
            Rgba([pr, pg, pb, 240])
        } else {
            Rgba([18, 21, 27, 230])
        };
        let box_border = if is_sel {
            Rgba([hr, hg, hb, 255])
        } else {
            Rgba([pr, pg, pb, 200])
        };
        let text_col = if is_sel {
            Rgba([10, 14, 18, 255])
        } else {
            Rgba([241, 245, 249, 255])
        };

        let bx = if c.on_right {
            (w as i32 - (w as f32 * 0.035).round() as i32 - bw).max(8)
        } else {
            (w as f32 * 0.035).round() as i32
        };
        let by = (c.label_px[1].round() as i32).clamp(32, h as i32 - bh - 48);
        let attach_x = if c.on_right { bx } else { bx + bw };
        let attach_y = by + bh / 2;
        let elbow_x = if c.on_right {
            (attach_x as f32 - 22.0 * scale as f32).max(c.anchor_px[0] + 16.0)
        } else {
            (attach_x as f32 + 22.0 * scale as f32).min(c.anchor_px[0] - 16.0)
        };

        // Anti-aliased leader line: anchor -> elbow -> badge edge
        draw_line_aa(img, c.anchor_px[0], c.anchor_px[1], elbow_x, attach_y as f32, line_col);
        draw_line_aa(img, elbow_x, attach_y as f32, attach_x as f32, attach_y as f32, line_col);

        // Glowing palette-matched anchor ring at 3D nodule center
        draw_filled_circle(
            img,
            c.anchor_px[0],
            c.anchor_px[1],
            if is_sel { 8.5 } else { 6.0 },
            Rgba([pr, pg, pb, 120]),
        );
        draw_filled_circle(
            img,
            c.anchor_px[0],
            c.anchor_px[1],
            if is_sel { 4.5 } else { 3.2 },
            Rgba([hr, hg, hb, 255]),
        );

        // Sleek badge box
        fill_rect_alpha(img, bx, by, bw, bh, box_bg);
        stroke_rect(img, bx, by, bw, bh, box_border);

        let label = format!("{} {:.1}MM", c.id, c.diameter_mm);
        draw_bitmap_text_scaled(img, bx + 9 * scale, by + 5 * scale, &label, text_col, scale);
    }

    // Bottom-left physical scale bar (`50 MM`)
    let sb_x = 28;
    let sb_y = h as i32 - 34;
    let sb_len = (w as f32 * 0.11).round() as i32;
    let muted = Rgba([158, 186, 210, 225]);
    draw_line_aa(img, sb_x as f32, sb_y as f32, (sb_x + sb_len) as f32, sb_y as f32, muted);
    draw_line_aa(img, sb_x as f32, (sb_y - 7) as f32, sb_x as f32, sb_y as f32, muted);
    draw_line_aa(img, (sb_x + sb_len) as f32, (sb_y - 7) as f32, (sb_x + sb_len) as f32, sb_y as f32, muted);
    draw_bitmap_text_scaled(img, sb_x + 4, sb_y + 7, "50 MM", muted, scale);
}

fn blend_pixel(img: &mut RgbaImage, x: i32, y: i32, src: Rgba<u8>) {
    if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 {
        return;
    }
    let dst = img.get_pixel(x as u32, y as u32).0;
    let a = src.0[3] as f32 / 255.0;
    let inv = 1.0 - a;
    let r = (src.0[0] as f32 * a + dst[0] as f32 * inv).round() as u8;
    let g = (src.0[1] as f32 * a + dst[1] as f32 * inv).round() as u8;
    let b = (src.0[2] as f32 * a + dst[2] as f32 * inv).round() as u8;
    img.put_pixel(x as u32, y as u32, Rgba([r, g, b, 255]));
}

fn draw_line_aa(img: &mut RgbaImage, x0: f32, y0: f32, x1: f32, y1: f32, col: Rgba<u8>) {
    let steps = ((x1 - x0).hypot(y1 - y0) * 2.0).ceil().max(1.0) as i32;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let fx = x0 + (x1 - x0) * t;
        let fy = y0 + (y1 - y0) * t;
        let ix = fx.floor() as i32;
        let iy = fy.floor() as i32;
        let rx = fx - ix as f32;
        let ry = fy - iy as f32;
        for (ox, wx) in [(0, 1.0 - rx), (1, rx)] {
            for (oy, wy) in [(0, 1.0 - ry), (1, ry)] {
                let a = (col.0[3] as f32 * wx * wy * 0.72).round().clamp(0.0, 255.0) as u8;
                if a > 2 {
                    blend_pixel(img, ix + ox, iy + oy, Rgba([col.0[0], col.0[1], col.0[2], a]));
                }
            }
        }
    }
}

fn draw_filled_circle(img: &mut RgbaImage, cx: f32, cy: f32, r: f32, col: Rgba<u8>) {
    let r_i = (r + 1.0).ceil() as i32;
    for dy in -r_i..=r_i {
        for dx in -r_i..=r_i {
            let d = (dx as f32).hypot(dy as f32);
            if d <= r + 0.8 {
                let cov = (r + 0.8 - d).clamp(0.0, 1.0);
                let a = (col.0[3] as f32 * cov).round() as u8;
                blend_pixel(
                    img,
                    cx.round() as i32 + dx,
                    cy.round() as i32 + dy,
                    Rgba([col.0[0], col.0[1], col.0[2], a]),
                );
            }
        }
    }
}

fn fill_rect_alpha(img: &mut RgbaImage, x: i32, y: i32, w: i32, h: i32, col: Rgba<u8>) {
    for dy in 0..h {
        for dx in 0..w {
            blend_pixel(img, x + dx, y + dy, col);
        }
    }
}

fn stroke_rect(img: &mut RgbaImage, x: i32, y: i32, w: i32, h: i32, col: Rgba<u8>) {
    for dx in 0..w {
        blend_pixel(img, x + dx, y, col);
        blend_pixel(img, x + dx, y + h - 1, col);
    }
    for dy in 0..h {
        blend_pixel(img, x, y + dy, col);
        blend_pixel(img, x + w - 1, y + dy, col);
    }
}

/// Crisp 5x7 uppercase/numeric bitmap font with integer scaling for high-res showcase badges.
fn draw_bitmap_text_scaled(
    img: &mut RgbaImage,
    mut x: i32,
    y: i32,
    text: &str,
    col: Rgba<u8>,
    scale: i32,
) {
    let s = scale.max(1);
    for ch in text.chars() {
        let glyph = glyph_5x7(ch.to_ascii_uppercase());
        for (row_idx, &bits) in glyph.iter().enumerate() {
            for col_idx in 0..5 {
                if (bits >> (4 - col_idx)) & 1 != 0 {
                    for sy in 0..s {
                        for sx in 0..s {
                            blend_pixel(
                                img,
                                x + col_idx * s + sx,
                                y + row_idx as i32 * s + sy,
                                col,
                            );
                        }
                    }
                }
            }
        }
        x += 6 * s;
    }
}

fn glyph_5x7(c: char) -> [u8; 7] {
    match c {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        _ => [0x00; 7],
    }
}
