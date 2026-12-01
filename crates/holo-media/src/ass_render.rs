//! Pure-Rust anime fansub ASS/SRT subtitle rasterizer (Option 1A).
//! Loads embedded MKV `.ttf`/`.otf` fonts dynamically + falls back to Android system Roboto,
//! rasterizing `\pos`, `\move`, `\an`, `\frz`, `\fscx/\fscy`, circular `\bord`, `\shad`,
//! `\fad/\fade`, `\k/\kf` karaoke wipe, and `\clip` into a cached premultiplied RGBA surface.

use std::collections::HashMap;

use ab_glyph::{Font, FontArc, PxScale, ScaleFont};
use crate::ass::{ActiveCue, ColorRgba, FadeSpec, PositionSpec, SubtitleDoc};

pub struct AssCompositor {
    fallback_regular: Option<FontArc>,
    fallback_bold: Option<FontArc>,
    /// Lowercase font family/file stem -> parsed embedded MKV `.ttf`/`.otf` font.
    embedded_fonts: HashMap<String, FontArc>,
    /// Cached RGBA canvas for static cues.
    buf: Vec<u8>,
    buf_w: u32,
    buf_h: u32,
    last_key: u64,
    has_content: bool,
}

impl AssCompositor {
    pub fn new() -> AssCompositor {
        let load = |p: &str| std::fs::read(p).ok().and_then(|b| FontArc::try_from_vec(b).ok());
        let fallback_regular = load("/system/fonts/Roboto-Regular.ttf")
            .or_else(|| load("/system/fonts/DroidSans.ttf"));
        let fallback_bold = load("/system/fonts/Roboto-Bold.ttf")
            .or_else(|| load("/system/fonts/Roboto-Medium.ttf"))
            .or_else(|| fallback_regular.clone());
        AssCompositor {
            fallback_regular,
            fallback_bold,
            embedded_fonts: HashMap::new(),
            buf: Vec::new(),
            buf_w: 0,
            buf_h: 0,
            last_key: 0,
            has_content: false,
        }
    }

    pub fn clear_embedded_fonts(&mut self) {
        self.embedded_fonts.clear();
        self.last_key = 0;
        self.has_content = false;
    }

    pub fn add_embedded_font(&mut self, file_name: &str, data: Vec<u8>) {
        if let Ok(font) = FontArc::try_from_vec(data) {
            let stem = file_name
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or(file_name)
                .split('.')
                .next()
                .unwrap_or(file_name)
                .to_ascii_lowercase();
            self.embedded_fonts.insert(stem, font);
            self.last_key = 0;
        }
    }

    fn resolve_font(&self, name: &str, bold: bool) -> Option<&FontArc> {
        let low = name.trim().to_ascii_lowercase();
        if !low.is_empty() {
            if let Some(f) = self.embedded_fonts.get(&low) {
                return Some(f);
            }
            for (k, f) in &self.embedded_fonts {
                if k.contains(&low) || low.contains(k.as_str()) {
                    return Some(f);
                }
            }
        }
        if bold {
            self.fallback_bold.as_ref().or(self.fallback_regular.as_ref())
        } else {
            self.fallback_regular.as_ref()
        }
    }

    /// Rasterize active subtitles for `time_ms` into an internal premultiplied RGBA buffer
    /// scaled cleanly to fit the video rectangle (`target_w × target_h`, capped at 960px wide
    /// for 120Hz silky-smooth CPU rasterization while staying sharp with GL_LINEAR filtering).
    /// Returns `Some((w, h, &[u8], changed))` if there are active cues, or `None` if empty.
    pub fn render(
        &mut self,
        doc: &SubtitleDoc,
        time_ms: i64,
        delay_ms: i64,
        video_w: u32,
        video_h: u32,
        scale_pct: u32,
    ) -> Option<(u32, u32, &[u8], bool)> {
        let active = doc.active_cues(time_ms, delay_ms);
        if active.is_empty() {
            let changed = self.has_content;
            self.has_content = false;
            self.last_key = 0;
            return if changed { Some((0, 0, &[], true)) } else { None };
        }

        let aspect = if video_h > 0 { video_w as f32 / video_h as f32 } else { 16.0 / 9.0 };
        let cw = video_w.clamp(320, 960);
        let ch = ((cw as f32 / aspect).round() as u32).clamp(180, 720);
        let scale_pct = scale_pct.clamp(60, 180);
        let user_scale = scale_pct as f32 / 100.0;

        // Compute cache key (if no cue has move/fade/karaoke, static cues never re-rasterize!)
        let mut key = (cw as u64) << 32 ^ (ch as u64) << 16 ^ (active.len() as u64) ^ ((scale_pct as u64) << 48);
        let mut animated = false;
        for a in &active {
            key = key.wrapping_mul(1_099_511_628_211) ^ (a.cue.start_ms as u64) ^ ((a.cue.end_ms as u64) << 1);
            if matches!(a.cue.pos, PositionSpec::Move { .. })
                || !matches!(a.cue.fade, FadeSpec::None)
                || a.cue.lines.iter().any(|l| l.iter().any(|s| s.karaoke.is_some()))
            {
                animated = true;
            }
        }
        if animated {
            // Quantize animations to 30fps (33ms buckets) for smooth motion & tiny CPU cost
            key ^= ((time_ms / 33) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        if self.has_content && self.buf_w == cw && self.buf_h == ch && self.last_key == key {
            return Some((self.buf_w, self.buf_h, &self.buf, false));
        }

        self.buf_w = cw;
        self.buf_h = ch;
        self.buf.clear();
        self.buf.resize((cw * ch * 4) as usize, 0);

        let sx = cw as f32 / doc.play_res_x.max(1.0);
        let sy = ch as f32 / doc.play_res_y.max(1.0);

        for ac in &active {
            self.draw_cue(ac, sx, sy, cw, ch, user_scale);
        }

        self.last_key = key;
        self.has_content = true;
        Some((self.buf_w, self.buf_h, &self.buf, true))
    }

    fn draw_cue(&mut self, ac: &ActiveCue<'_>, sx: f32, sy: f32, cw: u32, ch: u32, user_scale: f32) {
        let cue = ac.cue;
        if ac.fade_alpha <= 0.01 {
            return;
        }
        let clip_px = cue.clip.map(|(x1, y1, x2, y2)| {
            (
                (x1 * sx).floor() as i32,
                (y1 * sy).floor() as i32,
                (x2 * sx).ceil() as i32,
                (y2 * sy).ceil() as i32,
            )
        });

        // Measure each line's width & height in canvas pixels
        struct LineMetric {
            w: f32,
            ascent: f32,
            height: f32,
        }
        let mut metrics = Vec::with_capacity(cue.lines.len());
        let mut total_h = 0.0f32;
        for line in &cue.lines {
            let mut lw = 0.0f32;
            let mut max_asc = 0.0f32;
            let mut max_h = 0.0f32;
            for sp in line {
                let Some(font) = self.resolve_font(&sp.font_name, sp.bold) else { continue };
                let px = (sp.font_size * sy * user_scale * (sp.scale_y / 100.0)).clamp(10.0, ch as f32 * 0.45);
                let sf = font.as_scaled(PxScale::from(px));
                let x_mul = sp.scale_x / 100.0;
                for ch_c in sp.text.chars() {
                    lw += sf.h_advance(font.glyph_id(ch_c)) * x_mul;
                }
                max_asc = max_asc.max(sf.ascent());
                max_h = max_h.max(sf.ascent() - sf.descent() + sf.line_gap().max(px * 0.14));
            }
            if max_h < 1.0 {
                max_h = 20.0;
                max_asc = 16.0;
            }
            total_h += max_h;
            metrics.push(LineMetric { w: lw, ascent: max_asc, height: max_h });
        }

        // Compute block anchor (x, y) from alignment (numpad 1..9) or \pos / \move
        let h_align = (cue.alignment.saturating_sub(1)) % 3; // 0=left, 1=center, 2=right
        let v_align = (cue.alignment.saturating_sub(1)) / 3; // 0=bottom, 1=middle, 2=top
        let (anchor_x, anchor_y) = match ac.resolved_pos {
            Some((px, py)) => (px * sx, py * sy),
            None => {
                let ax = match h_align {
                    0 => cue.margin_l * sx,
                    2 => cw as f32 - cue.margin_r * sx,
                    _ => cw as f32 * 0.5,
                };
                let ay = match v_align {
                    2 => cue.margin_v * sy,
                    1 => ch as f32 * 0.5,
                    _ => ch as f32 - cue.margin_v * sy,
                };
                (ax, ay)
            }
        };

        let block_top = match v_align {
            2 => anchor_y,
            1 => anchor_y - total_h * 0.5,
            _ => anchor_y - total_h,
        };

        let mut cur_y = block_top;
        for (line, m) in cue.lines.iter().zip(metrics.iter()) {
            let line_x = match h_align {
                0 => anchor_x,
                2 => anchor_x - m.w,
                _ => anchor_x - m.w * 0.5,
            };
            let baseline = cur_y + m.ascent;
            let mut pen_x = line_x;

            for sp in line {
                let font = match self.resolve_font(&sp.font_name, sp.bold) {
                    Some(f) => f.clone(),
                    None => continue,
                };
                let px = (sp.font_size * sy * user_scale * (sp.scale_y / 100.0)).clamp(10.0, ch as f32 * 0.45);
                let x_mul = (sp.scale_x / 100.0).clamp(0.25, 3.0);
                let sf = font.as_scaled(PxScale { x: px * x_mul, y: px });
                let outline_px = (sp.outline * sy * user_scale).clamp(0.0, 8.0);
                let shadow_px = (sp.shadow * sy * user_scale).clamp(0.0, 10.0);
                let rad = -sp.angle_z.to_radians();
                let (sin_a, cos_a) = rad.sin_cos();
                let rotated = sp.angle_z.abs() > 0.2;

                // Span width for karaoke wipe calculation
                let span_start_x = pen_x;
                let mut span_w = 0.0f32;
                if sp.karaoke.is_some() {
                    for c in sp.text.chars() {
                        span_w += sf.h_advance(font.glyph_id(c));
                    }
                }
                let karaoke_split_x = sp.karaoke.map(|(ks, kd)| {
                    let frac = if kd <= 0 {
                        if ac.rel_ms >= ks { 1.0 } else { 0.0 }
                    } else {
                        ((ac.rel_ms - ks) as f32 / kd as f32).clamp(0.0, 1.0)
                    };
                    span_start_x + span_w * frac
                });

                let col_pri = sp.primary.mul_alpha(ac.fade_alpha);
                let col_sec = sp.secondary.mul_alpha(ac.fade_alpha);
                let col_out = sp.outline_color.mul_alpha(ac.fade_alpha);
                let col_shd = sp.back_color.mul_alpha(ac.fade_alpha);

                for c in sp.text.chars() {
                    let gid = font.glyph_id(c);
                    let adv = sf.h_advance(gid);
                    let glyph = gid.with_scale_and_position(PxScale { x: px * x_mul, y: px }, ab_glyph::point(pen_x, baseline));
                    if let Some(og) = font.outline_glyph(glyph) {
                        let bb = og.px_bounds();
                        let gw = (bb.width().ceil() as usize).max(1);
                        let gh = (bb.height().ceil() as usize).max(1);
                        let mut mask = vec![0u8; gw * gh];
                        og.draw(|gx, gy, cov| {
                            let idx = gy as usize * gw + gx as usize;
                            if idx < mask.len() {
                                mask[idx] = (cov.clamp(0.0, 1.0) * 255.0).round() as u8;
                            }
                        });

                        let ox0 = bb.min.x;
                        let oy0 = bb.min.y;

                        // 1. Drop shadow
                        if shadow_px >= 0.5 && col_shd.a > 0 {
                            self.stamp_mask(
                                &mask, gw, gh,
                                ox0 + shadow_px, oy0 + shadow_px,
                                col_shd, None, col_shd,
                                rotated, anchor_x, anchor_y, cos_a, sin_a, clip_px,
                            );
                        }
                        // 2. Crisp outline (\bord) via dilated ring samples
                        if outline_px >= 0.4 && col_out.a > 0 {
                            let r = outline_px.round().max(1.0) as i32;
                            let mut ring = vec![0u8; (gw + 2 * r as usize) * (gh + 2 * r as usize)];
                            let rw = gw + 2 * r as usize;
                            let rh = gh + 2 * r as usize;
                            let r2 = (outline_px + 0.35) * (outline_px + 0.35);
                            for my in 0..gh {
                                for mx in 0..gw {
                                    let mv = mask[my * gw + mx];
                                    if mv < 16 {
                                        continue;
                                    }
                                    for dy in -r..=r {
                                        for dx in -r..=r {
                                            if (dx * dx + dy * dy) as f32 <= r2 {
                                                let rx = (mx as i32 + r + dx) as usize;
                                                let ry = (my as i32 + r + dy) as usize;
                                                let slot = &mut ring[ry * rw + rx];
                                                if mv > *slot {
                                                    *slot = mv;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            self.stamp_mask(
                                &ring, rw, rh,
                                ox0 - r as f32, oy0 - r as f32,
                                col_out, None, col_out,
                                rotated, anchor_x, anchor_y, cos_a, sin_a, clip_px,
                            );
                        }
                        // 3. Primary fill (with optional karaoke secondary-to-primary sweep)
                        self.stamp_mask(
                            &mask, gw, gh,
                            ox0, oy0,
                            col_pri, karaoke_split_x, col_sec,
                            rotated, anchor_x, anchor_y, cos_a, sin_a, clip_px,
                        );
                    }
                    pen_x += adv;
                }
            }
            cur_y += m.height;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stamp_mask(
        &mut self,
        mask: &[u8],
        gw: usize,
        gh: usize,
        ox0: f32,
        oy0: f32,
        col_pri: ColorRgba,
        karaoke_x: Option<f32>,
        col_sec: ColorRgba,
        rotated: bool,
        anchor_x: f32,
        anchor_y: f32,
        cos_a: f32,
        sin_a: f32,
        clip: Option<(i32, i32, i32, i32)>,
    ) {
        let cw = self.buf_w as i32;
        let ch = self.buf_h as i32;
        for gy in 0..gh {
            for gx in 0..gw {
                let cov = mask[gy * gw + gx];
                if cov == 0 {
                    continue;
                }
                let px_raw = ox0 + gx as f32;
                let py_raw = oy0 + gy as f32;
                let col = match karaoke_x {
                    Some(kx) if px_raw > kx => col_sec,
                    _ => col_pri,
                };
                let (dx, dy) = if rotated {
                    let rx = px_raw - anchor_x;
                    let ry = py_raw - anchor_y;
                    (
                        (anchor_x + rx * cos_a - ry * sin_a).round() as i32,
                        (anchor_y + rx * sin_a + ry * cos_a).round() as i32,
                    )
                } else {
                    (px_raw.round() as i32, py_raw.round() as i32)
                };
                if dx < 0 || dy < 0 || dx >= cw || dy >= ch {
                    continue;
                }
                if let Some((c0, c1, c2, c3)) = clip && (dx < c0 || dy < c1 || dx >= c2 || dy >= c3) {
                    continue;
                }
                let src_a = ((col.a as u32 * cov as u32) / 255) as u8;
                if src_a == 0 {
                    continue;
                }
                let idx = ((dy as usize) * (self.buf_w as usize) + (dx as usize)) * 4;
                // Porter-Duff source-over in premultiplied RGBA
                let sa = src_a as u32;
                let inv = 255 - sa;
                let sr = (col.r as u32 * sa) / 255;
                let sg = (col.g as u32 * sa) / 255;
                let sb = (col.b as u32 * sa) / 255;
                self.buf[idx] = (sr + (self.buf[idx] as u32 * inv) / 255).min(255) as u8;
                self.buf[idx + 1] = (sg + (self.buf[idx + 1] as u32 * inv) / 255).min(255) as u8;
                self.buf[idx + 2] = (sb + (self.buf[idx + 2] as u32 * inv) / 255).min(255) as u8;
                self.buf[idx + 3] = (sa + (self.buf[idx + 3] as u32 * inv) / 255).min(255) as u8;
            }
        }
    }
}
