//! Pure-Rust anime fansub ASS/SSA typesetting + SRT + WebVTT subtitle engine.
//! Supports `[Script Info]` (`PlayResX`/`PlayResY`), `[V4+ Styles]`, `[Events]` layers,
//! and override tags: `\an`, `\pos`, `\move`, `\fn`, `\fs`, `\b`, `\i`, `\c`/`\1c`/`\2c`/`\3c`/`\4c`,
//! `\alpha`/`\1a`/`\3a`/`\4a`, `\bord`, `\shad`, `\fad`, `\fade`, `\frz`, `\fscx`, `\fscy`,
//! `\k`/`\kf`/`\ko` karaoke timing, `\clip(x1,y1,x2,y2)`, `\r`, and `\N`/`\n`.

use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorRgba {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl ColorRgba {
    pub const WHITE: ColorRgba = ColorRgba { r: 255, g: 255, b: 255, a: 255 };
    pub const BLACK: ColorRgba = ColorRgba { r: 0, g: 0, b: 0, a: 255 };
    pub const SHADOW: ColorRgba = ColorRgba { r: 0, g: 0, b: 0, a: 160 };

    pub fn with_alpha(mut self, a: u8) -> ColorRgba {
        self.a = a;
        self
    }

    pub fn mul_alpha(mut self, factor: f32) -> ColorRgba {
        self.a = ((self.a as f32) * factor.clamp(0.0, 1.0)).round() as u8;
        self
    }

    pub fn to_f32_premul(self) -> [f32; 4] {
        let a = self.a as f32 / 255.0;
        [
            (self.r as f32 / 255.0) * a,
            (self.g as f32 / 255.0) * a,
            (self.b as f32 / 255.0) * a,
            a,
        ]
    }
}

#[derive(Clone, Debug)]
pub struct AssStyle {
    pub name: String,
    pub font_name: String,
    pub font_size: f32,
    pub primary: ColorRgba,
    pub secondary: ColorRgba,
    pub outline_color: ColorRgba,
    pub back_color: ColorRgba,
    pub bold: bool,
    pub italic: bool,
    pub scale_x: f32,
    pub scale_y: f32,
    pub angle_z: f32,
    pub outline: f32,
    pub shadow: f32,
    pub alignment: u8, // numpad 1..=9 (2 = bottom-center)
    pub margin_l: f32,
    pub margin_r: f32,
    pub margin_v: f32,
}

impl Default for AssStyle {
    fn default() -> AssStyle {
        AssStyle {
            name: "Default".into(),
            font_name: "Roboto".into(),
            font_size: 48.0,
            primary: ColorRgba::WHITE,
            secondary: ColorRgba { r: 0x33, g: 0xB5, b: 0xE5, a: 255 },
            outline_color: ColorRgba::BLACK,
            back_color: ColorRgba::SHADOW,
            bold: false,
            italic: false,
            scale_x: 100.0,
            scale_y: 100.0,
            angle_z: 0.0,
            outline: 2.2,
            shadow: 1.5,
            alignment: 2,
            margin_l: 40.0,
            margin_r: 40.0,
            margin_v: 36.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct StyledSpan {
    pub text: String,
    pub font_name: String,
    pub font_size: f32,
    pub primary: ColorRgba,
    pub secondary: ColorRgba,
    pub outline_color: ColorRgba,
    pub back_color: ColorRgba,
    pub bold: bool,
    pub italic: bool,
    pub outline: f32,
    pub shadow: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub angle_z: f32,
    /// Optional karaoke timing relative to cue start (`start_ms`, `duration_ms`).
    pub karaoke: Option<(i64, i64)>,
}

#[derive(Clone, Copy, Debug)]
pub enum PositionSpec {
    /// Standard margin alignment (`an1..=9`).
    Aligned,
    /// Fixed `\pos(x, y)` in PlayRes coordinates.
    Fixed(f32, f32),
    /// Animated `\move(x1, y1, x2, y2, t1, t2)` in PlayRes coords & cue-relative ms.
    Move { x1: f32, y1: f32, x2: f32, y2: f32, t1: i64, t2: i64 },
}

#[derive(Clone, Copy, Debug)]
pub enum FadeSpec {
    None,
    Simple { fade_in: i64, fade_out: i64 },
    Complex { a1: u8, a2: u8, a3: u8, t1: i64, t2: i64, t3: i64, t4: i64 },
}

#[derive(Clone, Debug)]
pub struct SubtitleCue {
    pub layer: i32,
    pub start_ms: i64,
    pub end_ms: i64,
    pub alignment: u8,
    pub margin_l: f32,
    pub margin_r: f32,
    pub margin_v: f32,
    pub pos: PositionSpec,
    pub fade: FadeSpec,
    pub clip: Option<(f32, f32, f32, f32)>, // PlayRes (x1, y1, x2, y2)
    /// Lines (split by `\N` or `\n`), each composed of styled spans.
    pub lines: Vec<Vec<StyledSpan>>,
}

/// Resolved cue ready for direct OpenGL ES 3.0 rendering at a given playback timestamp.
#[derive(Clone, Debug)]
pub struct ActiveCue<'a> {
    pub cue: &'a SubtitleCue,
    /// Cue-relative elapsed ms (`now_ms - cue.start_ms`).
    pub rel_ms: i64,
    /// Effective opacity multiplier `[0.0 ..= 1.0]` after `\fad`/`\fade`.
    pub fade_alpha: f32,
    /// Resolved `(x, y)` anchor in PlayRes coordinates if `\pos` or `\move` was specified.
    pub resolved_pos: Option<(f32, f32)>,
}

#[derive(Clone, Debug)]
pub struct SubtitleDoc {
    pub play_res_x: f32,
    pub play_res_y: f32,
    pub styles: HashMap<String, AssStyle>,
    pub cues: Vec<SubtitleCue>,
}

impl Default for SubtitleDoc {
    fn default() -> SubtitleDoc {
        let mut styles = HashMap::new();
        styles.insert("default".into(), AssStyle::default());
        SubtitleDoc {
            play_res_x: 1280.0,
            play_res_y: 720.0,
            styles,
            cues: Vec::new(),
        }
    }
}

impl SubtitleDoc {
    /// Auto-detect and parse `.ass`, `.ssa`, `.vtt`, or `.srt` text.
    pub fn parse_auto(text: &str) -> SubtitleDoc {
        let clean = text.trim_start_matches('\u{FEFF}');
        if clean.contains("[Script Info]") || clean.contains("[Events]") || clean.contains("Dialogue:") {
            Self::parse_ass(clean)
        } else if clean.starts_with("WEBVTT") {
            Self::parse_srt_or_vtt(clean, true)
        } else {
            Self::parse_srt_or_vtt(clean, false)
        }
    }

    /// Parse an ASS/SSA document (or header-only `CodecPrivate` from MKV).
    pub fn parse_ass(text: &str) -> SubtitleDoc {
        let mut doc = SubtitleDoc::default();
        let mut section = "";
        let mut style_cols: Vec<String> = Vec::new();
        let mut event_cols: Vec<String> = Vec::new();

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with(';') {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = &line[1..line.len() - 1];
                continue;
            }
            match section {
                "Script Info" => {
                    if let Some((k, v)) = line.split_once(':') {
                        match k.trim().to_ascii_lowercase().as_str() {
                            "playresx" => if let Ok(x) = v.trim().parse::<f32>() && x > 0.0 { doc.play_res_x = x; },
                            "playresy" => if let Ok(y) = v.trim().parse::<f32>() && y > 0.0 { doc.play_res_y = y; },
                            _ => {}
                        }
                    }
                }
                "V4+ Styles" | "V4 Styles" => {
                    if let Some(rest) = line.strip_prefix("Format:") {
                        style_cols = rest.split(',').map(|s| s.trim().to_ascii_lowercase()).collect();
                    } else if let Some(rest) = line.strip_prefix("Style:") {
                        let vals: Vec<&str> = rest.split(',').map(str::trim).collect();
                        let st = parse_style(&style_cols, &vals);
                        doc.styles.insert(st.name.to_ascii_lowercase(), st);
                    }
                }
                "Events" => {
                    if let Some(rest) = line.strip_prefix("Format:") {
                        event_cols = rest.split(',').map(|s| s.trim().to_ascii_lowercase()).collect();
                    } else if let Some(rest) = line.strip_prefix("Dialogue:") {
                        if let Some(cue) = parse_dialogue_line(&doc, &event_cols, rest) {
                            doc.cues.push(cue);
                        }
                    }
                }
                _ => {}
            }
        }
        doc.cues.sort_by_key(|c| (c.start_ms, c.layer));
        doc
    }

    /// Append a single Matroska ASS packet payload (`ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text`).
    pub fn push_mkv_ass_packet(&mut self, start_ms: i64, end_ms: i64, payload: &str) {
        let mut parts = payload.splitn(9, ',');
        let _read_order = parts.next();
        let layer = parts.next().and_then(|s| s.trim().parse::<i32>().ok()).unwrap_or(0);
        let style_name = parts.next().unwrap_or("Default").trim();
        let _name = parts.next();
        let ml = parts.next().and_then(|s| s.trim().parse::<f32>().ok()).unwrap_or(0.0);
        let mr = parts.next().and_then(|s| s.trim().parse::<f32>().ok()).unwrap_or(0.0);
        let mv = parts.next().and_then(|s| s.trim().parse::<f32>().ok()).unwrap_or(0.0);
        let _effect = parts.next();
        let text = parts.next().unwrap_or("");
        if let Some(cue) = build_ass_cue(self, layer, start_ms, end_ms, style_name, ml, mr, mv, text) {
            self.cues.push(cue);
        }
    }

    /// Append a plain-text SRT/UTF-8 subtitle cue (used by MKV `S_TEXT/UTF8` blocks too).
    pub fn push_plain_cue(&mut self, start_ms: i64, end_ms: i64, text: &str) {
        let cleaned = strip_html_tags(text);
        let base = AssStyle::default();
        let mut lines = Vec::new();
        for l in cleaned.lines() {
            let trimmed = l.trim();
            if !trimmed.is_empty() {
                lines.push(vec![span_from_style(&base, trimmed.to_string(), None)]);
            }
        }
        if !lines.is_empty() {
            self.cues.push(SubtitleCue {
                layer: 0,
                start_ms,
                end_ms: end_ms.max(start_ms + 400),
                alignment: 2,
                margin_l: base.margin_l,
                margin_r: base.margin_r,
                margin_v: base.margin_v,
                pos: PositionSpec::Aligned,
                fade: FadeSpec::None,
                clip: None,
                lines,
            });
        }
    }

    fn parse_srt_or_vtt(text: &str, _is_vtt: bool) -> SubtitleDoc {
        let mut doc = SubtitleDoc::default();
        let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
        for block in normalized.split("\n\n") {
            let mut lines = block.lines().map(str::trim).filter(|l| !l.is_empty());
            let Some(first) = lines.next() else { continue };
            let timing_line = if first.contains("-->") {
                first
            } else if let Some(second) = lines.next() && second.contains("-->") {
                second
            } else {
                continue;
            };
            let Some((a, b)) = timing_line.split_once("-->") else { continue };
            let b_clean = b.trim().split_whitespace().next().unwrap_or("");
            let (Some(start), Some(end)) = (parse_srt_time(a.trim()), parse_srt_time(b_clean)) else {
                continue;
            };
            let body: Vec<&str> = lines.collect();
            if !body.is_empty() {
                doc.push_plain_cue(start, end, &body.join("\n"));
            }
        }
        doc.cues.sort_by_key(|c| c.start_ms);
        doc
    }

    /// Return all active cues at `time_ms` (adjusted by `delay_ms`), sorted by ASS `layer`.
    pub fn active_cues(&self, time_ms: i64, delay_ms: i64) -> Vec<ActiveCue<'_>> {
        let t = time_ms - delay_ms;
        let mut out: Vec<ActiveCue<'_>> = self
            .cues
            .iter()
            .filter(|c| t >= c.start_ms && t < c.end_ms)
            .map(|c| {
                let rel = (t - c.start_ms).max(0);
                let dur = (c.end_ms - c.start_ms).max(1);
                let fade_alpha = eval_fade(c.fade, rel, dur);
                let resolved_pos = match c.pos {
                    PositionSpec::Aligned => None,
                    PositionSpec::Fixed(x, y) => Some((x, y)),
                    PositionSpec::Move { x1, y1, x2, y2, t1, t2 } => {
                        let end_t = if t2 > t1 { t2 } else { dur };
                        let frac = if end_t <= t1 {
                            1.0
                        } else {
                            ((rel - t1) as f32 / (end_t - t1) as f32).clamp(0.0, 1.0)
                        };
                        Some((x1 + (x2 - x1) * frac, y1 + (y2 - y1) * frac))
                    }
                };
                ActiveCue { cue: c, rel_ms: rel, fade_alpha, resolved_pos }
            })
            .collect();
        out.sort_by_key(|a| a.cue.layer);
        out
    }
}

fn eval_fade(fade: FadeSpec, rel: i64, dur: i64) -> f32 {
    match fade {
        FadeSpec::None => 1.0,
        FadeSpec::Simple { fade_in, fade_out } => {
            let mut a = 1.0f32;
            if fade_in > 0 && rel < fade_in {
                a = a.min(rel as f32 / fade_in as f32);
            }
            if fade_out > 0 && dur - rel < fade_out {
                a = a.min((dur - rel).max(0) as f32 / fade_out as f32);
            }
            a.clamp(0.0, 1.0)
        }
        FadeSpec::Complex { a1, a2, a3, t1, t2, t3, t4 } => {
            // ASS alpha: 0 = opaque, 255 = transparent -> convert to opacity (1 - a/255)
            let op = |v: u8| 1.0 - (v as f32 / 255.0);
            if rel <= t1 {
                op(a1)
            } else if rel < t2 && t2 > t1 {
                let f = (rel - t1) as f32 / (t2 - t1) as f32;
                op(a1) + (op(a2) - op(a1)) * f
            } else if rel <= t3 {
                op(a2)
            } else if rel < t4 && t4 > t3 {
                let f = (rel - t3) as f32 / (t4 - t3) as f32;
                op(a2) + (op(a3) - op(a2)) * f
            } else {
                op(a3)
            }
        }
    }
}

fn parse_style(cols: &[String], vals: &[&str]) -> AssStyle {
    let mut s = AssStyle::default();
    let get = |name: &str| -> Option<&str> {
        cols.iter().position(|c| c == name).and_then(|i| vals.get(i).copied())
    };
    if let Some(v) = get("name") && !v.is_empty() { s.name = v.to_string(); }
    if let Some(v) = get("fontname") && !v.is_empty() { s.font_name = v.to_string(); }
    if let Some(v) = get("fontsize") && let Ok(n) = v.parse::<f32>() && n > 0.0 { s.font_size = n; }
    if let Some(v) = get("primarycolour") && let Some(c) = parse_ass_color(v) { s.primary = c; }
    if let Some(v) = get("secondarycolour") && let Some(c) = parse_ass_color(v) { s.secondary = c; }
    if let Some(v) = get("outlinecolour") && let Some(c) = parse_ass_color(v) { s.outline_color = c; }
    if let Some(v) = get("backcolour") && let Some(c) = parse_ass_color(v) { s.back_color = c; }
    if let Some(v) = get("bold") { s.bold = v == "-1" || v == "1"; }
    if let Some(v) = get("italic") { s.italic = v == "-1" || v == "1"; }
    if let Some(v) = get("scalex") && let Ok(n) = v.parse::<f32>() && n > 0.0 { s.scale_x = n; }
    if let Some(v) = get("scaley") && let Ok(n) = v.parse::<f32>() && n > 0.0 { s.scale_y = n; }
    if let Some(v) = get("angle") && let Ok(n) = v.parse::<f32>() { s.angle_z = n; }
    if let Some(v) = get("outline") && let Ok(n) = v.parse::<f32>() { s.outline = n.max(0.0); }
    if let Some(v) = get("shadow") && let Ok(n) = v.parse::<f32>() { s.shadow = n.max(0.0); }
    if let Some(v) = get("alignment") && let Ok(n) = v.parse::<u8>() && (1..=9).contains(&n) { s.alignment = n; }
    if let Some(v) = get("marginl") && let Ok(n) = v.parse::<f32>() { s.margin_l = n; }
    if let Some(v) = get("marginr") && let Ok(n) = v.parse::<f32>() { s.margin_r = n; }
    if let Some(v) = get("marginv") && let Ok(n) = v.parse::<f32>() { s.margin_v = n; }
    s
}

fn parse_dialogue_line(doc: &SubtitleDoc, cols: &[String], rest: &str) -> Option<SubtitleCue> {
    let n_cols = if cols.is_empty() { 10 } else { cols.len() };
    let parts: Vec<&str> = rest.splitn(n_cols, ',').collect();
    let get = |name: &str, def_idx: usize| -> &str {
        let idx = cols.iter().position(|c| c == name).unwrap_or(def_idx);
        parts.get(idx).copied().unwrap_or("").trim()
    };
    let layer = get("layer", 0).parse::<i32>().unwrap_or(0);
    let start_ms = parse_ass_time(get("start", 1))?;
    let end_ms = parse_ass_time(get("end", 2))?;
    let style_name = get("style", 3);
    let ml = get("marginl", 5).parse::<f32>().unwrap_or(0.0);
    let mr = get("marginr", 6).parse::<f32>().unwrap_or(0.0);
    let mv = get("marginv", 7).parse::<f32>().unwrap_or(0.0);
    let text_idx = cols.iter().position(|c| c == "text").unwrap_or(n_cols.saturating_sub(1));
    let raw_text = parts.get(text_idx).copied().unwrap_or("");
    build_ass_cue(doc, layer, start_ms, end_ms, style_name, ml, mr, mv, raw_text)
}

fn build_ass_cue(
    doc: &SubtitleDoc,
    layer: i32,
    start_ms: i64,
    end_ms: i64,
    style_name: &str,
    ml: f32,
    mr: f32,
    mv: f32,
    raw_text: &str,
) -> Option<SubtitleCue> {
    let base = doc
        .styles
        .get(&style_name.to_ascii_lowercase())
        .or_else(|| doc.styles.get("default"))
        .cloned()
        .unwrap_or_default();
    let mut cur = base.clone();
    let mut alignment = base.alignment;
    let mut pos = PositionSpec::Aligned;
    let mut fade = FadeSpec::None;
    let mut clip = None;
    let mut lines: Vec<Vec<StyledSpan>> = vec![Vec::new()];
    let mut karaoke_cursor_ms: i64 = 0;
    let mut pending_karaoke: Option<(i64, i64)> = None;
    let mut in_drawing_mode = false;

    let mut i = 0;
    let bytes = raw_text.as_bytes();
    let mut text_buf = String::new();

    let flush_buf = |buf: &mut String, cur: &AssStyle, lines: &mut Vec<Vec<StyledSpan>>, pk: &mut Option<(i64, i64)>| {
        if !buf.is_empty() {
            let t = std::mem::take(buf);
            lines.last_mut().unwrap().push(span_from_style(cur, t, pk.take()));
        }
    };

    while i < bytes.len() {
        if bytes[i] == b'{' {
            if let Some(close_rel) = raw_text[i + 1..].find('}') {
                flush_buf(&mut text_buf, &cur, &mut lines, &mut pending_karaoke);
                let block = &raw_text[i + 1..i + 1 + close_rel];
                apply_override_block(
                    block,
                    doc,
                    &base,
                    &mut cur,
                    &mut alignment,
                    &mut pos,
                    &mut fade,
                    &mut clip,
                    &mut karaoke_cursor_ms,
                    &mut pending_karaoke,
                    &mut in_drawing_mode,
                );
                i += close_rel + 2;
                continue;
            }
        }
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'N' | b'n' => {
                    flush_buf(&mut text_buf, &cur, &mut lines, &mut pending_karaoke);
                    lines.push(Vec::new());
                    i += 2;
                    continue;
                }
                b'h' => {
                    if !in_drawing_mode {
                        text_buf.push(' ');
                    }
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        let ch = raw_text[i..].chars().next().unwrap();
        if !in_drawing_mode {
            text_buf.push(ch);
        }
        i += ch.len_utf8();
    }
    flush_buf(&mut text_buf, &cur, &mut lines, &mut pending_karaoke);
    lines.retain(|l| !l.is_empty());
    if lines.is_empty() {
        return None;
    }

    Some(SubtitleCue {
        layer,
        start_ms,
        end_ms: end_ms.max(start_ms + 100),
        alignment,
        margin_l: if ml > 0.0 { ml } else { base.margin_l },
        margin_r: if mr > 0.0 { mr } else { base.margin_r },
        margin_v: if mv > 0.0 { mv } else { base.margin_v },
        pos,
        fade,
        clip,
        lines,
    })
}

#[allow(clippy::too_many_arguments)]
fn apply_override_block(
    block: &str,
    doc: &SubtitleDoc,
    base: &AssStyle,
    cur: &mut AssStyle,
    alignment: &mut u8,
    pos: &mut PositionSpec,
    fade: &mut FadeSpec,
    clip: &mut Option<(f32, f32, f32, f32)>,
    karaoke_cursor: &mut i64,
    pending_karaoke: &mut Option<(i64, i64)>,
    in_drawing: &mut bool,
) {
    for raw_tag in block.split('\\').skip(1) {
        let tag = raw_tag.trim();
        if tag.is_empty() {
            continue;
        }
        if let Some(arg) = tag.strip_prefix("pos(").and_then(|s| s.strip_suffix(')')) {
            let nums = parse_f32_list(arg);
            if nums.len() >= 2 {
                *pos = PositionSpec::Fixed(nums[0], nums[1]);
            }
        } else if let Some(arg) = tag.strip_prefix("move(").and_then(|s| s.strip_suffix(')')) {
            let nums = parse_f32_list(arg);
            if nums.len() >= 4 {
                let t1 = nums.get(4).copied().unwrap_or(0.0) as i64;
                let t2 = nums.get(5).copied().unwrap_or(0.0) as i64;
                *pos = PositionSpec::Move { x1: nums[0], y1: nums[1], x2: nums[2], y2: nums[3], t1, t2 };
            }
        } else if let Some(arg) = tag.strip_prefix("fad(").and_then(|s| s.strip_suffix(')')) {
            let nums = parse_f32_list(arg);
            if nums.len() >= 2 {
                *fade = FadeSpec::Simple { fade_in: nums[0] as i64, fade_out: nums[1] as i64 };
            }
        } else if let Some(arg) = tag.strip_prefix("fade(").and_then(|s| s.strip_suffix(')')) {
            let nums = parse_f32_list(arg);
            if nums.len() >= 7 {
                *fade = FadeSpec::Complex {
                    a1: nums[0].clamp(0.0, 255.0) as u8,
                    a2: nums[1].clamp(0.0, 255.0) as u8,
                    a3: nums[2].clamp(0.0, 255.0) as u8,
                    t1: nums[3] as i64,
                    t2: nums[4] as i64,
                    t3: nums[5] as i64,
                    t4: nums[6] as i64,
                };
            }
        } else if let Some(arg) = tag.strip_prefix("clip(").and_then(|s| s.strip_suffix(')')) {
            let nums = parse_f32_list(arg);
            if nums.len() == 4 {
                *clip = Some((nums[0], nums[1], nums[2], nums[3]));
            }
        } else if let Some(v) = tag.strip_prefix("an") {
            if let Ok(n) = v.parse::<u8>() && (1..=9).contains(&n) {
                *alignment = n;
            }
        } else if let Some(v) = tag.strip_prefix("fscx") {
            if let Ok(n) = v.parse::<f32>() && n > 0.0 { cur.scale_x = n; }
        } else if let Some(v) = tag.strip_prefix("fscy") {
            if let Ok(n) = v.parse::<f32>() && n > 0.0 { cur.scale_y = n; }
        } else if let Some(v) = tag.strip_prefix("frz").or_else(|| tag.strip_prefix("fr")) {
            if let Ok(n) = v.parse::<f32>() { cur.angle_z = n; }
        } else if let Some(v) = tag.strip_prefix("fn") {
            cur.font_name = if v.is_empty() { base.font_name.clone() } else { v.to_string() };
        } else if let Some(v) = tag.strip_prefix("fs") {
            if let Ok(n) = v.parse::<f32>() && n > 0.0 { cur.font_size = n; }
        } else if let Some(v) = tag.strip_prefix("bord") {
            if let Ok(n) = v.parse::<f32>() { cur.outline = n.max(0.0); }
        } else if let Some(v) = tag.strip_prefix("shad") {
            if let Ok(n) = v.parse::<f32>() { cur.shadow = n.max(0.0); }
        } else if let Some(v) = tag.strip_prefix("1c").or_else(|| tag.strip_prefix('c')) {
            if let Some(c) = parse_ass_color(v) { cur.primary = c.with_alpha(cur.primary.a); }
        } else if let Some(v) = tag.strip_prefix("2c") {
            if let Some(c) = parse_ass_color(v) { cur.secondary = c.with_alpha(cur.secondary.a); }
        } else if let Some(v) = tag.strip_prefix("3c") {
            if let Some(c) = parse_ass_color(v) { cur.outline_color = c.with_alpha(cur.outline_color.a); }
        } else if let Some(v) = tag.strip_prefix("4c") {
            if let Some(c) = parse_ass_color(v) { cur.back_color = c.with_alpha(cur.back_color.a); }
        } else if let Some(v) = tag.strip_prefix("alpha") {
            if let Some(op) = parse_ass_alpha(v) {
                cur.primary.a = op;
                cur.outline_color.a = op;
                cur.back_color.a = op;
            }
        } else if let Some(v) = tag.strip_prefix("1a") {
            if let Some(op) = parse_ass_alpha(v) { cur.primary.a = op; }
        } else if let Some(v) = tag.strip_prefix("3a") {
            if let Some(op) = parse_ass_alpha(v) { cur.outline_color.a = op; }
        } else if let Some(v) = tag.strip_prefix("4a") {
            if let Some(op) = parse_ass_alpha(v) { cur.back_color.a = op; }
        } else if let Some(v) = tag.strip_prefix("kf").or_else(|| tag.strip_prefix("ko")).or_else(|| tag.strip_prefix('k')).or_else(|| tag.strip_prefix('K')) {
            if let Ok(cs) = v.parse::<i64>() {
                let dur_ms = (cs * 10).max(0);
                *pending_karaoke = Some((*karaoke_cursor, dur_ms));
                *karaoke_cursor += dur_ms;
            }
        } else if let Some(v) = tag.strip_prefix('b') && v.chars().all(|c| c.is_ascii_digit()) {
            cur.bold = v != "0";
        } else if let Some(v) = tag.strip_prefix('i') && v.chars().all(|c| c.is_ascii_digit()) {
            cur.italic = v != "0";
        } else if let Some(v) = tag.strip_prefix('p') && v.chars().all(|c| c.is_ascii_digit()) {
            // Skip raw vector drawing coordinates (`\p1 ... \p0`) instead of printing "m 0 0 l 10 10"
            *in_drawing = v != "0";
        } else if let Some(v) = tag.strip_prefix('r') {
            if v.is_empty() {
                *cur = base.clone();
            } else if let Some(st) = doc.styles.get(&v.to_ascii_lowercase()) {
                *cur = st.clone();
            }
        }
    }
}

fn span_from_style(s: &AssStyle, text: String, karaoke: Option<(i64, i64)>) -> StyledSpan {
    StyledSpan {
        text,
        font_name: s.font_name.clone(),
        font_size: s.font_size,
        primary: s.primary,
        secondary: s.secondary,
        outline_color: s.outline_color,
        back_color: s.back_color,
        bold: s.bold,
        italic: s.italic,
        outline: s.outline,
        shadow: s.shadow,
        scale_x: s.scale_x,
        scale_y: s.scale_y,
        angle_z: s.angle_z,
        karaoke,
    }
}

fn parse_f32_list(s: &str) -> Vec<f32> {
    s.split(',').filter_map(|p| p.trim().parse::<f32>().ok()).collect()
}

/// Parse ASS color `&HAABBGGRR` or `&HBBGGRR&` (note: ASS alpha `00` = opaque, `FF` = transparent!).
pub fn parse_ass_color(raw: &str) -> Option<ColorRgba> {
    let hex = raw.trim().trim_start_matches("&H").trim_start_matches("&h").trim_end_matches('&');
    let v = u32::from_str_radix(hex, 16).ok()?;
    let r = (v & 0xFF) as u8;
    let g = ((v >> 8) & 0xFF) as u8;
    let b = ((v >> 16) & 0xFF) as u8;
    let a = if hex.len() > 6 {
        255u8.saturating_sub(((v >> 24) & 0xFF) as u8)
    } else {
        255
    };
    Some(ColorRgba { r, g, b, a })
}

fn parse_ass_alpha(raw: &str) -> Option<u8> {
    let hex = raw.trim().trim_start_matches("&H").trim_start_matches("&h").trim_end_matches('&');
    let v = u8::from_str_radix(hex, 16).ok()?;
    Some(255u8.saturating_sub(v))
}

fn parse_ass_time(s: &str) -> Option<i64> {
    let mut parts = s.trim().split(':');
    let h: i64 = parts.next()?.parse().ok()?;
    let m: i64 = parts.next()?.parse().ok()?;
    let sec_part = parts.next()?;
    let (sec, cs) = sec_part.split_once('.').unwrap_or((sec_part, "0"));
    let sc: i64 = sec.parse().ok()?;
    let ms = match cs.len() {
        0 => 0,
        1 => cs.parse::<i64>().ok()? * 100,
        2 => cs.parse::<i64>().ok()? * 10,
        _ => cs[..3].parse::<i64>().ok()?,
    };
    Some(((h * 3600 + m * 60 + sc) * 1000) + ms)
}

fn parse_srt_time(s: &str) -> Option<i64> {
    let clean = s.replace(',', ".");
    let parts: Vec<&str> = clean.split(':').collect();
    match parts.as_slice() {
        [h, m, s_ms] => {
            let (sec, ms_s) = s_ms.split_once('.').unwrap_or((s_ms, "0"));
            let ms = ms_s.get(..3).unwrap_or(ms_s).parse::<i64>().ok()?;
            Some((h.parse::<i64>().ok()? * 3600 + m.parse::<i64>().ok()? * 60 + sec.parse::<i64>().ok()?) * 1000 + ms)
        }
        [m, s_ms] => {
            let (sec, ms_s) = s_ms.split_once('.').unwrap_or((s_ms, "0"));
            let ms = ms_s.get(..3).unwrap_or(ms_s).parse::<i64>().ok()?;
            Some((m.parse::<i64>().ok()? * 60 + sec.parse::<i64>().ok()?) * 1000 + ms)
        }
        _ => None,
    }
}

fn strip_html_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_anime_ass_typesetting_pos_move_fade_rotate_and_karaoke() {
        let ass = r#"[Script Info]
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, ScaleX, ScaleY, Angle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV
Style: Sign,Noto Sans,64,&H0000FFFF,&H00FF0000,&H00000000,&H80000000,-1,0,100,100,0,3,1,8,20,20,20

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 2,0:00:01.00,0:00:05.00,Sign,,0,0,0,,{\an5\move(100,200,300,400,0,4000)\frz15\fad(500,500)\c&H00FF8800&\bord4}Shop Sign\N{\k50}Ka{\k50}ra
"#;
        let doc = SubtitleDoc::parse_auto(ass);
        assert_eq!(doc.play_res_x, 1920.0);
        assert_eq!(doc.play_res_y, 1080.0);
        assert_eq!(doc.cues.len(), 1);

        let mid = doc.active_cues(3000, 0);
        assert_eq!(mid.len(), 1);
        assert_eq!(mid[0].resolved_pos, Some((200.0, 300.0)));
        assert!((mid[0].fade_alpha - 1.0).abs() < 0.01);
        assert_eq!(mid[0].cue.lines.len(), 2);
        let first = &mid[0].cue.lines[0][0];
        assert_eq!(first.text, "Shop Sign");
        assert_eq!(first.angle_z, 15.0);
        assert_eq!(first.outline, 4.0);
        assert_eq!(first.primary, ColorRgba { r: 0x00, g: 0x88, b: 0xFF, a: 255 });
        assert_eq!(mid[0].cue.lines[1][0].karaoke, Some((0, 500)));
        assert_eq!(mid[0].cue.lines[1][1].karaoke, Some((500, 500)));

        // Fade-in halfway at t = 1250ms
        let fading = doc.active_cues(1250, 0);
        assert!((fading[0].fade_alpha - 0.5).abs() < 0.05);
    }

    #[test]
    fn parses_srt_and_vtt_cleanly() {
        let srt = "1\n00:00:01,500 --> 00:00:04,000\n<i>Hello</i> Holo!\nSecond line\n";
        let doc = SubtitleDoc::parse_auto(srt);
        let active = doc.active_cues(2000, 0);
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].cue.lines.len(), 2);
        assert_eq!(active[0].cue.lines[0][0].text, "Hello Holo!");
    }
}
