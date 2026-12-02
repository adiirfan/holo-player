//! Smooth motion: draws frames in between the video's own, so 24 frames a
//! second fill a 60 or 120 Hz screen with movement instead of repeats.
//!
//! Anime repeats each drawing for two or three frames. Frames that repeat the
//! last drawing are skipped, and the movement between two drawings is spread
//! over the time they were apart, so motion keeps its speed. A scene cut is
//! shown as it is, never blended.

/// What a newly decoded frame is, compared with the last new drawing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameKind {
    /// The same drawing again.
    Repeat,
    /// A new drawing to move towards.
    New,
    /// A different shot: shown at once, nothing in between.
    Cut,
}

/// Below this change (0-255 brightness, averaged over a tile) every tile
/// counts as unchanged: compression noise on a repeated drawing.
const REPEAT_BELOW: f32 = 1.5;
/// Above this average change over the whole picture it is a different shot.
const CUT_ABOVE: f32 = 48.0;

/// Judges a frame by how much each tile of the picture changed since the
/// last new drawing. A mouth moving in one tile is a new drawing even when
/// the rest is still, so repeats need every tile unchanged.
pub fn classify(tiles: &[f32]) -> FrameKind {
    if tiles.is_empty() {
        return FrameKind::Cut;
    }
    let mean = tiles.iter().sum::<f32>() / tiles.len() as f32;
    if mean > CUT_ABOVE {
        FrameKind::Cut
    } else if tiles.iter().all(|&t| t < REPEAT_BELOW) {
        FrameKind::Repeat
    } else {
        FrameKind::New
    }
}

/// Moving between drawings this far apart (in video frames) keeps their
/// spacing; further apart, the picture was holding still, and the move takes
/// one frame.
const LONGEST_SPAN_FRAMES: f64 = 3.5;

/// The video's frame rate from when its frames arrived (`at`, ms), once
/// they cover at least 1.5 s, rounded to the nearest common rate (23.976
/// reads as 24, and so does 22 while playback starts or frames are lost).
fn video_rate(at: &[f64]) -> Option<f64> {
    let (first, last) = (*at.first()?, *at.last()?);
    if at.len() < 24 || last - first < 1500.0 {
        return None;
    }
    let fps = (at.len() - 1) as f64 * 1000.0 / (last - first);
    let common = [24.0, 25.0, 30.0, 50.0, 60.0];
    let nearest = common.into_iter().min_by(|a, b| (fps - a).abs().total_cmp(&(fps - b).abs()))?;
    Some(if (fps / nearest - 1.0).abs() < 0.12 { nearest } else { fps.round() })
}

/// Works out the video's frame rate from when frames arrive. Skips the first
/// 48 frames after a start or seek, when frames come in bursts, and only
/// changes its answer when a new rate holds for two seconds.
#[derive(Clone, Debug, Default)]
struct RateMeter {
    arrivals: std::collections::VecDeque<f64>,
    seen: u32,
    fps: Option<f64>,
    other_since: Option<f64>,
}

impl RateMeter {
    fn add(&mut self, t: f64) {
        self.seen += 1;
        if self.seen <= 48 {
            return;
        }
        self.arrivals.push_back(t);
        while self.arrivals.front().is_some_and(|a| t - a > 2000.0) {
            self.arrivals.pop_front();
        }
        let Some(f) = video_rate(self.arrivals.make_contiguous()) else { return };
        match self.fps {
            None => self.fps = Some(f),
            Some(c) if c == f => self.other_since = None,
            Some(_) => {
                let since = *self.other_since.get_or_insert(t);
                if t - since >= 2000.0 {
                    self.fps = Some(f);
                    self.other_since = None;
                }
            }
        }
    }

    /// After a seek: measure again, keeping the last answer meanwhile.
    fn restart(&mut self) {
        self.arrivals.clear();
        self.seen = 0;
        self.other_since = None;
    }

    fn fps(&self) -> Option<f64> {
        self.fps
    }
}

/// How far into a move lasting `span` ms the picture `into` ms after its start
/// is (0 to 1). With `rate` 0 it follows the clock; otherwise the move is
/// rounded to whole video frames of `frame` ms and only `rate` evenly spaced
/// pictures are shown for each.
fn stepped(into: f64, span: f64, frame: f64, rate: u32) -> f32 {
    let into = into.max(0.0);
    if rate == 0 {
        return (into / span).clamp(0.0, 1.0) as f32;
    }
    let frames = (span / frame).round().max(1.0);
    let steps = frames * rate as f64;
    let k = (into / (frame / rate as f64) + 1e-6).floor();
    (k / steps).clamp(0.0, 1.0) as f32
}

/// When to show which mix of the last two drawings. Times are milliseconds
/// on one clock.
#[derive(Clone, Debug, Default)]
pub struct Pacer {
    /// Typical time between decoded frames.
    frame_ms: Option<f64>,
    last_frame: Option<f64>,
    last_new: Option<f64>,
    /// The move towards the newest drawing: when it started and how long it takes.
    start: f64,
    span: f64,
}

impl Pacer {
    pub fn new() -> Pacer {
        Pacer::default()
    }

    /// A frame arrived at `now`.
    pub fn on_frame(&mut self, now: f64, kind: FrameKind) {
        if let Some(prev) = self.last_frame {
            let d = now - prev;
            if d > 0.0 && d < 200.0 {
                self.frame_ms = Some(match self.frame_ms {
                    Some(f) => f * 0.8 + d * 0.2,
                    None => d,
                });
            }
        }
        self.last_frame = Some(now);
        match kind {
            FrameKind::Repeat => {}
            FrameKind::Cut => {
                self.last_new = Some(now);
                self.span = 0.0;
            }
            FrameKind::New => {
                let frame = self.frame_ms.unwrap_or(1000.0 / 24.0);
                self.span = match self.last_new {
                    Some(prev) if now - prev <= LONGEST_SPAN_FRAMES * frame => now - prev,
                    Some(_) => frame,
                    None => 0.0,
                };
                self.start = now;
                self.last_new = Some(now);
            }
        }
    }

    /// Typical time between decoded frames, once known.
    pub fn frame_ms(&self) -> f64 {
        self.frame_ms.unwrap_or(1000.0 / 24.0)
    }

    /// How long the move towards the newest drawing takes (0 after a cut).
    pub fn span(&self) -> f64 {
        self.span
    }

    /// How far from the previous drawing to the newest one to show at
    /// `now`: 0 is the previous drawing, 1 the newest.
    pub fn phase(&self, now: f64) -> f32 {
        if self.span <= 0.0 {
            return 1.0;
        }
        ((now - self.start) / self.span).clamp(0.0, 1.0) as f32
    }

    /// Whether frames in between are still to be drawn.
    pub fn moving(&self, now: f64) -> bool {
        self.phase(now) < 1.0
    }

    /// Forget everything, as after a seek.
    pub fn reset(&mut self) {
        *self = Pacer::default();
    }
}

// ---- On the graphics chip ----

use crate::anime4k::{compile, Copier, Source, COPY2D_VS, SHOW_VS};
use glow::HasContext;

/// Brightness at half size, from the colour frame.
const LUMA_FS: &str = r#"#version 300 es
//! LUMA_FS
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_texel;
out vec4 o;
float y(vec2 p) { return dot(texture(u_tex, p).rgb, vec3(0.299, 0.587, 0.114)); }
void main() {
    vec2 d = 0.5 * u_texel;
    o = vec4(0.25 * (y(v_uv + vec2(-d.x, -d.y)) + y(v_uv + vec2(d.x, -d.y)) + y(v_uv + vec2(-d.x, d.y)) + y(v_uv + d)), 0.0, 0.0, 1.0);
}"#;

/// Half size again: the average of each 2x2.
const DOWN_FS: &str = r#"#version 300 es
//! DOWN_FS
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_texel;
out vec4 o;
void main() {
    vec2 d = 0.5 * u_texel;
    float v = texture(u_tex, v_uv + vec2(-d.x, -d.y)).r + texture(u_tex, v_uv + vec2(d.x, -d.y)).r
            + texture(u_tex, v_uv + vec2(-d.x, d.y)).r + texture(u_tex, v_uv + d).r;
    o = vec4(0.25 * v, 0.0, 0.0, 1.0);
}"#;

/// How much each 8x8 tile of the small picture changed, 0-255.
const DIFF_FS: &str = r#"#version 300 es
//! DIFF_FS
precision highp float;
uniform sampler2D u_a;
uniform sampler2D u_b;
uniform ivec2 u_size;
out vec4 o;
void main() {
    ivec2 base = ivec2(gl_FragCoord.xy) * 8;
    float sum = 0.0;
    float n = 0.0;
    for (int j = 0; j < 8; j++) {
        for (int i = 0; i < 8; i++) {
            ivec2 p = base + ivec2(i, j);
            if (p.x < u_size.x && p.y < u_size.y) {
                sum += abs(texelFetch(u_a, p, 0).r - texelFetch(u_b, p, 0).r);
                n += 1.0;
            }
        }
    }
    o = vec4(n > 0.0 ? sum / n : 0.0, 0.0, 0.0, 1.0);
}"#;

/// Where each spot of picture A went in picture B, by trying every offset
/// within RADIUS around the coarser guess and keeping the best match of the
/// 9 points spread over the 5x5 around it. Out: the move in full-size pixels.
/// RADIUS is filled in per program, so the loops have fixed sizes: the phone
/// chips this runs on are far slower with loops they cannot unroll.
const FLOW_FS: &str = r#"#version 300 es
//! FLOW_FS
precision highp float;
#define RADIUS __RADIUS__
in vec2 v_uv;
uniform sampler2D u_a;
uniform sampler2D u_b;
uniform sampler2D u_init;
uniform int u_has_init;
uniform vec2 u_size;
uniform float u_scale;
out vec4 o;
vec2 inv;
float cost(vec2 x, vec2 d, float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7, float a8) {
    vec2 q = (x + d) * inv;
    vec2 s = 2.0 * inv;
    float c = abs(a0 - texture(u_b, q + vec2(-s.x, -s.y)).r) + abs(a1 - texture(u_b, q + vec2(0.0, -s.y)).r)
            + abs(a2 - texture(u_b, q + vec2(s.x, -s.y)).r) + abs(a3 - texture(u_b, q + vec2(-s.x, 0.0)).r)
            + abs(a4 - texture(u_b, q).r) + abs(a5 - texture(u_b, q + vec2(s.x, 0.0)).r)
            + abs(a6 - texture(u_b, q + vec2(-s.x, s.y)).r) + abs(a7 - texture(u_b, q + vec2(0.0, s.y)).r)
            + abs(a8 - texture(u_b, q + s).r);
    return c / 9.0 + 0.001 * length(d);
}
#define COST(d) cost(x, d, a0, a1, a2, a3, a4, a5, a6, a7, a8)
void main() {
    inv = 1.0 / u_size;
    vec2 x = v_uv * u_size;
    vec2 s = 2.0 * inv;
    float a0 = texture(u_a, v_uv + vec2(-s.x, -s.y)).r, a1 = texture(u_a, v_uv + vec2(0.0, -s.y)).r, a2 = texture(u_a, v_uv + vec2(s.x, -s.y)).r;
    float a3 = texture(u_a, v_uv + vec2(-s.x, 0.0)).r, a4 = texture(u_a, v_uv).r, a5 = texture(u_a, v_uv + vec2(s.x, 0.0)).r;
    float a6 = texture(u_a, v_uv + vec2(-s.x, s.y)).r, a7 = texture(u_a, v_uv + vec2(0.0, s.y)).r, a8 = texture(u_a, v_uv + s).r;
    // Where to start: the coarser level's guess here, or next to here (for
    // the edges of moving things), or standing still - whichever fits best.
    vec2 init = vec2(0.0);
    if (u_has_init == 1) {
        float ic = COST(init);
        vec2 g;
#define TRY_START(v, bonus) g = (v); { float c = COST(g) - (bonus); if (c < ic) { ic = c; init = g; } }
        TRY_START(texture(u_init, v_uv).rg / u_scale, 0.002)
        TRY_START(texture(u_init, v_uv + vec2(s.x, 0.0)).rg / u_scale, 0.0)
        TRY_START(texture(u_init, v_uv - vec2(s.x, 0.0)).rg / u_scale, 0.0)
        TRY_START(texture(u_init, v_uv + vec2(0.0, s.y)).rg / u_scale, 0.0)
        TRY_START(texture(u_init, v_uv - vec2(0.0, s.y)).rg / u_scale, 0.0)
    }
    float best = 1e9;
    vec2 bestd = init;
    for (int dy = -RADIUS; dy <= RADIUS; dy++) {
        for (int dx = -RADIUS; dx <= RADIUS; dx++) {
            vec2 step = vec2(float(dx), float(dy));
            float c = COST(init + step) + 0.002 * length(step);
            if (c < best) {
                best = c;
                bestd = init + step;
            }
        }
    }
    // A fraction of a step: fit a curve through the costs either side.
    float c0 = COST(bestd);
    float cl = COST(bestd - vec2(1.0, 0.0)), cr = COST(bestd + vec2(1.0, 0.0));
    float cu = COST(bestd - vec2(0.0, 1.0)), cd = COST(bestd + vec2(0.0, 1.0));
    float sx = cl - 2.0 * c0 + cr, sy = cu - 2.0 * c0 + cd;
    vec2 frac = vec2(sx > 1e-5 ? clamp(0.5 * (cl - cr) / sx, -0.5, 0.5) : 0.0,
                     sy > 1e-5 ? clamp(0.5 * (cu - cd) / sy, -0.5, 0.5) : 0.0);
    o = vec4((bestd + frac) * u_scale, best, 1.0);
}"#;

/// Each move replaced by the median of the 3x3 around it, per direction:
/// single wrong matches disappear, edges between moving things stay sharp.
const MEDIAN_FS: &str = r#"#version 300 es
//! MEDIAN_FS
precision highp float;
uniform sampler2D u_tex;
out vec4 o;
#define S2(a, b) { float t_ = min(a, b); b = max(a, b); a = t_; }
// Median of nine by a fixed sorting network on plain values (some drivers
// fail on arrays passed to functions).
float med9(float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7, float v8) {
    S2(v1, v2) S2(v4, v5) S2(v7, v8) S2(v0, v1) S2(v3, v4) S2(v6, v7)
    S2(v1, v2) S2(v4, v5) S2(v7, v8) S2(v0, v3) S2(v5, v8) S2(v4, v7)
    S2(v3, v6) S2(v1, v4) S2(v2, v5) S2(v4, v7) S2(v4, v2) S2(v6, v4)
    S2(v4, v2)
    return v4;
}
vec2 at(ivec2 c, ivec2 last, int i, int j) {
    return texelFetch(u_tex, clamp(c + ivec2(i, j), ivec2(0), last), 0).rg;
}
void main() {
    ivec2 c = ivec2(gl_FragCoord.xy);
    ivec2 last = textureSize(u_tex, 0) - 1;
    vec2 a = at(c, last, -1, -1), b = at(c, last, 0, -1), d = at(c, last, 1, -1);
    vec2 e = at(c, last, -1, 0), f = at(c, last, 0, 0), g = at(c, last, 1, 0);
    vec2 h = at(c, last, -1, 1), k = at(c, last, 0, 1), m = at(c, last, 1, 1);
    o = vec4(med9(a.x, b.x, d.x, e.x, f.x, g.x, h.x, k.x, m.x),
             med9(a.y, b.y, d.y, e.y, f.y, g.y, h.y, k.y, m.y),
             texelFetch(u_tex, c, 0).b, 1.0);
}"#;

/// How unsure the moves are at each spot: forward and back disagree.
const UNSURE_FS: &str = r#"#version 300 es
//! UNSURE_FS
precision highp float;
in vec2 v_uv;
uniform sampler2D u_f;
uniform sampler2D u_b;
uniform vec2 u_vsize;
out vec4 o;
void main() {
    vec2 f = texture(u_f, v_uv).rg;
    vec2 back = texture(u_b, v_uv + f / u_vsize).rg;
    float err = length(f + back);
    o = vec4(smoothstep(2.0 + 0.2 * length(f), 5.0 + 0.4 * length(f), err), 0.0, 0.0, 1.0);
}"#;

/// Mean of each 8x8 block of the unsure map.
const BLOCK_FS: &str = r#"#version 300 es
//! BLOCK_FS
precision highp float;
uniform sampler2D u_tex;
out vec4 o;
void main() {
    ivec2 size = textureSize(u_tex, 0);
    ivec2 b = ivec2(gl_FragCoord.xy) * 8;
    float sum = 0.0;
    float n = 0.0;
    for (int j = 0; j < 8; j++) {
        for (int i = 0; i < 8; i++) {
            ivec2 p = b + ivec2(i, j);
            if (p.x < size.x && p.y < size.y) {
                sum += texelFetch(u_tex, p, 0).r;
                n += 1.0;
            }
        }
    }
    o = vec4(sum / max(n, 1.0), 0.0, 0.0, 1.0);
}"#;

/// The verdict for the whole picture, from the 8x8 block means: the worst
/// block, the mean, and the share of blocks that are mostly unsure (the one
/// the skip check uses).
const GATE_FS: &str = r#"#version 300 es
//! GATE_FS
precision highp float;
uniform sampler2D u_tex;
out vec4 o;
void main() {
    ivec2 size = textureSize(u_tex, 0);
    float worst = 0.0;
    float sum = 0.0;
    float bad = 0.0;
    float n = 0.0;
    for (int y = 0; y < 128; y++) {
        if (y >= size.y) break;
        for (int x = 0; x < 128; x++) {
            if (x >= size.x) break;
            float v = texelFetch(u_tex, ivec2(x, y), 0).r;
            worst = max(worst, v);
            sum += v;
            bad += step(0.5, v);
            n += 1.0;
        }
    }
    o = vec4(worst, sum / max(n, 1.0), bad / max(n, 1.0), 1.0);
}"#;

/// The picture `u_t` of the way from P to N. Each spot tries a few moves:
/// the one found for it, standing still (subtitles, credits, frame edges),
/// and the ones found next to it (edges of moving things). It takes the moves
/// under which P and N agree, weighted by how well they agree. Where none
/// agrees (something appeared, changed shape or was hidden) it blends the two
/// drawings instead of guessing.
const WARP_FS: &str = r#"#version 300 es
//! WARP_FS
precision highp float;
in vec2 v_uv;
uniform sampler2D u_p;
uniform sampler2D u_n;
uniform sampler2D u_f;
uniform sampler2D u_b;
uniform vec2 u_vsize;
uniform float u_t;
uniform int u_debug;
uniform sampler2D u_gate;
uniform float u_gate_max;
// x: how sharply the best move wins, y-z: mismatch where blending starts and
// is complete, w: how far away (in pixels of the working size) the
// neighbouring moves are taken from.
uniform vec4 u_tune;
out vec4 o;
vec3 sum_c;
float sum_w;
float best_e;
vec3 try_move(vec2 x, vec2 v) {
    vec3 a = texture(u_p, (x - u_t * v) / u_vsize).rgb;
    vec3 b = texture(u_n, (x + (1.0 - u_t) * v) / u_vsize).rgb;
    vec3 d = abs(a - b);
    float e = d.r + d.g + d.b;
    vec3 c = mix(a, b, u_t);
    float w = exp(-e * u_tune.x);
    sum_c += w * c;
    sum_w += w;
    best_e = min(best_e, e);
    return c;
}
void main() {
    vec2 x = v_uv * u_vsize;
    if (u_debug == 0 && texelFetch(u_gate, ivec2(0), 0).b > u_gate_max) {
        o = vec4(texture(u_n, v_uv).rgb, 1.0);
        return;
    }
    vec2 f = texture(u_f, v_uv).rg;
    vec2 off = u_tune.w / u_vsize;
    sum_c = vec3(0.0);
    sum_w = 0.0;
    best_e = 1e9;
    try_move(x, f);
    try_move(x, vec2(0.0));
    try_move(x, texture(u_f, v_uv + vec2(off.x, 0.0)).rg);
    try_move(x, texture(u_f, v_uv - vec2(off.x, 0.0)).rg);
    try_move(x, texture(u_f, v_uv + vec2(0.0, off.y)).rg);
    try_move(x, texture(u_f, v_uv - vec2(0.0, off.y)).rg);
    vec3 moved = sum_c / max(sum_w, 1e-6);
    vec3 plain = mix(texture(u_p, v_uv).rgb, texture(u_n, v_uv).rgb, u_t);
    float unsure = smoothstep(u_tune.y, u_tune.z, best_e);
    if (u_debug == 1) { o = vec4(vec3(unsure), 1.0); return; }
    if (u_debug == 2) { o = vec4(0.5 + f / 40.0, 0.5, 1.0); return; }
    o = vec4(clamp(mix(moved, plain, unsure), 0.0, 1.0), 1.0);
}"#;

/// A pair of drawings gets no frames in between when more than this share of
/// the picture (counted in 8x8 blocks of the finest search level) cannot be
/// followed: a flash or a change that is nearly a cut. Smaller unsure parts
/// are blended by the drawing step.
const GATE_MAX: f32 = 0.6;

/// The motion search works on a copy at most this many pixels big; the
/// picture itself is still drawn from the full frame.
const WORK_PIXELS: u32 = 1280 * 720;

/// The working size for a `w` x `h` frame: the same shape, at most
/// `WORK_PIXELS` big.
pub fn work_size(w: u32, h: u32) -> (u32, u32) {
    let area = w as f64 * h as f64;
    if area <= WORK_PIXELS as f64 {
        return (w, h);
    }
    let s = (WORK_PIXELS as f64 / area).sqrt();
    (((w as f64 * s).round() as u32).max(16), ((h as f64 * s).round() as u32).max(16))
}

/// Motion search per level, coarsest first: (size divisor, wide search).
/// The coarsest level searches 4 steps each way, the finer ones 1 around the best start.
/// How sharply the best move wins, the mismatch (summed over red, green and
/// blue, 0..3) where blending starts and is complete, and how far the
/// neighbouring moves are taken from.
const TUNE: [f32; 4] = [20.0, 0.15, 0.4, 12.0];

const LEVELS: [(u32, bool); 4] = [(32, true), (16, false), (8, false), (4, false)];

#[derive(Clone, Copy)]
struct Tex {
    t: glow::Texture,
    w: u32,
    h: u32,
}

/// One stored frame: the colours, and its brightness at 1/2 to 1/32 size.
struct Slot {
    rgba: Tex,
    levels: Vec<Tex>,
}

struct Prog {
    p: glow::Program,
    u: std::collections::HashMap<&'static str, Option<glow::UniformLocation>>,
}

impl Prog {
    unsafe fn new(gl: &glow::Context, vs: &str, fs: &str, names: &[&'static str]) -> Result<Prog, String> {
        unsafe {
            let p = compile(gl, vs, fs).map_err(|e| {
                let name = fs.lines().find(|l| l.starts_with("//!")).unwrap_or("a shader");
                format!("{name}: {e}")
            })?;
            let u = names.iter().map(|n| (*n, gl.get_uniform_location(p, n))).collect();
            Ok(Prog { p, u })
        }
    }
    fn u(&self, n: &str) -> Option<&glow::UniformLocation> {
        self.u.get(n).and_then(|x| x.as_ref())
    }
}

/// Draws in-between frames. Feed it every decoded frame with
/// [`push`](Self::push) and draw with [`draw`](Self::draw) on every screen refresh
/// while [`moving`](Self::moving).
pub struct Smooth {
    copier: Copier,
    luma: Prog,
    down: Prog,
    diff: Prog,
    flow_wide: Prog,
    flow: Prog,
    median: Prog,
    warp: Prog,
    unsure: Prog,
    gate: Prog,
    block: Prog,
    vao: glow::VertexArray,
    fbo: glow::Framebuffer,
    /// Stored frames: the pair on screen, the next pair, the two newest
    /// drawings and the incoming frame share these.
    slots: Vec<Slot>,
    prev: usize,
    cur: usize,
    incoming: usize,
    drawings: usize,
    /// Forward (previous to newest) and backward moves, per search level.
    fwd: Vec<Tex>,
    bwd: Vec<Tex>,
    /// Scratch per level for the median filter.
    scratch: Vec<Tex>,
    /// Unsure map at the finest search level, and the one-number verdict.
    unsure_map: Option<Tex>,
    block_map: Option<Tex>,
    gate_tex: Option<Tex>,
    tiles: Option<Tex>,
    size: (u32, u32),
    /// Size the motion search works at.
    work: (u32, u32),
    /// The search back from the newest drawing still has to run.
    pending: bool,
    /// The change check of the incoming frame is on its way back from the
    /// chip: when the frame arrived, and the signal that the answer is in.
    awaiting: Option<f64>,
    fence: Option<glow::Fence>,
    readback: Option<glow::Buffer>,
    /// Frames seen since the last `take_counts`: new drawings, repeats, cuts.
    counts: [u32; 3],
    /// Finished moves (forward, back, verdict), one set per pair that is on
    /// screen or waiting for its turn, and one spare.
    results: Vec<Moves>,
    /// The move on screen, and the next one, ready and waiting for its time.
    shown: Option<Turn>,
    queued: Option<Turn>,
    /// When the newest drawing arrived and how long its move takes.
    work_arrived: f64,
    work_span: f64,
    pacer: Pacer,
    /// Last frame's kind and the time the motion search took, for the log.
    pub last_kind: FrameKind,
    pub last_cost_ms: f32,
    /// 0 draws the picture; 1 shows where it is unsure, 2 the moves it found.
    pub debug: i32,
    /// Share of unsure picture above which a pair gets no frames in between.
    pub gate_max: f32,
    /// Drawing settings, see `WARP_FS`.
    pub tune: [f32; 4],
    /// Pictures per video frame: 2 turns 24 frames a second into 48. 0 draws
    /// a new picture on every screen refresh.
    pub rate: u32,
    /// The video's frame rate as measured; kept across seeks.
    rates: RateMeter,
    /// The frame rate the video says it has, which wins over the measured one.
    pub given_fps: Option<f64>,
}

/// The moves found for one pair of drawings.
#[derive(Clone, Copy)]
struct Moves {
    fwd: Tex,
    bwd: Tex,
    gate: Tex,
}

/// One move on screen: from drawing `p` to drawing `n` (slot numbers), with
/// the moves in `results[moves]` (none: show `n` as it is), from `start` for
/// `span` milliseconds.
#[derive(Clone, Copy)]
struct Turn {
    p: usize,
    n: usize,
    moves: Option<usize>,
    start: f64,
    span: f64,
}

/// Frames stored at once; see `Smooth::slots`.
const SLOTS: usize = 5;

unsafe fn make_tex(gl: &glow::Context, w: u32, h: u32, format: u32) -> Result<Tex, String> {
    unsafe {
        let t = gl.create_texture()?;
        gl.bind_texture(glow::TEXTURE_2D, Some(t));
        gl.tex_storage_2d(glow::TEXTURE_2D, 1, format, w.max(1) as i32, h.max(1) as i32);
        for (k, v) in [
            (glow::TEXTURE_MIN_FILTER, glow::LINEAR),
            (glow::TEXTURE_MAG_FILTER, glow::LINEAR),
            (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
            (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
        ] {
            gl.tex_parameter_i32(glow::TEXTURE_2D, k, v as i32);
        }
        gl.bind_texture(glow::TEXTURE_2D, None);
        Ok(Tex { t, w: w.max(1), h: h.max(1) })
    }
}

impl Smooth {
    pub fn new(gl: &glow::Context) -> Result<Smooth, String> {
        unsafe {
            let copier = Copier::new(gl)?;
            let luma = Prog::new(gl, COPY2D_VS, LUMA_FS, &["u_tex", "u_texel"])?;
            let down = Prog::new(gl, COPY2D_VS, DOWN_FS, &["u_tex", "u_texel"])?;
            let diff = Prog::new(gl, COPY2D_VS, DIFF_FS, &["u_a", "u_b", "u_size"])?;
            let names = ["u_a", "u_b", "u_init", "u_has_init", "u_size", "u_scale"];
            let flow_wide = Prog::new(gl, COPY2D_VS, &FLOW_FS.replace("__RADIUS__", "4"), &names)?;
            let flow = Prog::new(gl, COPY2D_VS, &FLOW_FS.replace("__RADIUS__", "1"), &names)?;
            let median = Prog::new(gl, COPY2D_VS, MEDIAN_FS, &["u_tex"])?;
            let warp = Prog::new(gl, SHOW_VS, WARP_FS, &["u_rect", "u_screen", "u_p", "u_n", "u_f", "u_b", "u_vsize", "u_t", "u_debug", "u_gate", "u_gate_max", "u_tune"])?;
            let unsure = Prog::new(gl, COPY2D_VS, UNSURE_FS, &["u_f", "u_b", "u_vsize"])?;
            let gate = Prog::new(gl, COPY2D_VS, GATE_FS, &["u_tex"])?;
            let block = Prog::new(gl, COPY2D_VS, BLOCK_FS, &["u_tex"])?;
            Ok(Smooth {
                copier,
                luma,
                down,
                diff,
                flow_wide,
                flow,
                median,
                warp,
                unsure,
                gate,
                block,
                vao: gl.create_vertex_array()?,
                fbo: gl.create_framebuffer()?,
                slots: Vec::new(),
                prev: 0,
                cur: 0,
                incoming: 1,
                drawings: 0,
                fwd: Vec::new(),
                bwd: Vec::new(),
                scratch: Vec::new(),
                unsure_map: None,
                block_map: None,
                gate_tex: None,
                tiles: None,
                size: (0, 0),
                results: Vec::new(),
                shown: None,
                queued: None,
                work_arrived: 0.0,
                work_span: 0.0,
                work: (0, 0),
                pending: false,
                awaiting: None,
                fence: None,
                readback: None,
                counts: [0; 3],
                pacer: Pacer::new(),
                last_kind: FrameKind::Cut,
                last_cost_ms: 0.0,
                tune: TUNE,
                rate: 0,
                rates: RateMeter::default(),
                given_fps: None,
                gate_max: GATE_MAX,
                debug: 0,
            })
        }
    }

    unsafe fn free_targets(&mut self, gl: &glow::Context) {
        unsafe {
            for s in self.slots.drain(..) {
                gl.delete_texture(s.rgba.t);
                for l in s.levels {
                    gl.delete_texture(l.t);
                }
            }
            if let Some(f) = self.fence.take() {
                gl.delete_sync(f);
            }
            if let Some(b) = self.readback.take() {
                gl.delete_buffer(b);
            }
            self.awaiting = None;
            for m in self.results.drain(..) {
                for t in [m.fwd, m.bwd, m.gate] {
                    gl.delete_texture(t.t);
                }
            }
            self.shown = None;
            self.queued = None;
            for t in self.fwd.drain(..).chain(self.bwd.drain(..)).chain(self.scratch.drain(..)).chain(self.tiles.take()).chain(self.unsure_map.take()).chain(self.block_map.take()).chain(self.gate_tex.take()) {
                gl.delete_texture(t.t);
            }
        }
    }

    unsafe fn ensure(&mut self, gl: &glow::Context, w: u32, h: u32) -> Result<(), String> {
        if self.size == (w, h) && !self.slots.is_empty() {
            return Ok(());
        }
        unsafe {
            self.free_targets(gl);
            let (fw, fh) = (w, h);
            let (w, h) = work_size(fw, fh);
            self.work = (w, h);
            for _ in 0..SLOTS {
                let rgba = make_tex(gl, fw, fh, glow::RGBA8)?;
                let mut levels = Vec::new();
                for d in [2u32, 4, 8, 16, 32] {
                    levels.push(make_tex(gl, w.div_ceil(d), h.div_ceil(d), glow::R8)?);
                }
                self.slots.push(Slot { rgba, levels });
            }
            for &(d, _) in &LEVELS {
                self.fwd.push(make_tex(gl, w.div_ceil(d), h.div_ceil(d), glow::RGBA16F)?);
                self.bwd.push(make_tex(gl, w.div_ceil(d), h.div_ceil(d), glow::RGBA16F)?);
                self.scratch.push(make_tex(gl, w.div_ceil(d), h.div_ceil(d), glow::RGBA16F)?);
            }
            let fine = LEVELS[LEVELS.len() - 1].0;
            let (uw, uh) = (w.div_ceil(fine), h.div_ceil(fine));
            self.unsure_map = Some(make_tex(gl, uw, uh, glow::R8)?);
            self.block_map = Some(make_tex(gl, uw.div_ceil(8), uh.div_ceil(8), glow::R8)?);
            self.gate_tex = Some(make_tex(gl, 1, 1, glow::RGBA8)?);
            for _ in 0..3 {
                self.results.push(Moves {
                    fwd: make_tex(gl, uw, uh, glow::RGBA16F)?,
                    bwd: make_tex(gl, uw, uh, glow::RGBA16F)?,
                    gate: make_tex(gl, 1, 1, glow::RGBA8)?,
                });
            }
            let l8 = self.slots[0].levels[2];
            let tiles = make_tex(gl, l8.w.div_ceil(8), l8.h.div_ceil(8), glow::RGBA8)?;
            self.tiles = Some(tiles);
            let b = gl.create_buffer()?;
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(b));
            gl.buffer_data_size(glow::PIXEL_PACK_BUFFER, (tiles.w * tiles.h * 4) as i32, glow::STREAM_READ);
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None);
            self.readback = Some(b);
        }
        self.size = (w, h);
        self.forget();
        Ok(())
    }

    unsafe fn target(&self, gl: &glow::Context, t: Tex) {
        unsafe {
            gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(t.t), 0);
            gl.viewport(0, 0, t.w as i32, t.h as i32);
        }
    }

    unsafe fn bind(&self, gl: &glow::Context, unit: u32, t: Tex) {
        unsafe {
            gl.active_texture(glow::TEXTURE0 + unit);
            gl.bind_texture(glow::TEXTURE_2D, Some(t.t));
        }
    }

    /// A decoded frame (`w` x `h`) arrived at `now_ms`. It is stored and
    /// checked on the chip; what it was is known on a later `advance`.
    pub fn push(&mut self, gl: &glow::Context, src: Source, w: u32, h: u32, now_ms: f64) -> Result<(), String> {
        if w == 0 || h == 0 {
            return Err("no picture yet".into());
        }
        let started = std::time::Instant::now();
        unsafe {
            self.ensure(gl, w, h)?;
            // The incoming slot is about to be overwritten: finish with it.
            self.settle(gl, now_ms);
            self.begin_pass(gl);
            let inc = self.incoming;
            self.target(gl, self.slots[inc].rgba);
            self.copier.copy(gl, src);
            // Brightness pyramid.
            let mut from = self.slots[inc].rgba;
            for (i, l) in self.slots[inc].levels.clone().into_iter().enumerate() {
                let prog = if i == 0 { &self.luma } else { &self.down };
                self.target(gl, l);
                gl.use_program(Some(prog.p));
                self.bind(gl, 0, from);
                gl.uniform_1_i32(prog.u("u_tex"), 0);
                gl.uniform_2_f32(prog.u("u_texel"), 0.5 / l.w as f32, 0.5 / l.h as f32);
                gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
                from = l;
            }
            if self.drawings == 0 {
                self.end_pass(gl);
                self.take(gl, FrameKind::Cut, now_ms);
            } else {
                self.check_change(gl, inc, self.cur)?;
                self.end_pass(gl);
                self.awaiting = Some(now_ms);
            }
        }
        self.last_cost_ms = started.elapsed().as_secs_f32() * 1000.0;
        Ok(())
    }

    /// Does the next piece of waiting work, if any: reading the change check
    /// once the chip has answered, then the search forward, then the search
    /// back. Call it once a refresh, before `draw`.
    pub fn advance(&mut self, gl: &glow::Context, now_ms: f64) {
        self.roll(now_ms);
        unsafe {
            if self.awaiting.is_some() {
                self.read_change(gl, false);
            } else if self.pending {
                self.search_back(gl, now_ms);
            }
        }
    }

    /// Does all waiting work now, blocking if the chip has not answered yet.
    pub fn settle(&mut self, gl: &glow::Context, now_ms: f64) {
        unsafe {
            if self.awaiting.is_some() {
                self.read_change(gl, true);
            }
            if self.pending {
                self.search_back(gl, now_ms);
            }
        }
    }

    /// The skip check's verdict for the last pair (0 sure .. 1 unsure); reads
    /// back from the chip, so only for tools.
    pub fn gate_value(&self, gl: &glow::Context) -> [f32; 3] {
        let Some(g) = self.gate_tex else { return [0.0; 3] };
        let mut px = [0u8; 4];
        unsafe {
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.fbo));
            gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(g.t), 0);
            gl.read_pixels(0, 0, 1, 1, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelPackData::Slice(Some(&mut px)));
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }
        [px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0]
    }

    /// How many new drawings, repeats and cuts were seen since the last call.
    pub fn take_counts(&mut self) -> [u32; 3] {
        std::mem::take(&mut self.counts)
    }

    unsafe fn begin_pass(&self, gl: &glow::Context) {
        unsafe {
            gl.disable(glow::BLEND);
            gl.disable(glow::SCISSOR_TEST);
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.fbo));
            gl.bind_vertex_array(Some(self.vao));
        }
    }

    unsafe fn end_pass(&self, gl: &glow::Context) {
        unsafe {
            for unit in 0..4 {
                gl.active_texture(glow::TEXTURE0 + unit);
                gl.bind_texture(glow::TEXTURE_2D, None);
            }
            gl.active_texture(glow::TEXTURE0);
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }
    }

    /// Starts the per-tile change check between two stored frames; the
    /// answer is copied out without waiting for it.
    unsafe fn check_change(&mut self, gl: &glow::Context, a: usize, b: usize) -> Result<(), String> {
        let (Some(tiles), Some(buf)) = (self.tiles, self.readback) else { return Ok(()) };
        let la = self.slots[a].levels[2];
        let lb = self.slots[b].levels[2];
        unsafe {
            self.target(gl, tiles);
            gl.use_program(Some(self.diff.p));
            self.bind(gl, 0, la);
            self.bind(gl, 1, lb);
            gl.uniform_1_i32(self.diff.u("u_a"), 0);
            gl.uniform_1_i32(self.diff.u("u_b"), 1);
            gl.uniform_2_i32(self.diff.u("u_size"), la.w as i32, la.h as i32);
            gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(buf));
            gl.read_pixels(0, 0, tiles.w as i32, tiles.h as i32, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelPackData::BufferOffset(0));
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None);
            if let Some(old) = self.fence.take() {
                gl.delete_sync(old);
            }
            self.fence = Some(gl.fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0)?);
            gl.flush();
        }
        Ok(())
    }

    /// Reads the change check of the incoming frame; without `wait`, only if
    /// the chip has already answered.
    unsafe fn read_change(&mut self, gl: &glow::Context, wait: bool) {
        let (Some(arrived), Some(tiles), Some(buf)) = (self.awaiting, self.tiles, self.readback) else { return };
        unsafe {
            if let Some(f) = self.fence {
                let (flags, timeout) = if wait { (glow::SYNC_FLUSH_COMMANDS_BIT, 100_000_000) } else { (0, 0) };
                let status = gl.client_wait_sync(f, flags, timeout);
                if status == glow::TIMEOUT_EXPIRED && !wait {
                    return;
                }
                gl.delete_sync(f);
                self.fence = None;
            }
            let len = (tiles.w * tiles.h * 4) as i32;
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(buf));
            let ptr = gl.map_buffer_range(glow::PIXEL_PACK_BUFFER, 0, len, glow::MAP_READ_BIT);
            let kind = if ptr.is_null() {
                FrameKind::Cut
            } else {
                let px = std::slice::from_raw_parts(ptr, len as usize);
                let t: Vec<f32> = px.chunks(4).map(|c| c[0] as f32).collect();
                gl.unmap_buffer(glow::PIXEL_PACK_BUFFER);
                classify(&t)
            };
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None);
            self.awaiting = None;
            self.take(gl, kind, arrived);
        }
    }

    /// Acts on what the incoming frame turned out to be.
    unsafe fn take(&mut self, gl: &glow::Context, kind: FrameKind, arrived: f64) {
        self.counts[match kind {
            FrameKind::New => 0,
            FrameKind::Repeat => 1,
            FrameKind::Cut => 2,
        }] += 1;
        self.pacer.on_frame(arrived, kind);
        self.rates.add(arrived);
        self.last_kind = kind;
        if kind == FrameKind::Repeat {
            return;
        }
        // The incoming frame becomes the newest drawing.
        let inc = self.incoming;
        self.prev = self.cur;
        self.cur = inc;
        self.pending = false;
        let paired = kind == FrameKind::New && self.drawings > 0;
        self.drawings = (self.drawings + 1).min(2);
        self.incoming = self.free_slot();
        if paired {
            self.work_arrived = arrived;
            self.work_span = self.pacer.span();
            // The search back runs on the next refresh, so that no single
            // refresh carries all of the work.
            unsafe {
                self.begin_pass(gl);
                self.search(gl, self.prev, self.cur, true);
                self.end_pass(gl);
            }
            self.pending = true;
        } else {
            // A cut, or the first frame: shown as it is, at its turn.
            let start = arrived + self.delay();
            self.enqueue(Turn { p: inc, n: inc, moves: None, start, span: 0.0 });
        }
    }

    /// How late the picture runs: one frame, so that the moves towards a new
    /// drawing are found before its turn comes and every move plays in full.
    fn delay(&self) -> f64 {
        self.pacer.frame_ms()
    }

    unsafe fn search_back(&mut self, gl: &glow::Context, _now_ms: f64) {
        unsafe {
            self.begin_pass(gl);
            self.search(gl, self.cur, self.prev, false);
            self.judge(gl);
            self.end_pass(gl);
        }
        self.pending = false;
        // Keep the finished moves in a spare set; the working ones are reused.
        let used = [self.shown.and_then(|t| t.moves), self.queued.and_then(|t| t.moves)];
        let Some(spare) = (0..self.results.len()).find(|i| !used.contains(&Some(*i))) else { return };
        let r = &mut self.results[spare];
        if let (Some(f), Some(b), Some(g)) = (self.fwd.last_mut(), self.bwd.last_mut(), self.gate_tex.as_mut()) {
            std::mem::swap(f, &mut r.fwd);
            std::mem::swap(b, &mut r.bwd);
            std::mem::swap(g, &mut r.gate);
        }
        let start = self.work_arrived + self.delay();
        self.enqueue(Turn { p: self.prev, n: self.cur, moves: Some(spare), start, span: self.work_span });
    }

    /// Lines a move up after the one on screen. If one is already waiting, it
    /// goes on screen now, so the picture never falls further behind.
    fn enqueue(&mut self, t: Turn) {
        if self.shown.is_none() {
            self.shown = Some(t);
        } else {
            if let Some(q) = self.queued.take() {
                self.shown = Some(q);
            }
            self.queued = Some(t);
        }
    }

    /// A slot no pair on screen, waiting pair or newest drawing uses.
    fn free_slot(&self) -> usize {
        let mut used = vec![self.prev, self.cur];
        for t in [self.shown, self.queued].into_iter().flatten() {
            used.push(t.p);
            used.push(t.n);
        }
        (0..SLOTS).find(|i| !used.contains(i)).unwrap_or((self.cur + 1) % SLOTS)
    }

    /// The move to draw at `now_ms`: the waiting one once its time has come.
    fn turn_at(&self, now_ms: f64) -> Option<Turn> {
        match self.queued {
            Some(q) if now_ms >= q.start => Some(q),
            _ => self.shown,
        }
    }

    /// Puts the waiting move on screen once its time has come.
    fn roll(&mut self, now_ms: f64) {
        if let Some(q) = self.queued
            && now_ms >= q.start
        {
            self.shown = Some(q);
            self.queued = None;
        }
    }

    /// Finds where each spot of frame `a` moved to in frame `b`, coarse to fine.
    unsafe fn search(&self, gl: &glow::Context, a: usize, b: usize, forward: bool) {
        let out = if forward { &self.fwd } else { &self.bwd };
        unsafe {
            for (i, &(d, wide)) in LEVELS.iter().enumerate() {
                let flow = if wide { &self.flow_wide } else { &self.flow };
                gl.use_program(Some(flow.p));
                gl.uniform_1_i32(flow.u("u_a"), 0);
                gl.uniform_1_i32(flow.u("u_b"), 1);
                gl.uniform_1_i32(flow.u("u_init"), 2);
                // Level index in the pyramid: 1/2 is 0, so 1/d is log2(d) - 1.
                let li = d.trailing_zeros() as usize - 1;
                let (la, lb) = (self.slots[a].levels[li], self.slots[b].levels[li]);
                self.target(gl, self.scratch[i]);
                self.bind(gl, 0, la);
                self.bind(gl, 1, lb);
                if i > 0 {
                    self.bind(gl, 2, out[i - 1]);
                }
                gl.uniform_1_i32(flow.u("u_has_init"), (i > 0) as i32);
                gl.uniform_2_f32(flow.u("u_size"), la.w as f32, la.h as f32);
                gl.uniform_1_f32(flow.u("u_scale"), d as f32);
                gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
                self.target(gl, out[i]);
                gl.use_program(Some(self.median.p));
                self.bind(gl, 0, self.scratch[i]);
                gl.uniform_1_i32(self.median.u("u_tex"), 0);
                gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
            }
        }
    }

    /// Fills the one-number verdict on how far the moves can be trusted.
    unsafe fn judge(&self, gl: &glow::Context) {
        let (Some(map), Some(blocks), Some(gate)) = (self.unsure_map, self.block_map, self.gate_tex) else { return };
        let (f, b) = (*self.fwd.last().unwrap(), *self.bwd.last().unwrap());
        unsafe {
            self.target(gl, map);
            gl.use_program(Some(self.unsure.p));
            self.bind(gl, 0, f);
            self.bind(gl, 1, b);
            gl.uniform_1_i32(self.unsure.u("u_f"), 0);
            gl.uniform_1_i32(self.unsure.u("u_b"), 1);
            gl.uniform_2_f32(self.unsure.u("u_vsize"), self.work.0 as f32, self.work.1 as f32);
            gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
            self.target(gl, blocks);
            gl.use_program(Some(self.block.p));
            self.bind(gl, 0, map);
            gl.uniform_1_i32(self.block.u("u_tex"), 0);
            gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
            self.target(gl, gate);
            gl.use_program(Some(self.gate.p));
            self.bind(gl, 0, blocks);
            gl.uniform_1_i32(self.gate.u("u_tex"), 0);
            gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
        }
    }

    pub fn has_output(&self) -> bool {
        self.shown.is_some()
    }

    /// Whether in-between frames are still to come: keep drawing every refresh.
    pub fn moving(&self, now_ms: f64) -> bool {
        self.awaiting.is_some() || self.pending || self.queued.is_some() || self.phase(now_ms) < 1.0
    }

    /// The screen refresh rate that suits the chosen `rate`, once the video's
    /// frame rate is known; 0 for no preference.
    pub fn wanted_refresh(&self) -> f32 {
        match self.given_fps.or(self.rates.fps()) {
            Some(fps) if self.rate > 0 => (fps * self.rate as f64) as f32,
            _ => 0.0,
        }
    }

    /// How far into the move on screen `now_ms` is (1 = its newer drawing).
    pub fn phase(&self, now_ms: f64) -> f32 {
        match self.turn_at(now_ms) {
            Some(t) if t.moves.is_some() && t.span > 0.0 => {
                let frame = self.given_fps.or(self.rates.fps()).map_or(self.pacer.frame_ms(), |f| 1000.0 / f);
                stepped(now_ms - t.start, t.span, frame, self.rate)
            }
            _ => 1.0,
        }
    }

    /// Draws the picture for `now_ms` into `rect` (x, y, w, h in screen pixels, top-left origin).
    pub fn draw(&self, gl: &glow::Context, rect: (f32, f32, f32, f32), screen: (u32, u32), now_ms: f64) {
        let Some(turn) = self.turn_at(now_ms) else { return };
        let t = self.phase(now_ms);
        let (p, n) = (self.slots[turn.p].rgba, self.slots[turn.n].rgba);
        let moves = turn.moves.map(|i| self.results[i]);
        unsafe {
            gl.viewport(0, 0, screen.0 as i32, screen.1 as i32);
            gl.disable(glow::BLEND);
            gl.use_program(Some(self.warp.p));
            gl.bind_vertex_array(Some(self.vao));
            self.bind(gl, 0, p);
            self.bind(gl, 1, n);
            // Without moves the picture is the newer drawing as it is (t = 1).
            self.bind(gl, 2, moves.map_or(n, |m| m.fwd));
            self.bind(gl, 3, moves.map_or(n, |m| m.bwd));
            self.bind(gl, 4, moves.map_or(n, |m| m.gate));
            gl.uniform_1_i32(self.warp.u("u_p"), 0);
            gl.uniform_1_i32(self.warp.u("u_n"), 1);
            gl.uniform_1_i32(self.warp.u("u_f"), 2);
            gl.uniform_1_i32(self.warp.u("u_b"), 3);
            gl.uniform_1_i32(self.warp.u("u_gate"), 4);
            gl.uniform_2_f32(self.warp.u("u_vsize"), self.work.0 as f32, self.work.1 as f32);
            gl.uniform_1_f32(self.warp.u("u_t"), t);
            gl.uniform_1_i32(self.warp.u("u_debug"), self.debug);
            gl.uniform_1_f32(self.warp.u("u_gate_max"), if moves.is_some() { self.gate_max } else { 2.0 });
            gl.uniform_4_f32(self.warp.u("u_tune"), self.tune[0], self.tune[1], self.tune[2], self.tune[3]);
            gl.uniform_4_f32(self.warp.u("u_rect"), rect.0, rect.1, rect.2, rect.3);
            gl.uniform_2_f32(self.warp.u("u_screen"), screen.0 as f32, screen.1 as f32);
            gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
            for unit in 0..5 {
                gl.active_texture(glow::TEXTURE0 + unit);
                gl.bind_texture(glow::TEXTURE_2D, None);
            }
            gl.active_texture(glow::TEXTURE0);
        }
    }

    /// Forget the stored frames, as after a seek or a new episode.
    pub fn reset(&mut self) {
        self.forget();
    }

    fn forget(&mut self) {
        self.drawings = 0;
        self.prev = 0;
        self.cur = 0;
        self.incoming = 1;
        self.pending = false;
        self.awaiting = None;
        self.shown = None;
        self.queued = None;
        self.rates.restart();
        self.pacer.reset();
    }

    pub fn delete(mut self, gl: &glow::Context) {
        unsafe {
            self.free_targets(gl);
            for p in [&self.luma, &self.down, &self.diff, &self.flow_wide, &self.flow, &self.median, &self.warp, &self.unsure, &self.gate, &self.block] {
                gl.delete_program(p.p);
            }
            self.copier.delete(gl);
            gl.delete_vertex_array(self.vao);
            gl.delete_framebuffer(self.fbo);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_rate_meter_ignores_the_start_and_short_wobbles() {
        let mut m = RateMeter::default();
        // A burst while playback starts: 30 frames in under a second.
        let mut t = 0.0;
        for _ in 0..30 {
            m.add(t);
            t += 33.0;
        }
        for _ in 0..60 {
            m.add(t);
            t += 1001.0 / 24.0;
        }
        assert_eq!(m.fps(), Some(24.0), "the start burst is not taken as 30");
        // One second at 25 does not change it; three seconds do.
        for _ in 0..25 {
            m.add(t);
            t += 40.0;
        }
        assert_eq!(m.fps(), Some(24.0));
        for _ in 0..75 {
            m.add(t);
            t += 40.0;
        }
        assert_eq!(m.fps(), Some(25.0));
    }

    #[test]
    fn a_few_lost_frames_still_read_as_24() {
        // 23.976 frames a second with one in 25 lost: about 23 arrive.
        let at: Vec<f64> = (0..60).filter(|k| k % 25 != 7).map(|k| k as f64 * 1001.0 / 24.0).collect();
        assert_eq!(video_rate(&at), Some(24.0));
        // While playback starts, far fewer arrive at first.
        let slow: Vec<f64> = (0..40).map(|k| k as f64 * 1000.0 / 22.0).collect();
        assert_eq!(video_rate(&slow), Some(24.0));
    }

    #[test]
    fn the_video_rate_is_read_from_two_seconds_of_frames_on_a_60_hz_screen() {
        // 23.976 frames a second, each seen on the next 60 Hz refresh.
        let at: Vec<f64> = (0..60).map(|k| ((k as f64 * 1001.0 / 24.0) / (1000.0 / 60.0)).ceil() * (1000.0 / 60.0)).collect();
        assert_eq!(video_rate(&at[..10]), None, "too short to tell");
        assert_eq!(video_rate(&at), Some(24.0));
        let pal: Vec<f64> = (0..60).map(|k| ((k as f64 * 40.0) / (1000.0 / 60.0)).ceil() * (1000.0 / 60.0)).collect();
        assert_eq!(video_rate(&pal), Some(25.0));
    }

    #[test]
    fn a_fixed_rate_shows_that_many_pictures_per_video_frame() {
        let f = 1000.0 / 24.0;
        // A drawing held for two video frames, at 2x: four pictures, a quarter apart.
        let seen: Vec<f32> = (0..6).map(|k| stepped(k as f64 * f / 2.0 + 1.0, 2.0 * f, f, 2)).collect();
        assert_eq!(seen, [0.0, 0.25, 0.5, 0.75, 1.0, 1.0]);
        // Arriving a refresh early (67 ms instead of 83) still counts as two frames.
        assert_eq!(stepped(f / 2.0 + 1.0, 67.0, f, 2), 0.25);
        // 0 follows the clock smoothly.
        assert_eq!(stepped(20.0, 40.0, f, 0), 0.5);
    }

    #[test]
    fn big_frames_are_searched_at_720p_size() {
        assert_eq!(super::work_size(1280, 720), (1280, 720));
        assert_eq!(super::work_size(854, 480), (854, 480));
        assert_eq!(super::work_size(1920, 1080), (1280, 720));
        let (w, h) = super::work_size(1080, 1920);
        assert_eq!((w, h), (720, 1280));
    }

    use super::*;

    const F: f64 = 1000.0 / 24.0;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 0.02
    }

    #[test]
    fn still_tiles_are_a_repeat() {
        assert_eq!(classify(&[0.3, 1.0, 0.0, 1.2]), FrameKind::Repeat);
    }

    #[test]
    fn one_changed_tile_is_a_new_drawing() {
        let mut t = vec![0.2; 40];
        t[17] = 9.0;
        assert_eq!(classify(&t), FrameKind::New);
    }

    #[test]
    fn a_whole_new_picture_is_a_cut() {
        assert_eq!(classify(&[70.0, 90.0, 40.0, 60.0]), FrameKind::Cut);
    }

    #[test]
    fn every_frame_new_moves_over_one_frame() {
        let mut p = Pacer::new();
        for i in 0..5 {
            p.on_frame(i as f64 * F, FrameKind::New);
        }
        let t0 = 4.0 * F;
        assert!(close(p.phase(t0), 0.0));
        assert!(close(p.phase(t0 + F / 2.0), 0.5));
        assert!(close(p.phase(t0 + F), 1.0));
        assert!(!p.moving(t0 + F));
    }

    #[test]
    fn drawings_on_twos_move_over_two_frames() {
        let mut p = Pacer::new();
        let kinds = [FrameKind::New, FrameKind::Repeat, FrameKind::New, FrameKind::Repeat, FrameKind::New];
        for (i, k) in kinds.iter().enumerate() {
            p.on_frame(i as f64 * F, *k);
        }
        let t0 = 4.0 * F;
        assert!(close(p.phase(t0 + F), 0.5), "{}", p.phase(t0 + F));
        // The repeat that follows does not restart the move.
        p.on_frame(t0 + F, FrameKind::Repeat);
        assert!(close(p.phase(t0 + 1.5 * F), 0.75));
    }

    #[test]
    fn motion_after_a_long_hold_takes_one_frame() {
        let mut p = Pacer::new();
        p.on_frame(0.0, FrameKind::New);
        for i in 1..24 {
            p.on_frame(i as f64 * F, FrameKind::Repeat);
        }
        p.on_frame(24.0 * F, FrameKind::New);
        assert!(close(p.phase(24.0 * F + F / 2.0), 0.5));
    }

    #[test]
    fn a_cut_and_the_first_frame_are_shown_at_once() {
        let mut p = Pacer::new();
        p.on_frame(0.0, FrameKind::New);
        assert_eq!(p.phase(0.0), 1.0);
        p.on_frame(F, FrameKind::New);
        assert!(p.moving(F));
        p.on_frame(2.0 * F, FrameKind::Cut);
        assert_eq!(p.phase(2.0 * F), 1.0);
        assert!(!p.moving(2.0 * F));
    }
}
