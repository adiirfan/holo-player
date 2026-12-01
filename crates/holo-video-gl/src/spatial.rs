//! Single-frame upscalers for video: Snapdragon GSR 1, AMD FSR 1 and NVIDIA NIS.
//!
//! Each one enlarges the picture straight to the size it is shown at, using only the
//! current frame (no motion data), which is why they suit video. All three need
//! OpenGL ES 3.1.

/// Which upscaler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpatialKind {
    Gsr,
    Fsr,
    Nis,
}


use crate::anime4k::{compile, COPY_FS, COPY_VS, GL_TEXTURE_EXTERNAL_OES, SHOW_FS, SHOW_VS};
use glow::HasContext;

const GSR_FS_ORIGINAL: &str = include_str!("../shaders/sgsr/sgsr1_shader_mobile_edge_direction.frag");
const EASU_FS: &str = include_str!("../shaders/fsr/fsr1_easu.frag");
const RCAS_FS: &str = include_str!("../shaders/fsr/fsr1_rcas.frag");
const NIS_SCALER_H: &str = include_str!("../shaders/nis/NIS_Scaler_es.h");
const NIS_CONFIG_H: &str = include_str!("../shaders/nis/NIS_Config.h");

/// FSR's sharpening, in stops below the strongest (0 = strongest).
const FSR_SHARPNESS_STOPS: f32 = 0.2;
/// NIS's sharpness slider, 0 to 1.
const NIS_SHARPNESS: f32 = 0.25;
const NIS_BLOCK: (u32, u32) = (32, 24);
const NIS_THREADS: u32 = 128;

/// The vertex shader GSR expects: the output position, 0..1, in `in_TEXCOORD0`.
const GSR_VS: &str = r#"#version 310 es
layout(location=0) out highp vec4 in_TEXCOORD0;
void main() {
    vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    in_TEXCOORD0 = vec4(c, 0.0, 0.0);
    gl_Position = vec4(c * 2.0 - 1.0, 0.0, 1.0);
}"#;

/// A full-target quad for the FSR passes, which work from gl_FragCoord.
const QUAD31_VS: &str = r#"#version 310 es
void main() {
    vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    gl_Position = vec4(c * 2.0 - 1.0, 0.0, 1.0);
}"#;

impl SpatialKind {
    pub fn name(self) -> &'static str {
        match self {
            SpatialKind::Gsr => "Snapdragon GSR",
            SpatialKind::Fsr => "AMD FSR",
            SpatialKind::Nis => "NVIDIA NIS",
        }
    }
}

/// Qualcomm's shader as published, raised to ES 3.1 (it calls textureGather, which
/// ES 3.0 does not have) and with its edge-direction option switched on. It also
/// writes `highp vec2(..)`, a precision on a constructor that only Qualcomm's own
/// compiler accepts; the word is dropped, which changes nothing.
fn gsr_fragment() -> String {
    let body = GSR_FS_ORIGINAL.trim_start().strip_prefix("#version 300 es").unwrap_or(GSR_FS_ORIGINAL);
    let body = body.trim_start_matches(['\r', '\n']).replace("highp vec2(", "vec2(");
    format!("#version 310 es\n#define UseEdgeDirection\n{body}")
}

/// `FsrEasuCon` for a whole `input` picture enlarged to `output`.
fn easu_constants(input: (u32, u32), output: (u32, u32)) -> [[f32; 4]; 4] {
    let (iw, ih) = (input.0 as f32, input.1 as f32);
    let (ow, oh) = (output.0 as f32, output.1 as f32);
    [
        [iw / ow, ih / oh, 0.5 * iw / ow - 0.5, 0.5 * ih / oh - 0.5],
        [1.0 / iw, 1.0 / ih, 1.0 / iw, -1.0 / ih],
        [-1.0 / iw, 2.0 / ih, 1.0 / iw, 2.0 / ih],
        [0.0, 4.0 / ih, 0.0, 0.0],
    ]
}

/// Pixels needed to fill `rect` (x, y, w, h) one to one.
fn output_size(rect: (f32, f32, f32, f32)) -> (u32, u32) {
    ((rect.2.round() as u32).max(1), (rect.3.round() as u32).max(1))
}

/// NIS's two filter tables (64 rows of 8), read from NVIDIA's NIS_Config.h.
fn nis_coefficients() -> (Vec<f32>, Vec<f32>) {
    let table = |name: &str| -> Vec<f32> {
        let start = NIS_CONFIG_H.find(&format!("float {name}[kPhaseCount][kFilterSize] = {{")).expect("table in NIS_Config.h");
        let body = &NIS_CONFIG_H[start..];
        let body = &body[body.find('{').unwrap() + 1..body.find("};").unwrap()];
        body.split(|c: char| c == ',' || c == '{' || c == '}' || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .map(|t| t.trim_end_matches('f').parse::<f32>().expect("number in NIS table"))
            .collect()
    };
    (table("coef_scale"), table("coef_usm"))
}

/// NVScalerUpdateConfig from NIS_Config.h, for SDR video and whole pictures.
#[derive(Clone, Debug, PartialEq)]
struct NisConfig {
    detect_ratio: f32,
    detect_thres: f32,
    min_contrast_ratio: f32,
    ratio_norm: f32,
    contrast_boost: f32,
    eps: f32,
    sharp_start_y: f32,
    sharp_scale_y: f32,
    sharp_strength_min: f32,
    sharp_strength_scale: f32,
    sharp_limit_min: f32,
    sharp_limit_scale: f32,
    scale_x: f32,
    scale_y: f32,
    dst_norm_x: f32,
    dst_norm_y: f32,
    src_norm_x: f32,
    src_norm_y: f32,
    in_size: (u32, u32),
    out_size: (u32, u32),
}

fn nis_config(sharpness: f32, input: (u32, u32), output: (u32, u32)) -> NisConfig {
    let slider = sharpness.clamp(0.0, 1.0) - 0.5;
    let up = slider >= 0.0;
    let max_scale = if up { 1.25 } else { 1.75 };
    let min_scale = if up { 1.25 } else { 1.0 };
    let limit_scale = if up { 1.25 } else { 1.0 };
    let (min_contrast, max_contrast) = (2.0f32, 10.0f32);
    let (start_y, end_y) = (0.45f32, 0.9f32);
    let strength_min = (0.4 + slider * min_scale * 1.2f32).max(0.0);
    let strength_max = 1.6 + slider * max_scale * 1.8f32;
    let limit_min = (0.14 + slider * limit_scale * 0.32f32).max(0.1);
    let limit_max = 0.5 + slider * limit_scale * 0.6f32;
    NisConfig {
        detect_ratio: 2.0 * 1127.0 / 1024.0,
        detect_thres: 64.0 / 1024.0,
        min_contrast_ratio: min_contrast,
        ratio_norm: 1.0 / (max_contrast - min_contrast),
        contrast_boost: 1.0,
        eps: 1.0 / 255.0,
        sharp_start_y: start_y,
        sharp_scale_y: 1.0 / (end_y - start_y),
        sharp_strength_min: strength_min,
        sharp_strength_scale: strength_max - strength_min,
        sharp_limit_min: limit_min,
        sharp_limit_scale: limit_max - limit_min,
        scale_x: input.0 as f32 / output.0 as f32,
        scale_y: input.1 as f32 / output.1 as f32,
        dst_norm_x: 1.0 / output.0 as f32,
        dst_norm_y: 1.0 / output.1 as f32,
        src_norm_x: 1.0 / input.0 as f32,
        src_norm_y: 1.0 / input.1 as f32,
        in_size: input,
        out_size: output,
    }
}

/// NIS's largest enlargement is 2x; past that the last step is a plain stretch.
fn nis_output(input: (u32, u32), shown: (u32, u32)) -> (u32, u32) {
    let k = (shown.0 as f32 / input.0 as f32).min(shown.1 as f32 / input.1 as f32).clamp(1.0, 2.0);
    ((input.0 as f32 * k).round() as u32, (input.1 as f32 * k).round() as u32)
}

/// NVIDIA's scaler as an OpenGL ES 3.1 compute shader. The header is NIS_Scaler.h
/// adapted for ES (the note at its top lists the changes); the algorithm is untouched.
fn nis_compute() -> String {
    let body = NIS_SCALER_H;
    format!(
        "#version 310 es
precision highp float;
precision highp int;
#define NIS_GLSL 1
#define NIS_HLSL 0
#define NIS_HLSL_6_2 0
#define NIS_SCALER 1
#define NIS_NV12_SUPPORT 0
#define NIS_CLAMP_OUTPUT 1
#define NIS_TEXTURE_GATHER 0
#define NIS_USE_HALF_PRECISION 0
#define NIS_BLOCK_WIDTH {bw}
#define NIS_BLOCK_HEIGHT {bh}
#define NIS_THREAD_GROUP_SIZE {threads}
uniform highp float kDetectRatio;
uniform highp float kDetectThres;
uniform highp float kMinContrastRatio;
uniform highp float kRatioNorm;
uniform highp float kContrastBoost;
uniform highp float kEps;
uniform highp float kSharpStartY;
uniform highp float kSharpScaleY;
uniform highp float kSharpStrengthMin;
uniform highp float kSharpStrengthScale;
uniform highp float kSharpLimitMin;
uniform highp float kSharpLimitScale;
uniform highp float kScaleX;
uniform highp float kScaleY;
uniform highp float kDstNormX;
uniform highp float kDstNormY;
uniform highp float kSrcNormX;
uniform highp float kSrcNormY;
uniform highp sampler2D in_texture;
uniform highp sampler2D coef_scaler;
uniform highp sampler2D coef_usm;
layout(rgba8, binding = 0) writeonly uniform highp image2D out_texture;
{body}
layout(local_size_x = NIS_THREAD_GROUP_SIZE) in;
void main() {{
    NVScaler(gl_WorkGroupID.xy, gl_LocalInvocationID.x);
}}
",
        bw = NIS_BLOCK.0,
        bh = NIS_BLOCK.1,
        threads = NIS_THREADS,
    )
}

unsafe fn compile_compute(gl: &glow::Context, src: &str) -> Result<glow::Program, String> {
    unsafe {
        let prog = gl.create_program()?;
        let sh = gl.create_shader(glow::COMPUTE_SHADER)?;
        gl.shader_source(sh, src);
        gl.compile_shader(sh);
        if !gl.get_shader_compile_status(sh) {
            let log = gl.get_shader_info_log(sh);
            gl.delete_shader(sh);
            gl.delete_program(prog);
            return Err(log);
        }
        gl.attach_shader(prog, sh);
        gl.link_program(prog);
        gl.detach_shader(prog, sh);
        gl.delete_shader(sh);
        if !gl.get_program_link_status(prog) {
            let log = gl.get_program_info_log(prog);
            gl.delete_program(prog);
            return Err(log);
        }
        Ok(prog)
    }
}

/// A plain 8-bit texture with smooth sampling and clamped edges.
unsafe fn new_target(gl: &glow::Context, w: u32, h: u32) -> Result<glow::Texture, String> {
    unsafe {
        let t = gl.create_texture()?;
        gl.bind_texture(glow::TEXTURE_2D, Some(t));
        gl.tex_storage_2d(glow::TEXTURE_2D, 1, glow::RGBA8, w as i32, h as i32);
        for (k, v) in [
            (glow::TEXTURE_MIN_FILTER, glow::LINEAR),
            (glow::TEXTURE_MAG_FILTER, glow::LINEAR),
            (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
            (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
        ] {
            gl.tex_parameter_i32(glow::TEXTURE_2D, k, v as i32);
        }
        gl.bind_texture(glow::TEXTURE_2D, None);
        Ok(t)
    }
}

enum Passes {
    Gsr { prog: glow::Program, u_info: Option<glow::UniformLocation> },
    Fsr { easu: glow::Program, u_con: [Option<glow::UniformLocation>; 4], rcas: glow::Program },
    Nis { prog: glow::Program, coef: [glow::Texture; 2] },
}

/// One of the single-frame upscalers, ready to run on video frames.
pub struct Spatial {
    kind: SpatialKind,
    passes: Passes,
    copy_prog: glow::Program,
    copy_u_st: Option<glow::UniformLocation>,
    show_prog: glow::Program,
    show_u_rect: Option<glow::UniformLocation>,
    show_u_screen: Option<glow::UniformLocation>,
    vao: glow::VertexArray,
    fbo: glow::Framebuffer,
    /// The copied frame, the FSR middle step (FSR only) and the result.
    src: Option<(glow::Texture, u32, u32)>,
    mid: Option<glow::Texture>,
    out: Option<(glow::Texture, u32, u32)>,
    ready: bool,
}

impl Spatial {
    /// Compiles `kind`. Fails on devices without OpenGL ES 3.1 or when a shader does
    /// not compile there.
    pub fn new(gl: &glow::Context, kind: SpatialKind) -> Result<Spatial, String> {
        let v = gl.version();
        if v.major < 3 || (v.major == 3 && v.minor < 1) {
            return Err(format!("needs OpenGL ES 3.1, this phone has {}.{}", v.major, v.minor));
        }
        unsafe {
            let passes = match kind {
                SpatialKind::Gsr => {
                    let prog = compile(gl, GSR_VS, &gsr_fragment()).map_err(|e| format!("GSR: {e}"))?;
                    gl.use_program(Some(prog));
                    gl.uniform_1_i32(gl.get_uniform_location(prog, "ps0").as_ref(), 0);
                    Passes::Gsr { u_info: gl.get_uniform_location(prog, "ViewportInfo[0]"), prog }
                }
                SpatialKind::Fsr => {
                    let easu = compile(gl, QUAD31_VS, EASU_FS).map_err(|e| format!("FSR EASU: {e}"))?;
                    let rcas = compile(gl, QUAD31_VS, RCAS_FS).map_err(|e| format!("FSR RCAS: {e}"))?;
                    gl.use_program(Some(easu));
                    gl.uniform_1_i32(gl.get_uniform_location(easu, "u_src").as_ref(), 0);
                    let u_con = [0, 1, 2, 3].map(|i| gl.get_uniform_location(easu, &format!("u_con{i}")));
                    gl.use_program(Some(rcas));
                    gl.uniform_1_i32(gl.get_uniform_location(rcas, "u_src").as_ref(), 0);
                    gl.uniform_1_f32(gl.get_uniform_location(rcas, "u_sharp").as_ref(), (-FSR_SHARPNESS_STOPS).exp2());
                    Passes::Fsr { easu, u_con, rcas }
                }
                SpatialKind::Nis => {
                    let prog = compile_compute(gl, &nis_compute()).map_err(|e| format!("NIS: {e}"))?;
                    gl.use_program(Some(prog));
                    for (i, n) in ["in_texture", "coef_scaler", "coef_usm"].iter().enumerate() {
                        gl.uniform_1_i32(gl.get_uniform_location(prog, n).as_ref(), i as i32);
                    }
                    let (scale, usm) = nis_coefficients();
                    let mut coef = Vec::new();
                    for table in [scale, usm] {
                        let t = gl.create_texture()?;
                        gl.bind_texture(glow::TEXTURE_2D, Some(t));
                        gl.tex_storage_2d(glow::TEXTURE_2D, 1, glow::RGBA32F, 2, 64);
                        let bytes: Vec<u8> = table.iter().flat_map(|f| f.to_ne_bytes()).collect();
                        gl.tex_sub_image_2d(glow::TEXTURE_2D, 0, 0, 0, 2, 64, glow::RGBA, glow::FLOAT, glow::PixelUnpackData::Slice(Some(&bytes)));
                        for k in [glow::TEXTURE_MIN_FILTER, glow::TEXTURE_MAG_FILTER] {
                            gl.tex_parameter_i32(glow::TEXTURE_2D, k, glow::NEAREST as i32);
                        }
                        coef.push(t);
                    }
                    gl.bind_texture(glow::TEXTURE_2D, None);
                    Passes::Nis { prog, coef: [coef[0], coef[1]] }
                }
            };
            gl.use_program(None);
            let copy_prog = compile(gl, COPY_VS, COPY_FS)?;
            let show_prog = compile(gl, SHOW_VS, SHOW_FS)?;
            Ok(Spatial {
                kind,
                passes,
                copy_u_st: gl.get_uniform_location(copy_prog, "u_st"),
                copy_prog,
                show_u_rect: gl.get_uniform_location(show_prog, "u_rect"),
                show_u_screen: gl.get_uniform_location(show_prog, "u_screen"),
                show_prog,
                vao: gl.create_vertex_array()?,
                fbo: gl.create_framebuffer()?,
                src: None,
                mid: None,
                out: None,
                ready: false,
            })
        }
    }

    pub fn kind(&self) -> SpatialKind {
        self.kind
    }

    unsafe fn ensure_targets(&mut self, gl: &glow::Context, input: (u32, u32), output: (u32, u32)) -> Result<(), String> {
        unsafe {
            if self.src.map(|(_, w, h)| (w, h)) != Some(input) {
                if let Some((t, _, _)) = self.src.take() {
                    gl.delete_texture(t);
                }
                self.src = Some((new_target(gl, input.0, input.1)?, input.0, input.1));
            }
            if self.out.map(|(_, w, h)| (w, h)) != Some(output) {
                if let Some((t, _, _)) = self.out.take() {
                    gl.delete_texture(t);
                }
                if let Some(t) = self.mid.take() {
                    gl.delete_texture(t);
                }
                self.out = Some((new_target(gl, output.0, output.1)?, output.0, output.1));
                if matches!(self.passes, Passes::Fsr { .. }) {
                    self.mid = Some(new_target(gl, output.0, output.1)?);
                }
                self.ready = false;
            }
        }
        Ok(())
    }

    unsafe fn draw_into(&self, gl: &glow::Context, t: glow::Texture, w: u32, h: u32) {
        unsafe {
            gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(t), 0);
            gl.viewport(0, 0, w as i32, h as i32);
            gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
        }
    }

    /// Enlarges the SurfaceTexture's current frame (`w` x `h` pixels) for showing in
    /// `rect`. Call it once per new frame, or when `rect` changes size; [`draw`](Self::draw)
    /// shows the result as often as needed.
    pub fn process_oes(&mut self, gl: &glow::Context, oes: glow::Texture, st: &[f32; 16], w: u32, h: u32, rect: (f32, f32, f32, f32)) -> Result<(), String> {
        if w == 0 || h == 0 {
            return Err("no picture yet".into());
        }
        let shown = output_size(rect);
        let output = match self.kind {
            SpatialKind::Nis => nis_output((w, h), shown),
            _ => shown,
        };
        unsafe {
            self.ensure_targets(gl, (w, h), output)?;
            let (src, _, _) = self.src.unwrap();
            let (out, ow, oh) = self.out.unwrap();
            gl.disable(glow::BLEND);
            gl.disable(glow::SCISSOR_TEST);
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.fbo));
            gl.bind_vertex_array(Some(self.vao));

            gl.use_program(Some(self.copy_prog));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(GL_TEXTURE_EXTERNAL_OES, Some(oes));
            gl.uniform_matrix_4_f32_slice(self.copy_u_st.as_ref(), false, st);
            self.draw_into(gl, src, w, h);
            gl.bind_texture(GL_TEXTURE_EXTERNAL_OES, None);

            gl.bind_texture(glow::TEXTURE_2D, Some(src));
            match &self.passes {
                Passes::Gsr { prog, u_info } => {
                    gl.use_program(Some(*prog));
                    gl.uniform_4_f32(u_info.as_ref(), 1.0 / w as f32, 1.0 / h as f32, w as f32, h as f32);
                    self.draw_into(gl, out, ow, oh);
                }
                Passes::Fsr { easu, u_con, rcas } => {
                    let mid = self.mid.ok_or("no middle texture")?;
                    gl.use_program(Some(*easu));
                    for (u, c) in u_con.iter().zip(easu_constants((w, h), (ow, oh))) {
                        gl.uniform_4_f32(u.as_ref(), c[0], c[1], c[2], c[3]);
                    }
                    self.draw_into(gl, mid, ow, oh);
                    gl.use_program(Some(*rcas));
                    gl.bind_texture(glow::TEXTURE_2D, Some(mid));
                    self.draw_into(gl, out, ow, oh);
                }
                Passes::Nis { prog, coef } => {
                    gl.bind_framebuffer(glow::FRAMEBUFFER, None);
                    gl.use_program(Some(*prog));
                    let c = nis_config(NIS_SHARPNESS, (w, h), (ow, oh));
                    for (n, v) in [
                        ("kDetectRatio", c.detect_ratio),
                        ("kDetectThres", c.detect_thres),
                        ("kMinContrastRatio", c.min_contrast_ratio),
                        ("kRatioNorm", c.ratio_norm),
                        ("kContrastBoost", c.contrast_boost),
                        ("kEps", c.eps),
                        ("kSharpStartY", c.sharp_start_y),
                        ("kSharpScaleY", c.sharp_scale_y),
                        ("kSharpStrengthMin", c.sharp_strength_min),
                        ("kSharpStrengthScale", c.sharp_strength_scale),
                        ("kSharpLimitMin", c.sharp_limit_min),
                        ("kSharpLimitScale", c.sharp_limit_scale),
                        ("kScaleX", c.scale_x),
                        ("kScaleY", c.scale_y),
                        ("kDstNormX", c.dst_norm_x),
                        ("kDstNormY", c.dst_norm_y),
                        ("kSrcNormX", c.src_norm_x),
                        ("kSrcNormY", c.src_norm_y),
                    ] {
                        gl.uniform_1_f32(gl.get_uniform_location(*prog, n).as_ref(), v);
                    }
                    for (i, t) in coef.iter().enumerate() {
                        gl.active_texture(glow::TEXTURE1 + i as u32);
                        gl.bind_texture(glow::TEXTURE_2D, Some(*t));
                    }
                    gl.bind_image_texture(0, Some(out), 0, false, 0, glow::WRITE_ONLY, glow::RGBA8);
                    gl.dispatch_compute(ow.div_ceil(NIS_BLOCK.0), oh.div_ceil(NIS_BLOCK.1), 1);
                    gl.memory_barrier(glow::TEXTURE_FETCH_BARRIER_BIT | glow::SHADER_IMAGE_ACCESS_BARRIER_BIT);
                    gl.bind_image_texture(0, None, 0, false, 0, glow::WRITE_ONLY, glow::RGBA8);
                    for i in 1..3 {
                        gl.active_texture(glow::TEXTURE0 + i);
                        gl.bind_texture(glow::TEXTURE_2D, None);
                    }
                    gl.active_texture(glow::TEXTURE0);
                }
            }
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }
        self.ready = true;
        Ok(())
    }

    pub fn has_output(&self) -> bool {
        self.ready
    }

    /// The size the result was made for, to tell when the shown size has changed.
    pub fn made_for(&self, rect: (f32, f32, f32, f32)) -> bool {
        let shown = output_size(rect);
        match (self.out, self.src) {
            (Some((_, ow, oh)), Some((_, w, h))) => match self.kind {
                SpatialKind::Nis => nis_output((w, h), shown) == (ow, oh),
                _ => shown == (ow, oh),
            },
            _ => false,
        }
    }

    /// Draws the result into `rect` (x, y, w, h in screen pixels, top-left origin).
    pub fn draw(&self, gl: &glow::Context, rect: (f32, f32, f32, f32), screen: (u32, u32)) {
        let (true, Some((t, _, _))) = (self.ready, self.out) else { return };
        unsafe {
            gl.viewport(0, 0, screen.0 as i32, screen.1 as i32);
            gl.disable(glow::BLEND);
            gl.use_program(Some(self.show_prog));
            gl.bind_vertex_array(Some(self.vao));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(t));
            gl.uniform_4_f32(self.show_u_rect.as_ref(), rect.0, rect.1, rect.2, rect.3);
            gl.uniform_2_f32(self.show_u_screen.as_ref(), screen.0 as f32, screen.1 as f32);
            gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
            gl.bind_texture(glow::TEXTURE_2D, None);
        }
    }

    /// Frees everything it holds on the graphics chip.
    pub fn delete(mut self, gl: &glow::Context) {
        self.clear(gl);
        unsafe {
            match self.passes {
                Passes::Gsr { prog, .. } => gl.delete_program(prog),
                Passes::Fsr { easu, rcas, .. } => {
                    gl.delete_program(easu);
                    gl.delete_program(rcas);
                }
                Passes::Nis { prog, coef } => {
                    gl.delete_program(prog);
                    for t in coef {
                        gl.delete_texture(t);
                    }
                }
            }
            gl.delete_program(self.copy_prog);
            gl.delete_program(self.show_prog);
            gl.delete_vertex_array(self.vao);
            gl.delete_framebuffer(self.fbo);
        }
    }

    /// Frees the frame textures (the shaders stay compiled).
    pub fn clear(&mut self, gl: &glow::Context) {
        unsafe {
            for t in [self.src.take().map(|s| s.0), self.mid.take(), self.out.take().map(|s| s.0)].into_iter().flatten() {
                gl.delete_texture(t);
            }
        }
        self.ready = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gsr_is_raised_to_es_310_with_edge_direction_on() {
        let src = gsr_fragment();
        assert!(src.starts_with("#version 310 es\n#define UseEdgeDirection\n"), "{}", &src[..60]);
        assert_eq!(src.matches("#version").count(), 1);
        assert!(src.contains("Qualcomm Innovation Center"), "the original licence header stays");
        assert!(!src.contains("highp vec2("));
    }

    #[test]
    fn easu_constants_match_amds_setup() {
        let c = easu_constants((1280, 720), (2560, 1440));
        assert_eq!(c[0], [0.5, 0.5, -0.25, -0.25]);
        assert_eq!(c[1], [1.0 / 1280.0, 1.0 / 720.0, 1.0 / 1280.0, -1.0 / 720.0]);
        assert_eq!(c[2], [-1.0 / 1280.0, 2.0 / 720.0, 1.0 / 1280.0, 2.0 / 720.0]);
        assert_eq!(c[3], [0.0, 4.0 / 720.0, 0.0, 0.0]);
    }

    #[test]
    fn the_result_is_made_at_the_size_it_is_shown() {
        assert_eq!(output_size((0.0, 0.0, 1919.6, 1080.2)), (1920, 1080));
        assert_eq!(output_size((10.0, 0.0, 0.2, 0.0)), (1, 1));
    }

    #[test]
    fn nis_coefficients_are_read_from_nvidias_table() {
        let (scale, usm) = nis_coefficients();
        assert_eq!((scale.len(), usm.len()), (64 * 8, 64 * 8));
        assert_eq!(&scale[8..13], &[0.0029, -0.0127, 1.0, 0.0132, -0.0034]);
        assert_eq!(scale[32 * 8 + 2], 0.6113);
    }

    #[test]
    fn nis_config_for_half_sharpness_matches_nvidia() {
        let c = nis_config(0.5, (1280, 720), (2560, 1440));
        assert!((c.detect_ratio - 2.0 * 1127.0 / 1024.0).abs() < 1e-6);
        assert!((c.sharp_strength_min - 0.4).abs() < 1e-6);
        assert!((c.sharp_strength_scale - 1.2).abs() < 1e-6);
        assert!((c.sharp_limit_min - 0.14).abs() < 1e-6);
        assert!((c.sharp_limit_scale - 0.36).abs() < 1e-6);
        assert_eq!((c.scale_x, c.scale_y), (0.5, 0.5));
        assert_eq!((c.dst_norm_x, c.src_norm_x), (1.0 / 2560.0, 1.0 / 1280.0));
        assert_eq!(c.out_size, (2560, 1440));
    }

    /// Every shader goes through the reference GLSL compiler for OpenGL ES, when it is installed.
    #[test]
    fn shaders_compile_for_es_310() {
        let Ok(out) = std::process::Command::new("glslangValidator").arg("--version").output() else { return };
        assert!(out.status.success());
        let dir = std::env::temp_dir().join(format!("holo-spatial-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut all = vec![("gsr.vert", GSR_VS.to_string()), ("gsr.frag", gsr_fragment()), ("quad.vert", QUAD31_VS.to_string())];
        all.push(("easu.frag", EASU_FS.to_string()));
        all.push(("rcas.frag", RCAS_FS.to_string()));
        all.push(("nis.comp", nis_compute()));
        for (name, src) in all {
            let p = dir.join(name);
            std::fs::write(&p, src).unwrap();
            let r = std::process::Command::new("glslangValidator").arg(&p).output().unwrap();
            assert!(r.status.success(), "{name}: {}", String::from_utf8_lossy(&r.stdout));
        }
    }
}
