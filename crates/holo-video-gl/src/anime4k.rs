//! Anime4K (bloc97/Anime4K, MIT) on OpenGL ES 3.0.
//!
//! Anime4K ships as mpv "user shaders": text files of passes, each with `//!` lines
//! saying which textures it reads (`BIND`), the name its output gets (`SAVE`) and its
//! size (`WIDTH`/`HEIGHT`). This module reads the part of that format the Anime4K
//! files use, turns each pass into a fragment shader, and runs the chain on a video
//! frame: the frame is copied out of the SurfaceTexture, every pass draws into its own
//! half-float texture, and the last `MAIN` is the result.
//!
//! Texture rows run top to bottom everywhere (row 0 is the top of the picture), the
//! same as mpv's hook coordinates the networks were trained with.

use glow::HasContext;

/// Restores lines and removes blur at the source size.
pub const RESTORE_CNN_S: &str = include_str!("../shaders/anime4k/Anime4K_Restore_CNN_S.glsl");
/// Doubles the width and height.
pub const UPSCALE_CNN_X2_S: &str = include_str!("../shaders/anime4k/Anime4K_Upscale_CNN_x2_S.glsl");

pub(crate) const GL_TEXTURE_EXTERNAL_OES: u32 = 0x8D65;

/// One pass of an mpv hook file.
#[derive(Clone, Debug, PartialEq)]
pub struct HookPass {
    pub desc: String,
    /// Textures the pass reads, in order.
    pub binds: Vec<String>,
    /// The name its output is known by afterwards (`MAIN` replaces the picture).
    pub save: String,
    /// The output is this texture's size times `scale`.
    pub size_from: String,
    pub scale: u32,
    /// GLSL: `#define`s and `vec4 hook()`.
    pub body: String,
}

/// `X.w` -> (X, 1); `X.w N *` -> (X, N). Anything else is not supported.
fn size_rule(expr: &str, axis: char) -> Result<(String, u32), String> {
    let t: Vec<&str> = expr.split_whitespace().collect();
    let name = |s: &str| s.strip_suffix(&format!(".{axis}")).map(str::to_string);
    match t.as_slice() {
        [a] => name(a).map(|n| (n, 1)).ok_or_else(|| format!("size \"{expr}\"")),
        [a, k, "*"] => match (name(a), k.parse::<u32>()) {
            (Some(n), Ok(k)) if k >= 1 => Ok((n, k)),
            _ => Err(format!("size \"{expr}\"")),
        },
        _ => Err(format!("size \"{expr}\"")),
    }
}

/// Splits an mpv hook file into its passes.
pub fn parse_hooks(src: &str) -> Result<Vec<HookPass>, String> {
    struct Draft {
        desc: String,
        hook: String,
        binds: Vec<String>,
        save: String,
        width: Option<String>,
        height: Option<String>,
        body: String,
        has_code: bool,
    }
    let new = || Draft { desc: String::new(), hook: String::new(), binds: Vec::new(), save: String::new(), width: None, height: None, body: String::new(), has_code: false };
    let mut drafts: Vec<Draft> = Vec::new();
    let mut cur: Option<Draft> = None;
    for line in src.lines() {
        if let Some(d) = line.strip_prefix("//!") {
            let (key, val) = d.split_once(' ').unwrap_or((d, ""));
            let val = val.trim().to_string();
            // A directive after a pass's code starts the next pass.
            if cur.as_ref().is_none_or(|c| c.has_code) {
                drafts.extend(cur.take());
                cur = Some(new());
            }
            let c = cur.as_mut().unwrap();
            match key {
                "DESC" => c.desc = val,
                "HOOK" => c.hook = val,
                "BIND" => c.binds.push(val),
                "SAVE" => c.save = val,
                "WIDTH" => c.width = Some(val),
                "HEIGHT" => c.height = Some(val),
                "COMPONENTS" | "WHEN" => {}
                other => return Err(format!("unsupported directive //!{other}")),
            }
        } else if let Some(c) = cur.as_mut() {
            if !line.trim().is_empty() && !line.trim_start().starts_with("//") {
                c.has_code = true;
            }
            c.body.push_str(line);
            c.body.push('\n');
        }
    }
    drafts.extend(cur);
    drafts
        .into_iter()
        .map(|d| {
            if d.hook != "MAIN" {
                return Err(format!("unsupported hook \"{}\"", d.hook));
            }
            if d.binds.iter().any(|b| b == "HOOKED" || b.contains(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))) {
                return Err(format!("unsupported texture name in {:?}", d.binds));
            }
            let first = d.binds.first().cloned().unwrap_or_else(|| "MAIN".into());
            let (wn, ws) = size_rule(d.width.as_deref().unwrap_or(&format!("{first}.w")), 'w')?;
            let (hn, hs) = size_rule(d.height.as_deref().unwrap_or(&format!("{first}.h")), 'h')?;
            if wn != hn || ws != hs {
                return Err("width and height must scale the same texture the same way".into());
            }
            Ok(HookPass {
                desc: d.desc,
                binds: d.binds,
                save: if d.save.is_empty() { "MAIN".into() } else { d.save },
                size_from: wn,
                scale: ws,
                body: d.body,
            })
        })
        .collect()
}

/// The fragment shader for one pass: every bound texture gets mpv's helper names.
pub fn fragment_source(p: &HookPass) -> String {
    let mut s = String::from("#version 300 es\nprecision highp float;\nin vec2 v_uv;\nout vec4 o;\n");
    for b in &p.binds {
        s.push_str(&format!(
            "uniform sampler2D {b}_raw;\nuniform vec2 {b}_size;\n\
             #define {b}_pos v_uv\n\
             #define {b}_pt (vec2(1.0) / {b}_size)\n\
             #define {b}_mul 1.0\n\
             #define {b}_tex(p) texture({b}_raw, (p))\n\
             #define {b}_texOff(off) texture({b}_raw, v_uv + {b}_pt * (off))\n"
        ));
    }
    s.push_str(&p.body);
    s.push_str("\nvoid main() {\n    o = hook();\n}\n");
    s
}

/// Each pass's output size for a picture of `main` pixels.
pub fn output_sizes(passes: &[HookPass], main: (u32, u32)) -> Result<Vec<(u32, u32)>, String> {
    let mut known: std::collections::HashMap<&str, (u32, u32)> = std::collections::HashMap::new();
    known.insert("MAIN", main);
    let mut out = Vec::with_capacity(passes.len());
    for p in passes {
        for b in &p.binds {
            if !known.contains_key(b.as_str()) {
                return Err(format!("{} reads {b} before it exists", p.desc));
            }
        }
        let (w, h) = *known.get(p.size_from.as_str()).ok_or_else(|| format!("unknown size source {}", p.size_from))?;
        let size = (w * p.scale, h * p.scale);
        known.insert(p.save.as_str(), size);
        out.push(size);
    }
    Ok(out)
}

const QUAD_VS: &str = r#"#version 300 es
out vec2 v_uv;
void main() {
    vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    v_uv = c;
    gl_Position = vec4(c * 2.0 - 1.0, 0.0, 1.0);
}"#;

/// Copies the SurfaceTexture frame out, top row first.
pub(crate) const COPY_VS: &str = r#"#version 300 es
uniform mat4 u_st;
out vec2 v_uv;
void main() {
    vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    v_uv = (u_st * vec4(c.x, 1.0 - c.y, 0.0, 1.0)).xy;
    gl_Position = vec4(c * 2.0 - 1.0, 0.0, 1.0);
}"#;

pub(crate) const COPY_FS: &str = r#"#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
in vec2 v_uv;
uniform samplerExternalOES u_tex;
out vec4 o;
void main() {
    o = vec4(texture(u_tex, v_uv).rgb, 1.0);
}"#;

/// Copies a frame out of an ordinary texture whose first row is the top of the picture.
pub(crate) const COPY2D_VS: &str = r#"#version 300 es
out vec2 v_uv;
void main() {
    vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    v_uv = c;
    gl_Position = vec4(c * 2.0 - 1.0, 0.0, 1.0);
}"#;

pub(crate) const COPY2D_FS: &str = r#"#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 o;
void main() {
    o = vec4(texture(u_tex, v_uv).rgb, 1.0);
}"#;

/// Where a frame comes from.
#[derive(Clone, Copy)]
pub enum Source<'a> {
    /// A SurfaceTexture's texture and its transform matrix.
    Oes(glow::Texture, &'a [f32; 16]),
    /// An ordinary 2D texture, first row at the top of the picture.
    Texture(glow::Texture),
}

/// The two copy programs, one per kind of source.
pub(crate) struct Copier {
    oes: glow::Program,
    oes_u_st: Option<glow::UniformLocation>,
    tex: glow::Program,
}

impl Copier {
    pub(crate) unsafe fn new(gl: &glow::Context) -> Result<Copier, String> {
        unsafe {
            let oes = compile(gl, COPY_VS, COPY_FS)?;
            let tex = compile(gl, COPY2D_VS, COPY2D_FS)?;
            Ok(Copier { oes_u_st: gl.get_uniform_location(oes, "u_st"), oes, tex })
        }
    }

    /// Draws `src` into whatever is bound, filling the viewport.
    pub(crate) unsafe fn copy(&self, gl: &glow::Context, src: Source) {
        unsafe {
            gl.active_texture(glow::TEXTURE0);
            match src {
                Source::Oes(t, st) => {
                    gl.use_program(Some(self.oes));
                    gl.bind_texture(GL_TEXTURE_EXTERNAL_OES, Some(t));
                    gl.uniform_matrix_4_f32_slice(self.oes_u_st.as_ref(), false, st);
                    gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
                    gl.bind_texture(GL_TEXTURE_EXTERNAL_OES, None);
                }
                Source::Texture(t) => {
                    gl.use_program(Some(self.tex));
                    gl.bind_texture(glow::TEXTURE_2D, Some(t));
                    gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
                    gl.bind_texture(glow::TEXTURE_2D, None);
                }
            }
        }
    }

    pub(crate) unsafe fn delete(&self, gl: &glow::Context) {
        unsafe {
            gl.delete_program(self.oes);
            gl.delete_program(self.tex);
        }
    }
}

pub(crate) const SHOW_VS: &str = r#"#version 300 es
uniform vec4 u_rect;
uniform vec2 u_screen;
out vec2 v_uv;
void main() {
    vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    vec2 p = u_rect.xy + c * u_rect.zw;
    v_uv = c;
    gl_Position = vec4(p.x / u_screen.x * 2.0 - 1.0, 1.0 - p.y / u_screen.y * 2.0, 0.0, 1.0);
}"#;

pub(crate) const SHOW_FS: &str = r#"#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 o;
void main() {
    o = vec4(clamp(texture(u_tex, v_uv).rgb, 0.0, 1.0), 1.0);
}"#;

struct GpuPass {
    prog: glow::Program,
    /// (sampler, size) uniforms, one per bound texture.
    binds: Vec<(Option<glow::UniformLocation>, Option<glow::UniformLocation>)>,
}

/// The Anime4K chain, ready to run on video frames.
pub struct Anime4k {
    passes: Vec<HookPass>,
    gpu: Vec<GpuPass>,
    copier: Copier,
    show_prog: glow::Program,
    show_u_rect: Option<glow::UniformLocation>,
    show_u_screen: Option<glow::UniformLocation>,
    vao: glow::VertexArray,
    fbo: glow::Framebuffer,
    /// Index 0 holds the copied frame; index i+1 is pass i's output.
    targets: Vec<(glow::Texture, u32, u32)>,
    main_size: (u32, u32),
    /// Which target holds the finished picture.
    result: Option<usize>,
}

pub(crate) unsafe fn compile(gl: &glow::Context, vs: &str, fs: &str) -> Result<glow::Program, String> {
    unsafe {
        let prog = gl.create_program()?;
        let mut shaders = Vec::new();
        for (kind, src) in [(glow::VERTEX_SHADER, vs), (glow::FRAGMENT_SHADER, fs)] {
            let sh = gl.create_shader(kind)?;
            gl.shader_source(sh, src);
            gl.compile_shader(sh);
            if !gl.get_shader_compile_status(sh) {
                let log = gl.get_shader_info_log(sh);
                gl.delete_shader(sh);
                gl.delete_program(prog);
                return Err(log);
            }
            gl.attach_shader(prog, sh);
            shaders.push(sh);
        }
        gl.link_program(prog);
        for sh in shaders {
            gl.detach_shader(prog, sh);
            gl.delete_shader(sh);
        }
        if !gl.get_program_link_status(prog) {
            let log = gl.get_program_info_log(prog);
            gl.delete_program(prog);
            return Err(log);
        }
        Ok(prog)
    }
}

impl Anime4k {
    /// The fast chain for phones: Restore (S) then Upscale x2 (S). Fails when the
    /// device cannot draw into half-float textures or a shader does not compile.
    pub fn new(gl: &glow::Context) -> Result<Anime4k, String> {
        let exts = gl.supported_extensions();
        if !exts.contains("GL_EXT_color_buffer_half_float") && !exts.contains("GL_EXT_color_buffer_float") {
            return Err("this GPU cannot draw into half-float textures".into());
        }
        let mut passes = parse_hooks(RESTORE_CNN_S)?;
        passes.extend(parse_hooks(UPSCALE_CNN_X2_S)?);
        unsafe {
            let mut gpu = Vec::with_capacity(passes.len());
            for p in &passes {
                let prog = compile(gl, QUAD_VS, &fragment_source(p)).map_err(|e| format!("{}: {e}", p.desc))?;
                gl.use_program(Some(prog));
                let mut binds = Vec::new();
                for (i, b) in p.binds.iter().enumerate() {
                    let raw = gl.get_uniform_location(prog, &format!("{b}_raw"));
                    gl.uniform_1_i32(raw.as_ref(), i as i32);
                    binds.push((raw, gl.get_uniform_location(prog, &format!("{b}_size"))));
                }
                gpu.push(GpuPass { prog, binds });
            }
            let copier = Copier::new(gl)?;
            let show_prog = compile(gl, SHOW_VS, SHOW_FS)?;
            Ok(Anime4k {
                copier,
                show_u_rect: gl.get_uniform_location(show_prog, "u_rect"),
                show_u_screen: gl.get_uniform_location(show_prog, "u_screen"),
                show_prog,
                passes,
                gpu,
                vao: gl.create_vertex_array()?,
                fbo: gl.create_framebuffer()?,
                targets: Vec::new(),
                main_size: (0, 0),
                result: None,
            })
        }
    }

    /// The size of the finished picture for a `w` x `h` frame.
    pub fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
        output_sizes(&self.passes, (w, h)).ok().and_then(|s| s.last().copied()).unwrap_or((w, h))
    }

    unsafe fn ensure_targets(&mut self, gl: &glow::Context, w: u32, h: u32) -> Result<(), String> {
        if self.main_size == (w, h) && !self.targets.is_empty() {
            return Ok(());
        }
        unsafe {
            for (t, _, _) in self.targets.drain(..) {
                gl.delete_texture(t);
            }
            let mut sizes = vec![(w, h)];
            sizes.extend(output_sizes(&self.passes, (w, h))?);
            for (tw, th) in sizes {
                let t = gl.create_texture()?;
                gl.bind_texture(glow::TEXTURE_2D, Some(t));
                gl.tex_storage_2d(glow::TEXTURE_2D, 1, glow::RGBA16F, tw as i32, th as i32);
                for (k, v) in [
                    (glow::TEXTURE_MIN_FILTER, glow::LINEAR),
                    (glow::TEXTURE_MAG_FILTER, glow::LINEAR),
                    (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
                    (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
                ] {
                    gl.tex_parameter_i32(glow::TEXTURE_2D, k, v as i32);
                }
                self.targets.push((t, tw, th));
            }
            gl.bind_texture(glow::TEXTURE_2D, None);
        }
        self.main_size = (w, h);
        Ok(())
    }

    unsafe fn target(&self, gl: &glow::Context, i: usize) {
        let (t, w, h) = self.targets[i];
        unsafe {
            gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(t), 0);
            gl.viewport(0, 0, w as i32, h as i32);
        }
    }

    /// Runs the chain on the SurfaceTexture's current frame (`w` x `h` pixels). Call it
    /// once per new frame; [`draw`](Self::draw) shows the result as often as needed.
    pub fn process_oes(&mut self, gl: &glow::Context, oes: glow::Texture, st: &[f32; 16], w: u32, h: u32) -> Result<(), String> {
        self.process(gl, Source::Oes(oes, st), w, h)
    }

    /// Runs the chain on a frame from `src` (`w` x `h` pixels).
    pub fn process(&mut self, gl: &glow::Context, src: Source, w: u32, h: u32) -> Result<(), String> {
        if w == 0 || h == 0 {
            return Err("no picture yet".into());
        }
        unsafe {
            self.ensure_targets(gl, w, h)?;
            gl.disable(glow::BLEND);
            gl.disable(glow::SCISSOR_TEST);
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.fbo));
            gl.bind_vertex_array(Some(self.vao));

            self.target(gl, 0);
            self.copier.copy(gl, src);

            let mut names: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
            names.insert("MAIN", 0);
            for (i, (p, g)) in self.passes.iter().zip(&self.gpu).enumerate() {
                self.target(gl, i + 1);
                gl.use_program(Some(g.prog));
                for (unit, (b, (_, u_size))) in p.binds.iter().zip(&g.binds).enumerate() {
                    let src = *names.get(b.as_str()).ok_or_else(|| format!("{} reads missing {b}", p.desc))?;
                    let (t, tw, th) = self.targets[src];
                    gl.active_texture(glow::TEXTURE0 + unit as u32);
                    gl.bind_texture(glow::TEXTURE_2D, Some(t));
                    gl.uniform_2_f32(u_size.as_ref(), tw as f32, th as f32);
                }
                gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
                names.insert(p.save.as_str(), i + 1);
            }
            for unit in 0..4 {
                gl.active_texture(glow::TEXTURE0 + unit);
                gl.bind_texture(glow::TEXTURE_2D, None);
            }
            gl.active_texture(glow::TEXTURE0);
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            self.result = names.get("MAIN").copied();
        }
        Ok(())
    }

    pub fn has_output(&self) -> bool {
        self.result.is_some()
    }

    /// Draws the finished picture into `rect` (x, y, w, h in screen pixels, top-left origin).
    pub fn draw(&self, gl: &glow::Context, rect: (f32, f32, f32, f32), screen: (u32, u32)) {
        let Some(i) = self.result else { return };
        unsafe {
            gl.viewport(0, 0, screen.0 as i32, screen.1 as i32);
            gl.disable(glow::BLEND);
            gl.use_program(Some(self.show_prog));
            gl.bind_vertex_array(Some(self.vao));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.targets[i].0));
            gl.uniform_4_f32(self.show_u_rect.as_ref(), rect.0, rect.1, rect.2, rect.3);
            gl.uniform_2_f32(self.show_u_screen.as_ref(), screen.0 as f32, screen.1 as f32);
            gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
            gl.bind_texture(glow::TEXTURE_2D, None);
        }
    }

    /// Frees the textures (the chain stays compiled).
    pub fn clear(&mut self, gl: &glow::Context) {
        unsafe {
            for (t, _, _) in self.targets.drain(..) {
                gl.delete_texture(t);
            }
        }
        self.main_size = (0, 0);
        self.result = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restore_s_has_four_passes_ending_in_main() {
        let p = parse_hooks(RESTORE_CNN_S).unwrap();
        assert_eq!(p.len(), 4);
        assert_eq!(p[0].binds, vec!["MAIN"]);
        assert_eq!(p[0].save, "conv2d_tf");
        assert_eq!((p[0].size_from.as_str(), p[0].scale), ("MAIN", 1));
        assert_eq!(p[3].binds, vec!["MAIN", "conv2d_2_tf"]);
        assert_eq!(p[3].save, "MAIN");
        assert!(p[3].body.contains("vec4 hook()"));
        assert!(!p[3].body.contains("//!"), "directives are not shader code");
    }

    #[test]
    fn upscale_s_doubles_in_its_last_pass() {
        let p = parse_hooks(UPSCALE_CNN_X2_S).unwrap();
        assert_eq!(p.len(), 5);
        let last = p.last().unwrap();
        assert_eq!(last.save, "MAIN");
        assert_eq!((last.size_from.as_str(), last.scale), ("conv2d_last_tf", 2));
        assert!(p[..4].iter().all(|x| x.scale == 1));
    }

    #[test]
    fn unsupported_hooks_are_refused() {
        let src = "//!HOOK LUMA\n//!BIND HOOKED\n//!SAVE x\nvec4 hook() { return vec4(0.0); }\n";
        assert!(parse_hooks(src).is_err());
        let odd = "//!HOOK MAIN\n//!BIND MAIN\n//!WIDTH MAIN.w 3 /\n//!HEIGHT MAIN.h 3 /\nvec4 hook() { return vec4(0.0); }\n";
        assert!(parse_hooks(odd).is_err(), "only whole-number enlargements");
    }

    #[test]
    fn generated_shader_defines_every_bound_texture() {
        let p = parse_hooks(UPSCALE_CNN_X2_S).unwrap();
        let src = fragment_source(&p[4]);
        assert!(src.starts_with("#version 300 es"));
        for name in ["MAIN", "conv2d_last_tf"] {
            for part in ["_raw;", "_size;", "_pos ", "_pt ", "_tex(p)", "_texOff(off)"] {
                assert!(src.contains(&format!("{name}{part}")), "{name}{part} missing");
            }
        }
        assert!(src.contains("o = hook();"));
    }

    /// Writes every generated shader to $ANIME4K_DUMP for an offline GLSL check.
    #[test]
    fn dump_for_glslang() {
        let Ok(dir) = std::env::var("ANIME4K_DUMP") else { return };
        for (n, src) in [("restore", RESTORE_CNN_S), ("upscale", UPSCALE_CNN_X2_S)] {
            for (i, p) in parse_hooks(src).unwrap().iter().enumerate() {
                std::fs::write(format!("{dir}/{n}{i}.frag"), fragment_source(p)).unwrap();
            }
        }
    }

    #[test]
    fn chain_sizes_follow_the_passes() {
        let passes: Vec<HookPass> = [RESTORE_CNN_S, UPSCALE_CNN_X2_S].iter().flat_map(|s| parse_hooks(s).unwrap()).collect();
        let sizes = output_sizes(&passes, (1280, 720)).unwrap();
        assert_eq!(sizes.len(), 9);
        assert!(sizes[..8].iter().all(|&s| s == (1280, 720)));
        assert_eq!(sizes[8], (2560, 1440));
    }
}
