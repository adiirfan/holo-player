//! Runs every upscaler on still pictures, off screen, and saves what each would show.
//!
//!     quality <in-dir> <out-dir> <width> <height>
//!
//! Every `<name>.png` in `<in-dir>` is enlarged to `<width>` x `<height>` by plain
//! bilinear stretching, Anime4K, Snapdragon GSR, AMD FSR and NVIDIA NIS, the same
//! way the player draws it, and saved as `<out-dir>/<name>_<method>.png`. Each
//! method's time per picture is printed too. Works with the phone's own OpenGL ES
//! driver (run it from `adb shell`) or Mesa on Linux (`EGL_PLATFORM=surfaceless`).

use glow::HasContext;
use holo_video_gl::anime4k::{Anime4k, Source};
use holo_video_gl::spatial::{Spatial, SpatialKind};
use khronos_egl as egl;
use std::path::PathBuf;
use std::time::Instant;

const RUNS: u32 = 10;

struct Gl {
    _lib: libloading::Library,
    gl: glow::Context,
}

fn open_gl() -> Result<Gl, String> {
    let (egl_name, gles_name) = if cfg!(target_os = "android") { ("libEGL.so", "libGLESv3.so") } else { ("libEGL.so.1", "libGLESv2.so.2") };
    let e = unsafe { egl::DynamicInstance::<egl::EGL1_4>::load_required_from_filename(egl_name) }.map_err(|e| format!("{egl_name}: {e}"))?;
    let display = unsafe { e.get_display(egl::DEFAULT_DISPLAY) }.ok_or("no EGL display")?;
    e.initialize(display).map_err(|e| e.to_string())?;
    e.bind_api(egl::OPENGL_ES_API).map_err(|e| e.to_string())?;
    let attrs = [egl::RENDERABLE_TYPE, 0x40 /* OPENGL_ES3_BIT */, egl::SURFACE_TYPE, egl::PBUFFER_BIT, egl::RED_SIZE, 8, egl::GREEN_SIZE, 8, egl::BLUE_SIZE, 8, egl::NONE];
    let config = e.choose_first_config(display, &attrs).map_err(|e| e.to_string())?.ok_or("no ES 3 config")?;
    let ctx = e
        .create_context(display, config, None, &[egl::CONTEXT_MAJOR_VERSION, 3, egl::CONTEXT_MINOR_VERSION, 1, egl::NONE])
        .map_err(|e| format!("context: {e}"))?;
    let surface = e.create_pbuffer_surface(display, config, &[egl::WIDTH, 16, egl::HEIGHT, 16, egl::NONE]).map_err(|e| e.to_string())?;
    e.make_current(display, Some(surface), Some(surface), Some(ctx)).map_err(|e| e.to_string())?;
    let lib = unsafe { libloading::Library::new(gles_name) }.map_err(|e| format!("{gles_name}: {e}"))?;
    let gl = unsafe {
        glow::Context::from_loader_function(|name| {
            let c = std::ffi::CString::new(name).unwrap();
            match lib.get::<*const std::ffi::c_void>(c.as_bytes_with_nul()) {
                Ok(f) if !(*f).is_null() => *f,
                _ => e.get_proc_address(name).map_or(std::ptr::null(), |f| f as *const _),
            }
        })
    };
    // The context must outlive this function; leak the EGL handle with it.
    std::mem::forget(e);
    Ok(Gl { _lib: lib, gl })
}

const BLIT_VS: &str = r#"#version 300 es
out vec2 v_uv;
void main() {
    vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    v_uv = vec2(c.x, 1.0 - c.y);
    gl_Position = vec4(c * 2.0 - 1.0, 0.0, 1.0);
}"#;
const BLIT_FS: &str = r#"#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 o;
void main() { o = vec4(texture(u_tex, v_uv).rgb, 1.0); }"#;

unsafe fn program(gl: &glow::Context, vs: &str, fs: &str) -> glow::Program {
    unsafe {
        let p = gl.create_program().unwrap();
        for (k, src) in [(glow::VERTEX_SHADER, vs), (glow::FRAGMENT_SHADER, fs)] {
            let s = gl.create_shader(k).unwrap();
            gl.shader_source(s, src);
            gl.compile_shader(s);
            assert!(gl.get_shader_compile_status(s), "{}", gl.get_shader_info_log(s));
            gl.attach_shader(p, s);
        }
        gl.link_program(p);
        assert!(gl.get_program_link_status(p), "{}", gl.get_program_info_log(p));
        p
    }
}

unsafe fn texture(gl: &glow::Context, w: u32, h: u32, rgba: Option<&[u8]>) -> glow::Texture {
    unsafe {
        let t = gl.create_texture().unwrap();
        gl.bind_texture(glow::TEXTURE_2D, Some(t));
        gl.tex_storage_2d(glow::TEXTURE_2D, 1, glow::RGBA8, w as i32, h as i32);
        if let Some(px) = rgba {
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            gl.tex_sub_image_2d(glow::TEXTURE_2D, 0, 0, 0, w as i32, h as i32, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelUnpackData::Slice(Some(px)));
        }
        for (k, v) in [
            (glow::TEXTURE_MIN_FILTER, glow::LINEAR),
            (glow::TEXTURE_MAG_FILTER, glow::LINEAR),
            (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
            (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
        ] {
            gl.tex_parameter_i32(glow::TEXTURE_2D, k, v as i32);
        }
        gl.bind_texture(glow::TEXTURE_2D, None);
        t
    }
}

/// Reads the bound framebuffer, top row first.
unsafe fn read(gl: &glow::Context, w: u32, h: u32) -> image::RgbaImage {
    let mut px = vec![0u8; (w * h * 4) as usize];
    unsafe {
        gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
        gl.read_pixels(0, 0, w as i32, h as i32, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelPackData::Slice(Some(&mut px)));
    }
    let img = image::RgbaImage::from_raw(w, h, px).unwrap();
    image::imageops::flip_vertical(&img)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 5 {
        return Err("usage: quality <in-dir> <out-dir> <width> <height>".into());
    }
    let (in_dir, out_dir) = (PathBuf::from(&args[1]), PathBuf::from(&args[2]));
    let (sw, sh): (u32, u32) = (args[3].parse().map_err(|_| "width")?, args[4].parse().map_err(|_| "height")?);
    std::fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let g = open_gl()?;
    let gl = &g.gl;
    eprintln!("GL: {} / {}", unsafe { gl.get_parameter_string(glow::RENDERER) }, unsafe { gl.get_parameter_string(glow::VERSION) });

    let mut a4k = Anime4k::new(gl)?;
    let mut spatial: Vec<Spatial> = Vec::new();
    for k in [SpatialKind::Gsr, SpatialKind::Fsr, SpatialKind::Nis] {
        spatial.push(Spatial::new(gl, k).map_err(|e| format!("{}: {e}", k.name()))?);
    }
    let (blit, screen_tex, fbo, vao) = unsafe { (program(gl, BLIT_VS, BLIT_FS), texture(gl, sw, sh, None), gl.create_framebuffer().unwrap(), gl.create_vertex_array().unwrap()) };
    let rect = (0.0, 0.0, sw as f32, sh as f32);
    let bind_screen = || unsafe {
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(screen_tex), 0);
        gl.viewport(0, 0, sw as i32, sh as i32);
    };

    let mut files: Vec<PathBuf> = std::fs::read_dir(&in_dir).map_err(|e| e.to_string())?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "png")).collect();
    files.sort();
    let mut totals: std::collections::BTreeMap<&str, (f64, u32)> = Default::default();
    for f in &files {
        let img = image::open(f).map_err(|e| format!("{}: {e}", f.display()))?.to_rgba8();
        let (w, h) = img.dimensions();
        let src = unsafe { texture(gl, w, h, Some(img.as_raw())) };
        let stem = f.file_stem().unwrap().to_string_lossy().to_string();
        let save = |name: &str, out: image::RgbaImage| out.save(out_dir.join(format!("{stem}_{name}.png"))).map_err(|e| e.to_string());

        // Plain bilinear stretch: what the player shows with the upscaler off.
        bind_screen();
        unsafe {
            gl.use_program(Some(blit));
            gl.bind_vertex_array(Some(vao));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(src));
            gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
        }
        save("bilinear", unsafe { read(gl, sw, sh) })?;

        let mut time = |name: &'static str, run: &mut dyn FnMut()| {
            run();
            unsafe { gl.finish() };
            let t = Instant::now();
            for _ in 0..RUNS {
                run();
            }
            unsafe { gl.finish() };
            let ms = t.elapsed().as_secs_f64() * 1000.0 / RUNS as f64;
            let e = totals.entry(name).or_default();
            e.0 += ms;
            e.1 += 1;
        };
        time("anime4k", &mut || a4k.process(gl, Source::Texture(src), w, h).unwrap());
        bind_screen();
        a4k.draw(gl, rect, (sw, sh));
        save("anime4k", unsafe { read(gl, sw, sh) })?;
        for s in spatial.iter_mut() {
            let name = match s.kind() {
                SpatialKind::Gsr => "gsr",
                SpatialKind::Fsr => "fsr",
                SpatialKind::Nis => "nis",
            };
            time(name, &mut || s.process(gl, Source::Texture(src), w, h, rect).unwrap());
            bind_screen();
            s.draw(gl, rect, (sw, sh));
            save(name, unsafe { read(gl, sw, sh) })?;
        }
        unsafe { gl.delete_texture(src) };
        eprintln!("{} ({w}x{h}) done", f.display());
    }
    for (name, (ms, n)) in totals {
        println!("{name}: {:.2} ms per picture", ms / n as f64);
    }
    Ok(())
}
