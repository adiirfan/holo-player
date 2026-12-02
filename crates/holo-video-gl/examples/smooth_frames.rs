//! Runs smooth motion on a folder of consecutive frames, off screen, and saves
//! what it would show halfway between each pair of drawings.
//!
//!     smooth_frames <in-dir> <out-dir> [ms per frame, default 41.67]
//!
//! `<in-dir>` holds frames named in playing order (`f000.png`, `f001.png`, ...).
//! For each new drawing, `<out-dir>/mid_NNN.png` shows, left to right: the
//! previous drawing, the halfway picture, the new drawing, and a plain 50/50
//! mix for comparison. The kind of each frame and the time it took are printed.
//! Works on a phone from `adb shell` or with Mesa on Linux (`EGL_PLATFORM=surfaceless`).

use glow::HasContext;
use holo_video_gl::anime4k::Source;
use holo_video_gl::smooth::{FrameKind, Smooth};
use khronos_egl as egl;
use std::path::PathBuf;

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


unsafe fn upload(gl: &glow::Context, img: &image::RgbaImage) -> glow::Texture {
    unsafe {
        let t = gl.create_texture().unwrap();
        gl.bind_texture(glow::TEXTURE_2D, Some(t));
        gl.tex_image_2d(glow::TEXTURE_2D, 0, glow::RGBA8 as i32, img.width() as i32, img.height() as i32, 0, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelUnpackData::Slice(Some(img.as_raw())));
        for (k, v) in [(glow::TEXTURE_MIN_FILTER, glow::LINEAR), (glow::TEXTURE_MAG_FILTER, glow::LINEAR)] {
            gl.tex_parameter_i32(glow::TEXTURE_2D, k, v as i32);
        }
        t
    }
}

/// Draws the smoother's picture for `now` into a `w` x `h` image.
unsafe fn render(gl: &glow::Context, s: &Smooth, now: f64, w: u32, h: u32) -> image::RgbaImage {
    unsafe {
        let t = gl.create_texture().unwrap();
        gl.bind_texture(glow::TEXTURE_2D, Some(t));
        gl.tex_storage_2d(glow::TEXTURE_2D, 1, glow::RGBA8, w as i32, h as i32);
        let fbo = gl.create_framebuffer().unwrap();
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(t), 0);
        gl.finish();
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            s.draw(gl, (0.0, 0.0, w as f32, h as f32), (w, h), now);
        }
        gl.finish();
        println!("    drawing one in-between picture: {:.2} ms", t0.elapsed().as_secs_f32() * 100.0);
        let mut px = vec![0u8; (w * h * 4) as usize];
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        gl.read_pixels(0, 0, w as i32, h as i32, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelPackData::Slice(Some(&mut px)));
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        gl.delete_framebuffer(fbo);
        gl.delete_texture(t);
        // Read back bottom row first.
        let mut img = image::RgbaImage::from_raw(w, h, px).unwrap();
        image::imageops::flip_vertical_in_place(&mut img);
        img
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        return Err("usage: smooth_frames <in-dir> <out-dir> [ms per frame]".into());
    }
    let (inp, out) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]));
    let frame_ms: f64 = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(1000.0 / 24.0);
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let mut files: Vec<PathBuf> = std::fs::read_dir(&inp).map_err(|e| e.to_string())?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "png")).collect();
    files.sort();
    let g = open_gl()?;
    let gl = &g.gl;
    let mut s = Smooth::new(gl)?;
    if let Some(g) = std::env::var("SMOOTH_GATE").ok().and_then(|v| v.parse().ok()) {
        s.gate_max = g;
    }
    if let Ok(t) = std::env::var("SMOOTH_TUNE") {
        for (k, v) in t.split(',').enumerate().take(4) {
            if let Ok(v) = v.parse() {
                s.tune[k] = v;
            }
        }
    }
    s.debug = std::env::var("SMOOTH_DEBUG").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let (mut prev_img, mut last_new): (Option<image::RgbaImage>, Option<f64>) = (None, None);
    for (i, f) in files.iter().enumerate() {
        let img = image::open(f).map_err(|e| e.to_string())?.to_rgba8();
        let (w, h) = img.dimensions();
        let t = unsafe { upload(gl, &img) };
        let now = i as f64 * frame_ms;
        unsafe { gl.finish() };
        let pushed = std::time::Instant::now();
        s.push(gl, Source::Texture(t), w, h, now)?;
        unsafe { gl.finish() };
        s.last_cost_ms = pushed.elapsed().as_secs_f32() * 1000.0;
        let advanced = std::time::Instant::now();
        s.settle(gl, now);
        let kind = s.last_kind;
        unsafe { gl.finish() };
        let advance_ms = advanced.elapsed().as_secs_f32() * 1000.0;
        let started = std::time::Instant::now();
        if kind == FrameKind::New && let (Some(p), Some(ln)) = (&prev_img, last_new) {
            let mid = unsafe { render(gl, &s, now + (now - ln).min(3.5 * frame_ms) / 2.0, w, h) };
            unsafe { gl.finish() };
            let draw_ms = started.elapsed().as_secs_f32() * 1000.0;
            let mut blend = p.clone();
            for (a, b) in blend.pixels_mut().zip(img.pixels()) {
                for c in 0..3 {
                    a[c] = ((a[c] as u16 + b[c] as u16) / 2) as u8;
                }
            }
            let mut sheet = image::RgbaImage::new(w * 4 + 12, h);
            for (k, part) in [p, &mid, &img, &blend].into_iter().enumerate() {
                image::imageops::overlay(&mut sheet, part, (k as u32 * (w + 4)) as i64, 0);
            }
            sheet.save(out.join(format!("mid_{i:03}.png"))).map_err(|e| e.to_string())?;
            println!("{:>3} {:?}: {:.1} ms, then {:.1} ms on the next refresh, halfway picture {:.1} ms, unsure {:?}", i, kind, s.last_cost_ms, advance_ms, draw_ms, s.gate_value(gl));
        } else {
            println!("{:>3} {:?}: {:.1} ms", i, kind, s.last_cost_ms);
        }
        if kind != FrameKind::Repeat {
            prev_img = Some(img);
            last_new = Some(now);
        }
        unsafe { gl.delete_texture(t) };
    }
    s.delete(gl);
    Ok(())
}
