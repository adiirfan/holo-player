//! Plays a recorded clip through smooth motion as a screen would, off screen,
//! for side-by-side comparisons.
//!
//!     smooth_play <list.txt> [refreshes per second, default 60] > frames.rgba
//!
//! `list.txt` has one decoded frame per line: `<arrival time in ms> <image path>`.
//! For every screen refresh it writes one raw RGBA picture to stdout, twice as
//! wide as the frames: on the left the newest frame as plain playback shows it,
//! on the right what smooth motion shows. The work per refresh follows the
//! player: leftover work first, then the frame that arrived, then the picture.
//! Works with Mesa on Linux (`EGL_PLATFORM=surfaceless`) or on a phone.

use glow::HasContext;
use holo_video_gl::anime4k::Source;
use holo_video_gl::smooth::Smooth;
use khronos_egl as egl;
use std::io::Write;

fn open_gl() -> Result<glow::Context, String> {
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
    // The context and library must outlive this function.
    std::mem::forget(e);
    std::mem::forget(lib);
    Ok(gl)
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

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let list = args.first().ok_or("usage: smooth_play <list.txt> [refreshes per second] > frames.rgba")?;
    let hz: f64 = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(60.0);
    let frames: Vec<(f64, String)> = std::fs::read_to_string(list)
        .map_err(|e| e.to_string())?
        .lines()
        .filter_map(|l| l.split_once(' ').and_then(|(t, p)| Some((t.parse().ok()?, p.to_string()))))
        .collect();
    let first = image::open(&frames.first().ok_or("empty list")?.1).map_err(|e| e.to_string())?.to_rgba8();
    let (w, h) = first.dimensions();
    let gl = open_gl()?;
    let gl = &gl;
    let mut s = Smooth::new(gl)?;
    s.rate = std::env::var("SMOOTH_RATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let (target, fbo) = unsafe {
        let t = gl.create_texture().unwrap();
        gl.bind_texture(glow::TEXTURE_2D, Some(t));
        gl.tex_storage_2d(glow::TEXTURE_2D, 1, glow::RGBA8, w as i32, h as i32);
        (t, gl.create_framebuffer().unwrap())
    };
    let mut out = std::io::BufWriter::with_capacity(1 << 24, std::io::stdout().lock());
    let mut plain = first.clone();
    let mut px = vec![0u8; (w * h * 4) as usize];
    let mut row = vec![0u8; (w * 2 * 4) as usize];
    let end = frames.last().unwrap().0;
    let (mut next, mut k) = (0usize, 0u64);
    loop {
        let now = k as f64 * 1000.0 / hz;
        if now > end {
            break;
        }
        // As the player: leftover work, then the frame that arrived, then the picture.
        s.advance(gl, now);
        while next < frames.len() && frames[next].0 <= now {
            let img = image::open(&frames[next].1).map_err(|e| e.to_string())?.to_rgba8();
            let t = unsafe { upload(gl, &img) };
            s.push(gl, Source::Texture(t), w, h, now)?;
            unsafe {
                // So the chip has answered by the next refresh, as on a phone.
                gl.finish();
                gl.delete_texture(t);
            }
            plain = img;
            next += 1;
        }
        let smooth = if s.has_output() {
            unsafe {
                gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
                gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(target), 0);
                s.draw(gl, (0.0, 0.0, w as f32, h as f32), (w, h), now);
                gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
                gl.read_pixels(0, 0, w as i32, h as i32, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelPackData::Slice(Some(&mut px)));
                gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            }
            true
        } else {
            false
        };
        for y in 0..h as usize {
            let stride = w as usize * 4;
            row[..stride].copy_from_slice(&plain.as_raw()[y * stride..(y + 1) * stride]);
            if smooth {
                // The read-back picture is bottom row first.
                let src = (h as usize - 1 - y) * stride;
                row[stride..].copy_from_slice(&px[src..src + stride]);
            } else {
                row[stride..].copy_from_slice(&plain.as_raw()[y * stride..(y + 1) * stride]);
            }
            out.write_all(&row).map_err(|e| e.to_string())?;
        }
        k += 1;
        if k % 600 == 0 {
            eprintln!("{:.0} s done", now / 1000.0);
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    eprintln!("new drawings, repeats, cuts: {:?}", s.take_counts());
    s.delete(gl);
    Ok(())
}
