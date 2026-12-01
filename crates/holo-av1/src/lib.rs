//! Pure-Rust `rav1d` (ARM64 NEON assembly) AV1 decoder with Hybrid CPU+GPU CDEF offload
//! and zero-copy GPU plane handoff.
//!
//! Used automatically when Android's hardware/system `MediaPlayer` cannot decode an AV1 stream
//! (such as 4K 10-bit AV1 on Snapdragon 845 where Android's `media.swcodec` caps at 2048px).
//!
//! Hybrid M1 architecture (zero reference-frame drift):
//! - Reference frames (`refresh_frame_flags != 0`): 100% ARM64 NEON CDEF + LR on CPU (bit-exact).
//! - Non-reference frames (`refresh_frame_flags == 0`): CPU skips `cdef.fb` + `LR`, runs only fast
//!   NEON `cdef.dir` + `adjust_strength`, and exports compact `RGBA8UI` Y & UV CDEF maps to the
//!   OpenGL ES 3.0 `YUV8`/`YUV10` display fragment shader (runs in parallel on GPU with 0 readback).
//! - Film grain (`100%` of frames): skipped on CPU (`apply_grain = 0`) and synthesized on GPU.

use std::mem::MaybeUninit;
use std::ptr::NonNull;

use rav1d::hybrid_gpu;
use rav1d::include::dav1d::data::Dav1dData;
use rav1d::include::dav1d::dav1d::{Dav1dContext, Dav1dSettings};
use rav1d::include::dav1d::headers::{
    DAV1D_COLOR_PRI_BT2020, DAV1D_PIXEL_LAYOUT_I420, DAV1D_PIXEL_LAYOUT_I422,
    DAV1D_PIXEL_LAYOUT_I444,
};
use rav1d::include::dav1d::picture::Dav1dPicture;
use rav1d::src::lib::{
    dav1d_close, dav1d_data_create, dav1d_data_unref, dav1d_default_settings, dav1d_flush,
    dav1d_get_picture, dav1d_open, dav1d_picture_unref, dav1d_send_data,
};

const EAGAIN_CODE: i32 = -(libc::EAGAIN as i32);

/// Per-frame compact `RGBA8UI` CDEF maps `(dir, pri, sec, damping)` for non-reference frames.
pub struct CdefMeta {
    pub size: (u32, u32), // (bw8, bh8)
    pub y: Vec<u8>,
    pub uv: Vec<u8>,
}

/// Zero-copy handle to a decoded `rav1d` planar YUV frame (`8`-bit or `10`/`12`-bit).
/// Dropping this struct returns the buffer straight to `rav1d`'s internal picture pool.
pub struct Av1Frame {
    pic: Dav1dPicture,
    cdef_meta: Option<CdefMeta>,
    grain_seed: u32,
    grain_amp: f32,
}

// SAFETY: `Dav1dPicture` owns thread-safe refcounted plane memory (`RawArc<Rav1dPictureData>`)
// that is immutable once emitted by `dav1d_get_picture` and freed safely via `dav1d_picture_unref`.
unsafe impl Send for Av1Frame {}

impl Av1Frame {
    fn from_pic(pic: Dav1dPicture, hybrid_enabled: bool) -> Self {
        let mut cdef_meta = None;
        let mut grain_seed = 0u32;
        let mut grain_amp = 0.0f32;

        if let Some(fh_ptr) = pic.frame_hdr {
            // SAFETY: `frame_hdr` and `seq_hdr` are valid for the lifetime of `Dav1dPicture`.
            let fh = unsafe { fh_ptr.as_ref() };
            let has_cdef = pic.seq_hdr.is_some_and(|sh| unsafe { sh.as_ref().cdef != 0 });
            if hybrid_enabled && has_cdef && fh.refresh_frame_flags == 0 {
                let bw8 = (pic.p.w.max(0) as usize).div_ceil(8);
                let bh8 = (pic.p.h.max(0) as usize).div_ceil(8);
                if bw8 > 0 && bh8 > 0 {
                    let (y, uv) = hybrid_gpu::copy_frame_meta_yuv(fh.frame_offset as u32, bw8, bh8);
                    cdef_meta = Some(CdefMeta { size: (bw8 as u32, bh8 as u32), y, uv });
                }
            }
            if fh.film_grain.present != 0 && fh.film_grain.data.num_y_points > 0 {
                let n = (fh.film_grain.data.num_y_points as usize).min(14);
                let sum: u32 = fh.film_grain.data.y_points[..n].iter().map(|p| p[1] as u32).sum();
                let avg = (sum as f32) / (n as f32 * 255.0);
                grain_seed = fh.film_grain.data.seed;
                grain_amp = (avg * 0.065).clamp(0.0, 0.06);
            }
        }
        Self { pic, cdef_meta, grain_seed, grain_amp }
    }

    pub fn width(&self) -> u32 {
        self.pic.p.w.max(0) as u32
    }

    pub fn height(&self) -> u32 {
        self.pic.p.h.max(0) as u32
    }

    pub fn bpc(&self) -> u8 {
        self.pic.p.bpc.clamp(8, 12) as u8
    }

    pub fn pts_us(&self) -> i64 {
        self.pic.m.timestamp
    }

    pub fn cdef_meta(&self) -> Option<(&[u8], &[u8], (u32, u32))> {
        self.cdef_meta.as_ref().map(|m| (m.y.as_slice(), m.uv.as_slice(), m.size))
    }

    pub fn grain(&self) -> (u32, f32) {
        (self.grain_seed, self.grain_amp)
    }

    pub fn uv_size(&self) -> (u32, u32) {
        let w = self.width();
        let h = self.height();
        match self.pic.p.layout {
            DAV1D_PIXEL_LAYOUT_I420 => (w.div_ceil(2), h.div_ceil(2)),
            DAV1D_PIXEL_LAYOUT_I422 => (w.div_ceil(2), h),
            DAV1D_PIXEL_LAYOUT_I444 => (w, h),
            _ => (w.div_ceil(2), h.div_ceil(2)),
        }
    }

    pub fn is_bt2020(&self) -> bool {
        if let Some(sh) = self.pic.seq_hdr {
            // SAFETY: `seq_hdr` is valid for the lifetime of `Dav1dPicture`.
            let hdr = unsafe { sh.as_ref() };
            hdr.pri == DAV1D_COLOR_PRI_BT2020
        } else {
            false
        }
    }

    pub fn is_full_range(&self) -> bool {
        if let Some(sh) = self.pic.seq_hdr {
            // SAFETY: `seq_hdr` is valid for the lifetime of `Dav1dPicture`.
            let hdr = unsafe { sh.as_ref() };
            hdr.color_range != 0
        } else {
            false
        }
    }

    /// Borrow raw aligned Y, U, V plane slices plus row stride in pixels for direct GL upload.
    pub fn planes(&self) -> Option<(&[u8], &[u8], &[u8], i32, i32)> {
        let bpp = if self.bpc() > 8 { 2usize } else { 1usize };
        let h = self.height() as usize;
        let (_, uvh) = self.uv_size();
        let uvh = uvh as usize;
        let y_stride_b = self.pic.stride[0];
        let uv_stride_b = self.pic.stride[1];
        if y_stride_b <= 0 || uv_stride_b <= 0 || h == 0 || uvh == 0 {
            return None;
        }
        let y_ptr = self.pic.data[0]?.as_ptr() as *const u8;
        let u_ptr = self.pic.data[1]?.as_ptr() as *const u8;
        let v_ptr = self.pic.data[2]?.as_ptr() as *const u8;
        let y_len = (y_stride_b as usize) * h;
        let uv_len = (uv_stride_b as usize) * uvh;
        // SAFETY: `rav1d` guarantees `stride * height` bytes are readable for each plane.
        unsafe {
            Some((
                std::slice::from_raw_parts(y_ptr, y_len),
                std::slice::from_raw_parts(u_ptr, uv_len),
                std::slice::from_raw_parts(v_ptr, uv_len),
                (y_stride_b as usize / bpp) as i32,
                (uv_stride_b as usize / bpp) as i32,
            ))
        }
    }
}

impl Drop for Av1Frame {
    fn drop(&mut self) {
        unsafe {
            dav1d_picture_unref(NonNull::new(&mut self.pic));
        }
    }
}

pub struct Av1Decoder {
    ctx: Option<Dav1dContext>,
    hybrid_enabled: bool,
}

// SAFETY: `Av1Decoder` is accessed exclusively from one owner (protected by a `Mutex` or owned by
// the AV1 decode thread).
unsafe impl Send for Av1Decoder {}

impl Av1Decoder {
    /// Open a `rav1d` decoder tuned for smooth zero-drop FPS and Hybrid Non-Ref GPU CDEF offload:
    /// - 4K (`>= 2560px` wide or `>= 1440px` tall): `n_threads = 7`, `max_frame_delay = 4`.
    /// - `<= 1080p`: `n_threads = 4`, `max_frame_delay = 2`.
    /// - `hybrid_mode = 1` for `>= 1080p`: offloads non-ref CDEF + LR to GLES 3.0 Fused Shader.
    /// - `apply_grain = 0`: skips CPU film grain (synthesized in GLES fragment shader instead).
    pub fn open(
        width: u32,
        height: u32,
        allow_hybrid_gpu: bool,
        uhd_threads: i32,
        uhd_delay: i32,
    ) -> Result<Self, String> {
        let is_uhd = width >= 2560 || height >= 1440;
        let hybrid_enabled = allow_hybrid_gpu && (width >= 1920 || height >= 1080);
        let n_threads = if is_uhd { uhd_threads.clamp(2, 8) } else { uhd_threads.min(4).max(2) };
        let max_frame_delay = if is_uhd { uhd_delay.clamp(1, 6) } else { uhd_delay.min(2).max(1) };

        hybrid_gpu::set_hybrid_mode(u8::from(hybrid_enabled));

        let mut settings = MaybeUninit::<Dav1dSettings>::uninit();
        let mut ctx: Option<Dav1dContext> = None;
        unsafe {
            dav1d_default_settings(NonNull::new_unchecked(settings.as_mut_ptr()));
            let mut s = settings.assume_init();
            s.n_threads = n_threads;
            s.max_frame_delay = max_frame_delay;
            s.apply_grain = 0;
            let rc = dav1d_open(NonNull::new(&mut ctx), NonNull::new(&mut s));
            if rc.0 < 0 || ctx.is_none() {
                hybrid_gpu::set_hybrid_mode(0);
                return Err(format!("rav1d_open failed ({})", rc.0));
            }
        }
        log::info!(
            "rav1d opened for {width}x{height} (n_threads={n_threads}, max_frame_delay={max_frame_delay}, hybrid_gpu_cdef={hybrid_enabled})"
        );
        Ok(Self { ctx, hybrid_enabled })
    }

    /// Feed one compressed AV1 OBU packet (from `MediaExtractor`) and collect ready frames
    /// WITHOUT triggering synchronous drain mode (which would stall frame parallelism).
    pub fn decode_packet(&mut self, bytes: &[u8], pts_us: i64, out: &mut Vec<Av1Frame>) {
        let Some(ctx) = self.ctx else { return };
        if bytes.is_empty() {
            return;
        }
        let mut data = Dav1dData::default();
        unsafe {
            let dst = dav1d_data_create(NonNull::new(&mut data), bytes.len());
            if dst.is_null() {
                return;
            }
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            data.m.timestamp = pts_us;

            loop {
                let rc = dav1d_send_data(Some(ctx), NonNull::new(&mut data));
                if rc.0 == 0 {
                    // IMPORTANT: Call `dav1d_get_picture` AT MOST ONCE after `send_data`.
                    // A second consecutive call would flip `rav1d` into drain mode and serialize threads!
                    let mut pic = Dav1dPicture::default();
                    if dav1d_get_picture(Some(ctx), NonNull::new(&mut pic)).0 == 0 {
                        out.push(Av1Frame::from_pic(pic, self.hybrid_enabled));
                    }
                    break;
                } else if rc.0 == EAGAIN_CODE {
                    // Internal frame queue full: pull ONE decoded picture to make room, then retry send_data.
                    let mut pic = Dav1dPicture::default();
                    let grc = dav1d_get_picture(Some(ctx), NonNull::new(&mut pic));
                    if grc.0 == 0 {
                        out.push(Av1Frame::from_pic(pic, self.hybrid_enabled));
                    } else {
                        dav1d_data_unref(NonNull::new(&mut data));
                        break;
                    }
                } else {
                    dav1d_data_unref(NonNull::new(&mut data));
                    break;
                }
            }
        }
    }

    /// Drain remaining delayed frames at EOF (loops until EAGAIN).
    pub fn drain_eof(&mut self, out: &mut Vec<Av1Frame>) {
        let Some(ctx) = self.ctx else { return };
        loop {
            let mut pic = Dav1dPicture::default();
            let rc = unsafe { dav1d_get_picture(Some(ctx), NonNull::new(&mut pic)) };
            if rc.0 == 0 {
                out.push(Av1Frame::from_pic(pic, self.hybrid_enabled));
            } else {
                break;
            }
        }
    }

    pub fn flush(&mut self) {
        if let Some(ctx) = self.ctx {
            unsafe {
                dav1d_flush(ctx);
            }
        }
    }
}

impl Drop for Av1Decoder {
    fn drop(&mut self) {
        if self.ctx.is_some() {
            unsafe {
                dav1d_close(NonNull::new(&mut self.ctx));
            }
        }
        hybrid_gpu::set_hybrid_mode(0);
    }
}
