#![deny(unsafe_code)]

//! Hybrid CPU+GPU AV1 CDEF metadata handoff for non-reference frames (`refresh_frame_flags == 0`).
//!
//! Reference frames (`refresh_frame_flags != 0`) always execute full ARM64 NEON CDEF + Loop
//! Restoration on CPU so the AV1 reference frame buffer remains 100% bit-exact (zero drift).
//! Non-reference frames skip heavy CPU `cdef.fb` pixel filtering & LR, run only fast NEON
//! `cdef.dir` + `adjust_strength`, and export compact `RGBA8UI` `(dir, pri, sec, damping)` maps
//! for both Luma (Y) and Chroma (U/V) to the OpenGL ES 3.0 display fragment shader.

use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};
use std::sync::OnceLock;

/// 0 = Stock CPU (all filters on all frames)
/// 1 = Hybrid Non-Ref GPU Fused CDEF (ref frames 100% CPU, non-ref frames export Y+UV CDEF maps)
pub static HYBRID_MODE: AtomicU8 = AtomicU8::new(0);

/// Max 8x8 blocks for 4K UHD (`3840/8 = 480`, `2160/8 = 270`).
pub const MAX_BW8: usize = 480;
pub const MAX_BH8: usize = 270;
pub const NUM_SLOTS: usize = 16;

struct HybridSlots {
    slots_y: Vec<Vec<AtomicU32>>,
    slots_uv: Vec<Vec<AtomicU32>>,
}

static SLOTS: OnceLock<HybridSlots> = OnceLock::new();

fn slots() -> &'static HybridSlots {
    SLOTS.get_or_init(|| {
        let mut slots_y = Vec::with_capacity(NUM_SLOTS);
        let mut slots_uv = Vec::with_capacity(NUM_SLOTS);
        for _ in 0..NUM_SLOTS {
            let mut vy = Vec::with_capacity(MAX_BW8 * MAX_BH8);
            let mut vuv = Vec::with_capacity(MAX_BW8 * MAX_BH8);
            for _ in 0..(MAX_BW8 * MAX_BH8) {
                vy.push(AtomicU32::new(0));
                vuv.push(AtomicU32::new(0));
            }
            slots_y.push(vy);
            slots_uv.push(vuv);
        }
        HybridSlots { slots_y, slots_uv }
    })
}

pub fn set_hybrid_mode(mode: u8) {
    HYBRID_MODE.store(mode, Ordering::Relaxed);
}

#[inline(always)]
pub fn hybrid_mode() -> u8 {
    HYBRID_MODE.load(Ordering::Relaxed)
}

#[inline(always)]
pub fn write_block_meta_yuv(
    order_hint: u32,
    bx8: usize,
    by8: usize,
    y_packed: u32,
    uv_packed: u32,
) {
    if bx8 < MAX_BW8 && by8 < MAX_BH8 {
        let s = (order_hint as usize) & (NUM_SLOTS - 1);
        let idx = by8 * MAX_BW8 + bx8;
        let st = slots();
        st.slots_y[s][idx].store(y_packed, Ordering::Relaxed);
        st.slots_uv[s][idx].store(uv_packed, Ordering::Relaxed);
    }
}

/// Copies the per-8x8-block `RGBA8UI` CDEF maps `(dir, pri, sec, damping)` for Y and UV
/// into tightly packed byte buffers (`bw8 * bh8 * 4` bytes each) for `glTexSubImage2D`.
pub fn copy_frame_meta_yuv(order_hint: u32, bw8: usize, bh8: usize) -> (Vec<u8>, Vec<u8>) {
    let s = (order_hint as usize) & (NUM_SLOTS - 1);
    let st = slots();
    let sy = &st.slots_y[s];
    let suv = &st.slots_uv[s];
    let w = bw8.min(MAX_BW8);
    let h = bh8.min(MAX_BH8);
    let mut out_y = vec![0u8; bw8 * bh8 * 4];
    let mut out_uv = vec![0u8; bw8 * bh8 * 4];
    for y in 0..h {
        let row_src = y * MAX_BW8;
        let row_dst = y * bw8 * 4;
        for x in 0..w {
            let off = row_dst + x * 4;
            out_y[off..off + 4].copy_from_slice(&sy[row_src + x].load(Ordering::Relaxed).to_le_bytes());
            out_uv[off..off + 4].copy_from_slice(&suv[row_src + x].load(Ordering::Relaxed).to_le_bytes());
        }
    }
    (out_y, out_uv)
}
