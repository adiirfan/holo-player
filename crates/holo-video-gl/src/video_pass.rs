//! Zero-copy OpenGL ES 3.0 external video (`GL_TEXTURE_EXTERNAL_OES`),
//! GPU-offloaded planar YUV8/YUV10->RGB shader with Spec-Exact 8-Direction AV1 CDEF (Y+U+V)
//! & GPU Film Grain Synthesis (`rav1d` Hybrid M1 fallback), and RGBA subtitle pass.

use glow::HasContext;

const GL_TEXTURE_EXTERNAL_OES: u32 = 0x8D65;

const VIDEO_VS: &str = r#"#version 300 es
uniform vec4 u_rect;
uniform vec2 u_screen;
uniform mat4 u_st;
out vec2 v_uv;
void main() {
    vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    vec2 p = u_rect.xy + c * u_rect.zw;
    // Android SurfaceTexture origin is bottom-left; c.y=0 is top of screen -> flip Y before ST matrix
    vec4 uv4 = u_st * vec4(c.x, 1.0 - c.y, 0.0, 1.0);
    v_uv = uv4.xy;
    gl_Position = vec4(p.x / u_screen.x * 2.0 - 1.0, 1.0 - p.y / u_screen.y * 2.0, 0.0, 1.0);
}"#;

const VIDEO_FS: &str = r#"#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
in vec2 v_uv;
uniform samplerExternalOES u_tex;
out vec4 o;
void main() {
    o = vec4(texture(u_tex, v_uv).rgb, 1.0);
}"#;

const SUB_VS: &str = r#"#version 300 es
uniform vec4 u_rect;
uniform vec2 u_screen;
out vec2 v_uv;
void main() {
    vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    vec2 p = u_rect.xy + c * u_rect.zw;
    v_uv = c;
    gl_Position = vec4(p.x / u_screen.x * 2.0 - 1.0, 1.0 - p.y / u_screen.y * 2.0, 0.0, 1.0);
}"#;

const SUB_FS: &str = r#"#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
out vec4 o;
void main() {
    o = texture(u_tex, v_uv);
}"#;

const YUV8_FS: &str = r#"#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
in vec2 v_uv;
uniform sampler2D u_y;
uniform sampler2D u_u;
uniform sampler2D u_v;
uniform usampler2D u_cdef_y;
uniform usampler2D u_cdef_uv;
uniform ivec2 u_y_size;
uniform ivec2 u_uv_size;
uniform int u_apply_cdef;
uniform uint u_grain_seed;
uniform float u_grain_amp;
uniform int u_bt2020;
uniform int u_full_range;
out vec4 o;

const ivec2 OFF_K0[8] = ivec2[8](
    ivec2( 1, -1), ivec2( 1,  0), ivec2( 1,  0), ivec2( 1,  0),
    ivec2( 1,  1), ivec2( 0,  1), ivec2( 0,  1), ivec2( 0,  1)
);
const ivec2 OFF_K1[8] = ivec2[8](
    ivec2( 2, -2), ivec2( 2, -1), ivec2( 2,  0), ivec2( 2,  1),
    ivec2( 2,  2), ivec2( 1,  2), ivec2( 0,  2), ivec2(-1,  2)
);

mediump int ulog2_u8(mediump int v) {
    mediump int r = 0;
    if (v >= 16) { r += 4; v >>= 4; }
    if (v >= 4)  { r += 2; v >>= 2; }
    if (v >= 2)  { r += 1; }
    return r;
}

mediump int constrain16(mediump int diff, mediump int threshold, mediump int shift) {
    mediump int ad = abs(diff);
    mediump int v = max(0, threshold - (ad >> shift));
    mediump int m = min(ad, v);
    return diff < 0 ? -m : m;
}

mediump int sample_f8(sampler2D tex, ivec2 c, ivec2 mx, inout mediump int pmin, inout mediump int pmax) {
    if (c.x < 0 || c.y < 0 || c.x > mx.x || c.y > mx.y) return -32768;
    mediump int v = int(round(texelFetch(tex, c, 0).r * 255.0));
    pmin = min(pmin, v);
    pmax = max(pmax, v);
    return v;
}

float cdef_plane8(sampler2D tex, ivec2 pos, ivec2 sz, uvec4 meta) {
    ivec2 mx = sz - ivec2(1);
    mediump int px = int(round(texelFetch(tex, pos, 0).r * 255.0));
    mediump int pri = int(meta.g);
    mediump int sec = int(meta.b);
    if (pri == 0 && sec == 0) return float(px) / 255.0;

    int dir = int(meta.r) & 7;
    int dp = (dir + 2) & 7;
    int dm = (dir + 6) & 7;
    mediump int dmp = int(meta.a);
    mediump int pt0 = 4 - (pri & 1);
    mediump int pt1 = (pt0 & 3) | 2;
    mediump int psh = pri != 0 ? max(0, dmp - ulog2_u8(pri)) : 0;
    mediump int ssh = sec != 0 ? max(0, dmp - ulog2_u8(sec)) : 0;

    mediump int pmin = px, pmax = px, sum = 0;
    if (pri != 0) {
        ivec2 o0 = OFF_K0[dir], o1 = OFF_K1[dir];
        mediump int p0 = sample_f8(tex, pos + o0, mx, pmin, pmax);
        mediump int p1 = sample_f8(tex, pos - o0, mx, pmin, pmax);
        if (p0 >= 0) sum += pt0 * constrain16(p0 - px, pri, psh);
        if (p1 >= 0) sum += pt0 * constrain16(p1 - px, pri, psh);
        mediump int p2 = sample_f8(tex, pos + o1, mx, pmin, pmax);
        mediump int p3 = sample_f8(tex, pos - o1, mx, pmin, pmax);
        if (p2 >= 0) sum += pt1 * constrain16(p2 - px, pri, psh);
        if (p3 >= 0) sum += pt1 * constrain16(p3 - px, pri, psh);
    }
    if (sec != 0) {
        ivec2 a0 = OFF_K0[dp], b0 = OFF_K0[dm];
        mediump int s0 = sample_f8(tex, pos + a0, mx, pmin, pmax);
        mediump int s1 = sample_f8(tex, pos - a0, mx, pmin, pmax);
        mediump int s2 = sample_f8(tex, pos + b0, mx, pmin, pmax);
        mediump int s3 = sample_f8(tex, pos - b0, mx, pmin, pmax);
        if (s0 >= 0) sum += 2 * constrain16(s0 - px, sec, ssh);
        if (s1 >= 0) sum += 2 * constrain16(s1 - px, sec, ssh);
        if (s2 >= 0) sum += 2 * constrain16(s2 - px, sec, ssh);
        if (s3 >= 0) sum += 2 * constrain16(s3 - px, sec, ssh);

        ivec2 a1 = OFF_K1[dp], b1 = OFF_K1[dm];
        mediump int s4 = sample_f8(tex, pos + a1, mx, pmin, pmax);
        mediump int s5 = sample_f8(tex, pos - a1, mx, pmin, pmax);
        mediump int s6 = sample_f8(tex, pos + b1, mx, pmin, pmax);
        mediump int s7 = sample_f8(tex, pos - b1, mx, pmin, pmax);
        if (s4 >= 0) sum += constrain16(s4 - px, sec, ssh);
        if (s5 >= 0) sum += constrain16(s5 - px, sec, ssh);
        if (s6 >= 0) sum += constrain16(s6 - px, sec, ssh);
        if (s7 >= 0) sum += constrain16(s7 - px, sec, ssh);
    }
    mediump int bias = sum < 0 ? 7 : 8;
    return float(clamp(px + ((bias + sum) >> 4), pmin, pmax)) / 255.0;
}

float gpu_grain(ivec2 p, float y) {
    uint h = uint(p.x) * 374761393u + uint(p.y) * 668265263u + u_grain_seed * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    float n = float(int((h >> 24) & 255u) - 128) / 128.0;
    float env = 1.0 - 0.5 * abs(y * 2.0 - 1.0);
    return n * u_grain_amp * env;
}

void main() {
    float y, u, v;
    ivec2 yp = clamp(ivec2(v_uv * vec2(u_y_size)), ivec2(0), u_y_size - 1);
    if (u_apply_cdef != 0) {
        ivec2 blk = yp >> 3;
        uvec4 my = texelFetch(u_cdef_y, blk, 0);
        uvec4 muv = texelFetch(u_cdef_uv, blk, 0);
        y = (my.g != 0u || my.b != 0u) ? cdef_plane8(u_y, yp, u_y_size, my) : texture(u_y, v_uv).r;
        if (muv.g != 0u || muv.b != 0u) {
            ivec2 uvp = clamp(ivec2(v_uv * vec2(u_uv_size)), ivec2(0), u_uv_size - 1);
            u = cdef_plane8(u_u, uvp, u_uv_size, muv) - 0.5;
            v = cdef_plane8(u_v, uvp, u_uv_size, muv) - 0.5;
        } else {
            u = texture(u_u, v_uv).r - 0.5;
            v = texture(u_v, v_uv).r - 0.5;
        }
    } else {
        y = texture(u_y, v_uv).r;
        u = texture(u_u, v_uv).r - 0.5;
        v = texture(u_v, v_uv).r - 0.5;
    }
    if (u_grain_amp > 0.0) {
        y = clamp(y + gpu_grain(yp, y), 0.0, 1.0);
    }
    if (u_full_range == 0) {
        y = (y - 16.0 / 255.0) * (255.0 / 219.0);
        u = u * (255.0 / 224.0);
        v = v * (255.0 / 224.0);
    }
    vec3 rgb;
    if (u_bt2020 != 0) {
        rgb = vec3(
            y + 1.4746 * v,
            y - 0.16455 * u - 0.57135 * v,
            y + 1.8814 * u
        );
    } else {
        rgb = vec3(
            y + 1.5748 * v,
            y - 0.18732 * u - 0.46812 * v,
            y + 1.8556 * u
        );
    }
    o = vec4(clamp(rgb, 0.0, 1.0), 1.0);
}"#;

const YUV10_FS: &str = r#"#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
in vec2 v_uv;
uniform usampler2D u_y;
uniform usampler2D u_u;
uniform usampler2D u_v;
uniform usampler2D u_cdef_y;
uniform usampler2D u_cdef_uv;
uniform ivec2 u_y_size;
uniform ivec2 u_uv_size;
uniform float u_max_val;
uniform int u_bd_shift;
uniform int u_apply_cdef;
uniform uint u_grain_seed;
uniform float u_grain_amp;
uniform int u_bt2020;
uniform int u_full_range;
out vec4 o;

const ivec2 OFF_K0[8] = ivec2[8](
    ivec2( 1, -1), ivec2( 1,  0), ivec2( 1,  0), ivec2( 1,  0),
    ivec2( 1,  1), ivec2( 0,  1), ivec2( 0,  1), ivec2( 0,  1)
);
const ivec2 OFF_K1[8] = ivec2[8](
    ivec2( 2, -2), ivec2( 2, -1), ivec2( 2,  0), ivec2( 2,  1),
    ivec2( 2,  2), ivec2( 1,  2), ivec2( 0,  2), ivec2(-1,  2)
);

mediump int ulog2_u8(mediump int v) {
    mediump int r = 0;
    if (v >= 16) { r += 4; v >>= 4; }
    if (v >= 4)  { r += 2; v >>= 2; }
    if (v >= 2)  { r += 1; }
    return r;
}

mediump int constrain16(mediump int diff, mediump int threshold, mediump int shift) {
    mediump int ad = abs(diff);
    mediump int v = max(0, threshold - (ad >> shift));
    mediump int m = min(ad, v);
    return diff < 0 ? -m : m;
}

mediump int sample_u16(usampler2D tex, ivec2 c, ivec2 mx, inout mediump int pmin, inout mediump int pmax) {
    if (c.x < 0 || c.y < 0 || c.x > mx.x || c.y > mx.y) return -32768;
    mediump int v = int(texelFetch(tex, c, 0).r);
    pmin = min(pmin, v);
    pmax = max(pmax, v);
    return v;
}

float cdef_plane16(usampler2D tex, ivec2 pos, ivec2 sz, uvec4 meta) {
    ivec2 mx = sz - ivec2(1);
    mediump int px = int(texelFetch(tex, pos, 0).r);
    mediump int pri = int(meta.g);
    mediump int sec = int(meta.b);
    if (pri == 0 && sec == 0) return float(px) / u_max_val;

    int dir = int(meta.r) & 7;
    int dp = (dir + 2) & 7;
    int dm = (dir + 6) & 7;
    mediump int dmp = int(meta.a);
    mediump int pt0 = 4 - ((pri >> u_bd_shift) & 1);
    mediump int pt1 = (pt0 & 3) | 2;
    mediump int psh = pri != 0 ? max(0, dmp - ulog2_u8(pri)) : 0;
    mediump int ssh = sec != 0 ? max(0, dmp - ulog2_u8(sec)) : 0;

    mediump int pmin = px, pmax = px, sum = 0;
    if (pri != 0) {
        ivec2 o0 = OFF_K0[dir], o1 = OFF_K1[dir];
        mediump int p0 = sample_u16(tex, pos + o0, mx, pmin, pmax);
        mediump int p1 = sample_u16(tex, pos - o0, mx, pmin, pmax);
        if (p0 >= 0) sum += pt0 * constrain16(p0 - px, pri, psh);
        if (p1 >= 0) sum += pt0 * constrain16(p1 - px, pri, psh);
        mediump int p2 = sample_u16(tex, pos + o1, mx, pmin, pmax);
        mediump int p3 = sample_u16(tex, pos - o1, mx, pmin, pmax);
        if (p2 >= 0) sum += pt1 * constrain16(p2 - px, pri, psh);
        if (p3 >= 0) sum += pt1 * constrain16(p3 - px, pri, psh);
    }
    if (sec != 0) {
        ivec2 a0 = OFF_K0[dp], b0 = OFF_K0[dm];
        mediump int s0 = sample_u16(tex, pos + a0, mx, pmin, pmax);
        mediump int s1 = sample_u16(tex, pos - a0, mx, pmin, pmax);
        mediump int s2 = sample_u16(tex, pos + b0, mx, pmin, pmax);
        mediump int s3 = sample_u16(tex, pos - b0, mx, pmin, pmax);
        if (s0 >= 0) sum += 2 * constrain16(s0 - px, sec, ssh);
        if (s1 >= 0) sum += 2 * constrain16(s1 - px, sec, ssh);
        if (s2 >= 0) sum += 2 * constrain16(s2 - px, sec, ssh);
        if (s3 >= 0) sum += 2 * constrain16(s3 - px, sec, ssh);

        ivec2 a1 = OFF_K1[dp], b1 = OFF_K1[dm];
        mediump int s4 = sample_u16(tex, pos + a1, mx, pmin, pmax);
        mediump int s5 = sample_u16(tex, pos - a1, mx, pmin, pmax);
        mediump int s6 = sample_u16(tex, pos + b1, mx, pmin, pmax);
        mediump int s7 = sample_u16(tex, pos - b1, mx, pmin, pmax);
        if (s4 >= 0) sum += constrain16(s4 - px, sec, ssh);
        if (s5 >= 0) sum += constrain16(s5 - px, sec, ssh);
        if (s6 >= 0) sum += constrain16(s6 - px, sec, ssh);
        if (s7 >= 0) sum += constrain16(s7 - px, sec, ssh);
    }
    mediump int bias = sum < 0 ? 7 : 8;
    return float(clamp(px + ((bias + sum) >> 4), pmin, pmax)) / u_max_val;
}

float sample_bilinear(usampler2D tex, vec2 uv, ivec2 sz) {
    vec2 fc = uv * vec2(sz) - 0.5;
    ivec2 p0 = clamp(ivec2(floor(fc)), ivec2(0), sz - 1);
    ivec2 p1 = min(p0 + 1, sz - 1);
    vec2 f = clamp(fract(fc), 0.0, 1.0);
    float s00 = float(texelFetch(tex, p0, 0).r);
    float s10 = float(texelFetch(tex, ivec2(p1.x, p0.y), 0).r);
    float s01 = float(texelFetch(tex, ivec2(p0.x, p1.y), 0).r);
    float s11 = float(texelFetch(tex, p1, 0).r);
    return mix(mix(s00, s10, f.x), mix(s01, s11, f.x), f.y) / u_max_val;
}

float gpu_grain(ivec2 p, float y) {
    uint h = uint(p.x) * 374761393u + uint(p.y) * 668265263u + u_grain_seed * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    float n = float(int((h >> 24) & 255u) - 128) / 128.0;
    float env = 1.0 - 0.5 * abs(y * 2.0 - 1.0);
    return n * u_grain_amp * env;
}

void main() {
    ivec2 yp = clamp(ivec2(v_uv * vec2(u_y_size)), ivec2(0), u_y_size - 1);
    float y, u, v;
    if (u_apply_cdef != 0) {
        ivec2 blk = yp >> 3;
        uvec4 my = texelFetch(u_cdef_y, blk, 0);
        uvec4 muv = texelFetch(u_cdef_uv, blk, 0);
        y = (my.g != 0u || my.b != 0u)
            ? cdef_plane16(u_y, yp, u_y_size, my)
            : float(texelFetch(u_y, yp, 0).r) / u_max_val;
        if (muv.g != 0u || muv.b != 0u) {
            ivec2 uvp = clamp(ivec2(v_uv * vec2(u_uv_size)), ivec2(0), u_uv_size - 1);
            u = cdef_plane16(u_u, uvp, u_uv_size, muv) - 0.5;
            v = cdef_plane16(u_v, uvp, u_uv_size, muv) - 0.5;
        } else {
            u = sample_bilinear(u_u, v_uv, u_uv_size) - 0.5;
            v = sample_bilinear(u_v, v_uv, u_uv_size) - 0.5;
        }
    } else {
        y = float(texelFetch(u_y, yp, 0).r) / u_max_val;
        u = sample_bilinear(u_u, v_uv, u_uv_size) - 0.5;
        v = sample_bilinear(u_v, v_uv, u_uv_size) - 0.5;
    }
    if (u_grain_amp > 0.0) {
        y = clamp(y + gpu_grain(yp, y), 0.0, 1.0);
    }
    if (u_full_range == 0) {
        y = (y - 16.0 / 255.0) * (255.0 / 219.0);
        u = u * (255.0 / 224.0);
        v = v * (255.0 / 224.0);
    }
    vec3 rgb;
    if (u_bt2020 != 0) {
        rgb = vec3(
            y + 1.4746 * v,
            y - 0.16455 * u - 0.57135 * v,
            y + 1.8814 * u
        );
    } else {
        rgb = vec3(
            y + 1.5748 * v,
            y - 0.18732 * u - 0.46812 * v,
            y + 1.8556 * u
        );
    }
    o = vec4(clamp(rgb, 0.0, 1.0), 1.0);
}"#;

pub struct VideoPass {
    vid_prog: glow::Program,
    vid_u_rect: Option<glow::UniformLocation>,
    vid_u_screen: Option<glow::UniformLocation>,
    vid_u_st: Option<glow::UniformLocation>,
    oes_tex: glow::Texture,
    oes_tex_raw: u32,

    sub_prog: glow::Program,
    sub_u_rect: Option<glow::UniformLocation>,
    sub_u_screen: Option<glow::UniformLocation>,
    sub_tex: glow::Texture,
    sub_size: (u32, u32),

    // GPU-offloaded planar YUV8/YUV10->RGB + Fused Spec-Exact AV1 CDEF + Film Grain pipeline
    yuv8_prog: glow::Program,
    yuv8_u_rect: Option<glow::UniformLocation>,
    yuv8_u_screen: Option<glow::UniformLocation>,
    yuv8_u_y_size: Option<glow::UniformLocation>,
    yuv8_u_uv_size: Option<glow::UniformLocation>,
    yuv8_u_apply_cdef: Option<glow::UniformLocation>,
    yuv8_u_grain_seed: Option<glow::UniformLocation>,
    yuv8_u_grain_amp: Option<glow::UniformLocation>,
    yuv8_u_bt2020: Option<glow::UniformLocation>,
    yuv8_u_full: Option<glow::UniformLocation>,

    yuv10_prog: glow::Program,
    yuv10_u_rect: Option<glow::UniformLocation>,
    yuv10_u_screen: Option<glow::UniformLocation>,
    yuv10_u_y_size: Option<glow::UniformLocation>,
    yuv10_u_uv_size: Option<glow::UniformLocation>,
    yuv10_u_max_val: Option<glow::UniformLocation>,
    yuv10_u_bd_shift: Option<glow::UniformLocation>,
    yuv10_u_apply_cdef: Option<glow::UniformLocation>,
    yuv10_u_grain_seed: Option<glow::UniformLocation>,
    yuv10_u_grain_amp: Option<glow::UniformLocation>,
    yuv10_u_bt2020: Option<glow::UniformLocation>,
    yuv10_u_full: Option<glow::UniformLocation>,

    yuv_tex: [glow::Texture; 3],
    cdef_tex: [glow::Texture; 2], // [0]=Y meta RGBA8UI, [1]=UV meta RGBA8UI
    cdef_size: (u32, u32),
    yuv_apply_cdef: bool,
    yuv_grain_seed: u32,
    yuv_grain_amp: f32,
    yuv_y_size: (u32, u32),
    yuv_uv_size: (u32, u32),
    yuv_bpc: u8,
    yuv_bt2020: bool,
    yuv_full_range: bool,

    vao: glow::VertexArray,
}

impl VideoPass {
    pub fn new(gl: &glow::Context) -> VideoPass {
        unsafe {
            let vid_prog = compile_program(gl, VIDEO_VS, VIDEO_FS);
            let sub_prog = compile_program(gl, SUB_VS, SUB_FS);
            let yuv8_prog = compile_program(gl, SUB_VS, YUV8_FS);
            let yuv10_prog = compile_program(gl, SUB_VS, YUV10_FS);
            let vao = gl.create_vertex_array().expect("vao");

            // Bind constant sampler units once for YUV8 and YUV10 shaders
            for prog in [yuv8_prog, yuv10_prog] {
                gl.use_program(Some(prog));
                gl.uniform_1_i32(gl.get_uniform_location(prog, "u_y").as_ref(), 0);
                gl.uniform_1_i32(gl.get_uniform_location(prog, "u_u").as_ref(), 1);
                gl.uniform_1_i32(gl.get_uniform_location(prog, "u_v").as_ref(), 2);
                gl.uniform_1_i32(gl.get_uniform_location(prog, "u_cdef_y").as_ref(), 3);
                gl.uniform_1_i32(gl.get_uniform_location(prog, "u_cdef_uv").as_ref(), 4);
            }

            let oes_tex = gl.create_texture().expect("oes_tex");
            gl.bind_texture(GL_TEXTURE_EXTERNAL_OES, Some(oes_tex));
            gl.tex_parameter_i32(GL_TEXTURE_EXTERNAL_OES, glow::TEXTURE_MIN_FILTER, glow::LINEAR as i32);
            gl.tex_parameter_i32(GL_TEXTURE_EXTERNAL_OES, glow::TEXTURE_MAG_FILTER, glow::LINEAR as i32);
            gl.tex_parameter_i32(GL_TEXTURE_EXTERNAL_OES, glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE as i32);
            gl.tex_parameter_i32(GL_TEXTURE_EXTERNAL_OES, glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE as i32);
            let oes_tex_raw = oes_tex.0.get();

            let sub_tex = gl.create_texture().expect("sub_tex");
            gl.bind_texture(glow::TEXTURE_2D, Some(sub_tex));
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::LINEAR as i32);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, glow::LINEAR as i32);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE as i32);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE as i32);

            let yuv_tex = [
                gl.create_texture().expect("yuv_y"),
                gl.create_texture().expect("yuv_u"),
                gl.create_texture().expect("yuv_v"),
            ];
            for t in yuv_tex {
                gl.bind_texture(glow::TEXTURE_2D, Some(t));
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE as i32);
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE as i32);
            }

            let cdef_tex = [
                gl.create_texture().expect("cdef_y"),
                gl.create_texture().expect("cdef_uv"),
            ];
            let zero_px = [0u8; 4];
            for t in cdef_tex {
                gl.bind_texture(glow::TEXTURE_2D, Some(t));
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::NEAREST as i32);
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, glow::NEAREST as i32);
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE as i32);
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE as i32);
                gl.tex_image_2d(
                    glow::TEXTURE_2D, 0, glow::RGBA8UI as i32, 1, 1, 0,
                    glow::RGBA_INTEGER, glow::UNSIGNED_BYTE, glow::PixelUnpackData::Slice(Some(&zero_px)),
                );
            }

            VideoPass {
                vid_u_rect: gl.get_uniform_location(vid_prog, "u_rect"),
                vid_u_screen: gl.get_uniform_location(vid_prog, "u_screen"),
                vid_u_st: gl.get_uniform_location(vid_prog, "u_st"),
                vid_prog,
                oes_tex,
                oes_tex_raw,
                sub_u_rect: gl.get_uniform_location(sub_prog, "u_rect"),
                sub_u_screen: gl.get_uniform_location(sub_prog, "u_screen"),
                sub_prog,
                sub_tex,
                sub_size: (0, 0),
                yuv8_u_rect: gl.get_uniform_location(yuv8_prog, "u_rect"),
                yuv8_u_screen: gl.get_uniform_location(yuv8_prog, "u_screen"),
                yuv8_u_y_size: gl.get_uniform_location(yuv8_prog, "u_y_size"),
                yuv8_u_uv_size: gl.get_uniform_location(yuv8_prog, "u_uv_size"),
                yuv8_u_apply_cdef: gl.get_uniform_location(yuv8_prog, "u_apply_cdef"),
                yuv8_u_grain_seed: gl.get_uniform_location(yuv8_prog, "u_grain_seed"),
                yuv8_u_grain_amp: gl.get_uniform_location(yuv8_prog, "u_grain_amp"),
                yuv8_u_bt2020: gl.get_uniform_location(yuv8_prog, "u_bt2020"),
                yuv8_u_full: gl.get_uniform_location(yuv8_prog, "u_full_range"),
                yuv8_prog,
                yuv10_u_rect: gl.get_uniform_location(yuv10_prog, "u_rect"),
                yuv10_u_screen: gl.get_uniform_location(yuv10_prog, "u_screen"),
                yuv10_u_y_size: gl.get_uniform_location(yuv10_prog, "u_y_size"),
                yuv10_u_uv_size: gl.get_uniform_location(yuv10_prog, "u_uv_size"),
                yuv10_u_max_val: gl.get_uniform_location(yuv10_prog, "u_max_val"),
                yuv10_u_bd_shift: gl.get_uniform_location(yuv10_prog, "u_bd_shift"),
                yuv10_u_apply_cdef: gl.get_uniform_location(yuv10_prog, "u_apply_cdef"),
                yuv10_u_grain_seed: gl.get_uniform_location(yuv10_prog, "u_grain_seed"),
                yuv10_u_grain_amp: gl.get_uniform_location(yuv10_prog, "u_grain_amp"),
                yuv10_u_bt2020: gl.get_uniform_location(yuv10_prog, "u_bt2020"),
                yuv10_u_full: gl.get_uniform_location(yuv10_prog, "u_full_range"),
                yuv10_prog,
                yuv_tex,
                cdef_tex,
                cdef_size: (0, 0),
                yuv_apply_cdef: false,
                yuv_grain_seed: 0,
                yuv_grain_amp: 0.0,
                yuv_y_size: (0, 0),
                yuv_uv_size: (0, 0),
                yuv_bpc: 0,
                yuv_bt2020: false,
                yuv_full_range: false,
                vao,
            }
        }
    }

    /// Raw GL texture ID to pass to Android's `new SurfaceTexture(texId)`.
    pub fn oes_texture_id(&self) -> u32 {
        self.oes_tex_raw
    }

    /// The SurfaceTexture's texture, for passes that read the frame (e.g. [`crate::anime4k`]).
    pub fn oes_texture(&self) -> glow::Texture {
        self.oes_tex
    }

    pub fn draw_video(
        &self,
        gl: &glow::Context,
        rect: (f32, f32, f32, f32),
        screen: (u32, u32),
        st_matrix: &[f32; 16],
    ) {
        unsafe {
            gl.viewport(0, 0, screen.0 as i32, screen.1 as i32);
            gl.disable(glow::BLEND);
            gl.use_program(Some(self.vid_prog));
            gl.bind_vertex_array(Some(self.vao));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(GL_TEXTURE_EXTERNAL_OES, Some(self.oes_tex));
            gl.uniform_4_f32(self.vid_u_rect.as_ref(), rect.0, rect.1, rect.2, rect.3);
            gl.uniform_2_f32(self.vid_u_screen.as_ref(), screen.0 as f32, screen.1 as f32);
            gl.uniform_matrix_4_f32_slice(self.vid_u_st.as_ref(), false, st_matrix);
            gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
            gl.bind_texture(GL_TEXTURE_EXTERNAL_OES, None);
        }
    }

    /// Zero-copy upload of raw planar YUV8 (`GL_R8`) or YUV10/12 (`GL_R16UI`) planes directly
    /// from `rav1d`'s aligned stride buffers via `GL_UNPACK_ROW_LENGTH`, plus optional per-8x8-block
    /// `RGBA8UI` CDEF metadata maps for Hybrid Non-Reference GPU CDEF.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_yuv_planes(
        &mut self,
        gl: &glow::Context,
        y_size: (u32, u32),
        uv_size: (u32, u32),
        bpc: u8,
        y_stride_px: i32,
        uv_stride_px: i32,
        y_bytes: &[u8],
        u_bytes: &[u8],
        v_bytes: &[u8],
        bt2020: bool,
        full_range: bool,
        cdef_meta: Option<(&[u8], &[u8], (u32, u32))>,
        grain: (u32, f32),
    ) {
        if y_size.0 == 0 || y_size.1 == 0 || uv_size.0 == 0 || uv_size.1 == 0 {
            return;
        }
        let is_high_bpc = bpc > 8;
        let realloc = self.yuv_y_size != y_size || self.yuv_uv_size != uv_size || self.yuv_bpc != bpc;
        let (internal_fmt, fmt, ty, filter, align) = if is_high_bpc {
            (glow::R16UI as i32, glow::RED_INTEGER, glow::UNSIGNED_SHORT, glow::NEAREST as i32, 2)
        } else {
            (glow::R8 as i32, glow::RED, glow::UNSIGNED_BYTE, glow::LINEAR as i32, 1)
        };

        let planes = [
            (0usize, y_size, y_stride_px, y_bytes),
            (1usize, uv_size, uv_stride_px, u_bytes),
            (2usize, uv_size, uv_stride_px, v_bytes),
        ];

        unsafe {
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, align);
            for (idx, (pw, ph), stride_px, data) in planes {
                gl.bind_texture(glow::TEXTURE_2D, Some(self.yuv_tex[idx]));
                if realloc {
                    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, filter);
                    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, filter);
                }
                gl.pixel_store_i32(glow::UNPACK_ROW_LENGTH, stride_px);
                if realloc {
                    gl.tex_image_2d(
                        glow::TEXTURE_2D,
                        0,
                        internal_fmt,
                        pw as i32,
                        ph as i32,
                        0,
                        fmt,
                        ty,
                        glow::PixelUnpackData::Slice(Some(data)),
                    );
                } else {
                    gl.tex_sub_image_2d(
                        glow::TEXTURE_2D,
                        0,
                        0,
                        0,
                        pw as i32,
                        ph as i32,
                        fmt,
                        ty,
                        glow::PixelUnpackData::Slice(Some(data)),
                    );
                }
            }
            gl.pixel_store_i32(glow::UNPACK_ROW_LENGTH, 0);

            // Upload compact RGBA8UI CDEF metadata maps ONLY on non-reference frames
            if let Some((cy, cuv, msize)) = cdef_meta
                && msize.0 > 0
                && msize.1 > 0
            {
                let cdef_realloc = self.cdef_size != msize;
                gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
                for (idx, data) in [(0usize, cy), (1usize, cuv)] {
                    gl.bind_texture(glow::TEXTURE_2D, Some(self.cdef_tex[idx]));
                    if cdef_realloc {
                        gl.tex_image_2d(
                            glow::TEXTURE_2D,
                            0,
                            glow::RGBA8UI as i32,
                            msize.0 as i32,
                            msize.1 as i32,
                            0,
                            glow::RGBA_INTEGER,
                            glow::UNSIGNED_BYTE,
                            glow::PixelUnpackData::Slice(Some(data)),
                        );
                    } else {
                        gl.tex_sub_image_2d(
                            glow::TEXTURE_2D,
                            0,
                            0,
                            0,
                            msize.0 as i32,
                            msize.1 as i32,
                            glow::RGBA_INTEGER,
                            glow::UNSIGNED_BYTE,
                            glow::PixelUnpackData::Slice(Some(data)),
                        );
                    }
                }
                self.cdef_size = msize;
                self.yuv_apply_cdef = true;
            } else {
                self.yuv_apply_cdef = false;
            }

            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
            gl.bind_texture(glow::TEXTURE_2D, None);
        }

        self.yuv_y_size = y_size;
        self.yuv_uv_size = uv_size;
        self.yuv_bpc = bpc;
        self.yuv_bt2020 = bt2020;
        self.yuv_full_range = full_range;
        self.yuv_grain_seed = grain.0;
        self.yuv_grain_amp = grain.1;
    }

    pub fn clear_yuv(&mut self) {
        self.yuv_y_size = (0, 0);
        self.yuv_uv_size = (0, 0);
        self.cdef_size = (0, 0);
        self.yuv_apply_cdef = false;
        self.yuv_grain_amp = 0.0;
        self.yuv_bpc = 0;
    }

    pub fn has_yuv(&self) -> bool {
        self.yuv_y_size.0 > 0 && self.yuv_y_size.1 > 0 && self.yuv_bpc > 0
    }

    pub fn draw_yuv(&self, gl: &glow::Context, rect: (f32, f32, f32, f32), screen: (u32, u32)) {
        if !self.has_yuv() {
            return;
        }
        unsafe {
            gl.viewport(0, 0, screen.0 as i32, screen.1 as i32);
            gl.disable(glow::BLEND);
            gl.bind_vertex_array(Some(self.vao));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.yuv_tex[0]));
            gl.active_texture(glow::TEXTURE1);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.yuv_tex[1]));
            gl.active_texture(glow::TEXTURE2);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.yuv_tex[2]));
            if self.yuv_apply_cdef {
                gl.active_texture(glow::TEXTURE3);
                gl.bind_texture(glow::TEXTURE_2D, Some(self.cdef_tex[0]));
                gl.active_texture(glow::TEXTURE4);
                gl.bind_texture(glow::TEXTURE_2D, Some(self.cdef_tex[1]));
            }

            if self.yuv_bpc > 8 {
                let max_val = ((1u32 << self.yuv_bpc) - 1) as f32;
                let bd_shift = i32::from(self.yuv_bpc.saturating_sub(8));
                gl.use_program(Some(self.yuv10_prog));
                gl.uniform_4_f32(self.yuv10_u_rect.as_ref(), rect.0, rect.1, rect.2, rect.3);
                gl.uniform_2_f32(self.yuv10_u_screen.as_ref(), screen.0 as f32, screen.1 as f32);
                gl.uniform_2_i32(self.yuv10_u_y_size.as_ref(), self.yuv_y_size.0 as i32, self.yuv_y_size.1 as i32);
                gl.uniform_2_i32(self.yuv10_u_uv_size.as_ref(), self.yuv_uv_size.0 as i32, self.yuv_uv_size.1 as i32);
                gl.uniform_1_f32(self.yuv10_u_max_val.as_ref(), max_val);
                gl.uniform_1_i32(self.yuv10_u_bd_shift.as_ref(), bd_shift);
                gl.uniform_1_i32(self.yuv10_u_apply_cdef.as_ref(), i32::from(self.yuv_apply_cdef));
                gl.uniform_1_u32(self.yuv10_u_grain_seed.as_ref(), self.yuv_grain_seed);
                gl.uniform_1_f32(self.yuv10_u_grain_amp.as_ref(), self.yuv_grain_amp);
                gl.uniform_1_i32(self.yuv10_u_bt2020.as_ref(), i32::from(self.yuv_bt2020));
                gl.uniform_1_i32(self.yuv10_u_full.as_ref(), i32::from(self.yuv_full_range));
            } else {
                gl.use_program(Some(self.yuv8_prog));
                gl.uniform_4_f32(self.yuv8_u_rect.as_ref(), rect.0, rect.1, rect.2, rect.3);
                gl.uniform_2_f32(self.yuv8_u_screen.as_ref(), screen.0 as f32, screen.1 as f32);
                gl.uniform_2_i32(self.yuv8_u_y_size.as_ref(), self.yuv_y_size.0 as i32, self.yuv_y_size.1 as i32);
                gl.uniform_2_i32(self.yuv8_u_uv_size.as_ref(), self.yuv_uv_size.0 as i32, self.yuv_uv_size.1 as i32);
                gl.uniform_1_i32(self.yuv8_u_apply_cdef.as_ref(), i32::from(self.yuv_apply_cdef));
                gl.uniform_1_u32(self.yuv8_u_grain_seed.as_ref(), self.yuv_grain_seed);
                gl.uniform_1_f32(self.yuv8_u_grain_amp.as_ref(), self.yuv_grain_amp);
                gl.uniform_1_i32(self.yuv8_u_bt2020.as_ref(), i32::from(self.yuv_bt2020));
                gl.uniform_1_i32(self.yuv8_u_full.as_ref(), i32::from(self.yuv_full_range));
            }
            gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
            if self.yuv_apply_cdef {
                gl.active_texture(glow::TEXTURE4);
                gl.bind_texture(glow::TEXTURE_2D, None);
                gl.active_texture(glow::TEXTURE3);
                gl.bind_texture(glow::TEXTURE_2D, None);
            }
            gl.active_texture(glow::TEXTURE2);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.active_texture(glow::TEXTURE1);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, None);
        }
    }

    pub fn upload_subtitle(&mut self, gl: &glow::Context, w: u32, h: u32, premul_rgba: &[u8]) {
        if w == 0 || h == 0 || premul_rgba.len() < (w * h * 4) as usize {
            self.sub_size = (0, 0);
            return;
        }
        unsafe {
            gl.bind_texture(glow::TEXTURE_2D, Some(self.sub_tex));
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
            if self.sub_size != (w, h) {
                gl.tex_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    glow::RGBA8 as i32,
                    w as i32,
                    h as i32,
                    0,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelUnpackData::Slice(Some(premul_rgba)),
                );
                self.sub_size = (w, h);
            } else {
                gl.tex_sub_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    0,
                    0,
                    w as i32,
                    h as i32,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelUnpackData::Slice(Some(premul_rgba)),
                );
            }
        }
    }

    pub fn clear_subtitle(&mut self) {
        self.sub_size = (0, 0);
    }

    pub fn draw_subtitle(&self, gl: &glow::Context, rect: (f32, f32, f32, f32), screen: (u32, u32)) {
        if self.sub_size.0 == 0 || self.sub_size.1 == 0 {
            return;
        }
        unsafe {
            gl.viewport(0, 0, screen.0 as i32, screen.1 as i32);
            gl.enable(glow::BLEND);
            gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
            gl.use_program(Some(self.sub_prog));
            gl.bind_vertex_array(Some(self.vao));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.sub_tex));
            gl.uniform_4_f32(self.sub_u_rect.as_ref(), rect.0, rect.1, rect.2, rect.3);
            gl.uniform_2_f32(self.sub_u_screen.as_ref(), screen.0 as f32, screen.1 as f32);
            gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
            gl.bind_texture(glow::TEXTURE_2D, None);
        }
    }
}

unsafe fn compile_program(gl: &glow::Context, vs_src: &str, fs_src: &str) -> glow::Program {
    unsafe {
        let p = gl.create_program().expect("program");
        let vs = gl.create_shader(glow::VERTEX_SHADER).expect("vs");
        gl.shader_source(vs, vs_src);
        gl.compile_shader(vs);
        if !gl.get_shader_compile_status(vs) {
            log::error!("VideoPass VS error: {}", gl.get_shader_info_log(vs));
        }
        let fs = gl.create_shader(glow::FRAGMENT_SHADER).expect("fs");
        gl.shader_source(fs, fs_src);
        gl.compile_shader(fs);
        if !gl.get_shader_compile_status(fs) {
            log::error!("VideoPass FS error: {}", gl.get_shader_info_log(fs));
        }
        gl.attach_shader(p, vs);
        gl.attach_shader(p, fs);
        gl.link_program(p);
        if !gl.get_program_link_status(p) {
            log::error!("VideoPass link error: {}", gl.get_program_info_log(p));
        }
        gl.delete_shader(vs);
        gl.delete_shader(fs);
        p
    }
}
