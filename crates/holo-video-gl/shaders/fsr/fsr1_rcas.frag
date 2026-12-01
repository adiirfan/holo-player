#version 310 es
// AMD FidelityFX Super Resolution 1.0 (FSR 1), RCAS: the sharpening pass run after EASU.
// A port to OpenGL ES 3.1 of FsrRcasF (the 32-bit float path, no denoise) from
// ffx_fsr1.h, FidelityFX-FSR v1.0.2, Copyright (c) 2021 Advanced Micro Devices, Inc.
// MIT licence, see LICENSE in this folder. Colours run at half precision, as in AMD's
// 16-bit path (FsrRcasH); plain division stands in for the 32-bit reciprocal trick.
precision mediump float;
precision highp int;

uniform mediump sampler2D u_src;
// FsrRcasCon: exp2(-sharpness in stops).
uniform highp float u_sharp;
out vec4 o;

#define FSR_RCAS_LIMIT (0.25 - (1.0 / 16.0))

float rcpMed(float a) { return 1.0 / a; }

vec3 load(ivec2 p, ivec2 hi) { return texelFetch(u_src, clamp(p, ivec2(0), hi), 0).rgb; }

void main() {
    ivec2 sp = ivec2(gl_FragCoord.xy);
    ivec2 hi = textureSize(u_src, 0) - 1;
    vec3 b = load(sp + ivec2( 0, -1), hi);
    vec3 d = load(sp + ivec2(-1,  0), hi);
    vec3 e = load(sp, hi);
    vec3 f = load(sp + ivec2( 1,  0), hi);
    vec3 h = load(sp + ivec2( 0,  1), hi);
    vec3 mn4 = min(min(b, min(d, f)), h);
    vec3 mx4 = max(max(b, max(d, f)), h);
    // The original divides by zero on pure black or white (giving 0 * inf); the
    // guards keep that a plain zero on drivers that do not order NaN the same way.
    vec3 hitMin = min(mn4, e) / max(4.0 * mx4, vec3(1.0 / 16384.0));
    vec3 hitMax = (1.0 - max(mx4, e)) / min(4.0 * mn4 - 4.0, vec3(-1.0 / 16384.0));
    vec3 lobeRGB = max(-hitMin, hitMax);
    float lobe = max(-FSR_RCAS_LIMIT, min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0)) * u_sharp;
    float rcpL = rcpMed(4.0 * lobe + 1.0);
    o = vec4((lobe * b + lobe * d + lobe * h + lobe * f + e) * rcpL, 1.0);
}
