#version 310 es
// AMD FidelityFX Super Resolution 1.0 (FSR 1), EASU: the edge-aware enlarging pass.
// A port to OpenGL ES 3.1 of FsrEasuF (the 32-bit float path) from ffx_fsr1.h,
// FidelityFX-FSR v1.0.2, Copyright (c) 2021 Advanced Micro Devices, Inc. MIT licence,
// see LICENSE in this folder. The maths is AMD's, step for step, except that, as in
// AMD's own 16-bit path (FsrEasuH), positions stay 32-bit while colours and weights
// run at half precision, which phone graphics chips do about twice as fast. The bit
// tricks AMD uses for fast reciprocals only work on 32-bit numbers, so plain
// division stands in for them, kept away from zero.
precision mediump float;
precision highp int;

uniform mediump sampler2D u_src;
// FsrEasuCon's four constants, as floats.
uniform highp vec4 u_con0;
uniform highp vec4 u_con1;
uniform highp vec4 u_con2;
uniform highp vec4 u_con3;
out vec4 o;

float rcpLo(float a) { return 1.0 / max(a, 1.0 / 16384.0); }

void easuTap(inout vec3 aC, inout float aW, vec2 off, vec2 dir, vec2 len, float lob, float clp, vec3 c) {
    vec2 v;
    v.x = (off.x * dir.x) + (off.y * dir.y);
    v.y = (off.x * (-dir.y)) + (off.y * dir.x);
    v *= len;
    float d2 = min(v.x * v.x + v.y * v.y, clp);
    float wB = (2.0 / 5.0) * d2 - 1.0;
    float wA = lob * d2 - 1.0;
    wB *= wB;
    wA *= wA;
    wB = (25.0 / 16.0) * wB - (25.0 / 16.0 - 1.0);
    float w = wB * wA;
    aC += c * w;
    aW += w;
}

void easuSet(inout vec2 dir, inout float len, float w, float lA, float lB, float lC, float lD, float lE) {
    float dc = lD - lC;
    float cb = lC - lB;
    float lenX = rcpLo(max(abs(dc), abs(cb)));
    float dirX = lD - lB;
    dir.x += dirX * w;
    lenX = clamp(abs(dirX) * lenX, 0.0, 1.0);
    lenX *= lenX;
    len += lenX * w;
    float ec = lE - lC;
    float ca = lC - lA;
    float lenY = rcpLo(max(abs(ec), abs(ca)));
    float dirY = lE - lA;
    dir.y += dirY * w;
    lenY = clamp(abs(dirY) * lenY, 0.0, 1.0);
    lenY *= lenY;
    len += lenY * w;
}

void main() {
    highp vec2 ip = floor(gl_FragCoord.xy);
    highp vec2 ppH = ip * u_con0.xy + u_con0.zw;
    highp vec2 fp = floor(ppH);
    vec2 pp = ppH - fp;
    highp vec2 p0 = fp * u_con1.xy + u_con1.zw;
    highp vec2 p1 = p0 + u_con2.xy;
    highp vec2 p2 = p0 + u_con2.zw;
    highp vec2 p3 = p0 + u_con3.xy;
    vec4 bczzR = textureGather(u_src, p0, 0);
    vec4 bczzG = textureGather(u_src, p0, 1);
    vec4 bczzB = textureGather(u_src, p0, 2);
    vec4 ijfeR = textureGather(u_src, p1, 0);
    vec4 ijfeG = textureGather(u_src, p1, 1);
    vec4 ijfeB = textureGather(u_src, p1, 2);
    vec4 klhgR = textureGather(u_src, p2, 0);
    vec4 klhgG = textureGather(u_src, p2, 1);
    vec4 klhgB = textureGather(u_src, p2, 2);
    vec4 zzonR = textureGather(u_src, p3, 0);
    vec4 zzonG = textureGather(u_src, p3, 1);
    vec4 zzonB = textureGather(u_src, p3, 2);
    vec4 bczzL = bczzB * 0.5 + (bczzR * 0.5 + bczzG);
    vec4 ijfeL = ijfeB * 0.5 + (ijfeR * 0.5 + ijfeG);
    vec4 klhgL = klhgB * 0.5 + (klhgR * 0.5 + klhgG);
    vec4 zzonL = zzonB * 0.5 + (zzonR * 0.5 + zzonG);
    float bL = bczzL.x;
    float cL = bczzL.y;
    float iL = ijfeL.x;
    float jL = ijfeL.y;
    float fL = ijfeL.z;
    float eL = ijfeL.w;
    float kL = klhgL.x;
    float lL = klhgL.y;
    float hL = klhgL.z;
    float gL = klhgL.w;
    float oL = zzonL.z;
    float nL = zzonL.w;
    vec2 dir = vec2(0.0);
    float len = 0.0;
    easuSet(dir, len, (1.0 - pp.x) * (1.0 - pp.y), bL, eL, fL, gL, jL);
    easuSet(dir, len, pp.x * (1.0 - pp.y), cL, fL, gL, hL, kL);
    easuSet(dir, len, (1.0 - pp.x) * pp.y, fL, iL, jL, kL, nL);
    easuSet(dir, len, pp.x * pp.y, gL, jL, kL, lL, oL);
    highp vec2 dirH = dir;
    highp float dirR = dirH.x * dirH.x + dirH.y * dirH.y;
    bool zro = dirR < (1.0 / 32768.0);
    dirR = zro ? 1.0 : inversesqrt(dirR);
    dirH.x = zro ? 1.0 : dirH.x;
    dir = dirH * dirR;
    len = len * 0.5;
    len *= len;
    float stretch = (dir.x * dir.x + dir.y * dir.y) * rcpLo(max(abs(dir.x), abs(dir.y)));
    vec2 len2 = vec2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
    float lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * len;
    float clp = rcpLo(lob);
    vec3 min4 = min(min(vec3(ijfeR.z, ijfeG.z, ijfeB.z), min(vec3(klhgR.w, klhgG.w, klhgB.w), vec3(ijfeR.y, ijfeG.y, ijfeB.y))),
                    vec3(klhgR.x, klhgG.x, klhgB.x));
    vec3 max4 = max(max(vec3(ijfeR.z, ijfeG.z, ijfeB.z), max(vec3(klhgR.w, klhgG.w, klhgB.w), vec3(ijfeR.y, ijfeG.y, ijfeB.y))),
                    vec3(klhgR.x, klhgG.x, klhgB.x));
    vec3 aC = vec3(0.0);
    float aW = 0.0;
    easuTap(aC, aW, vec2( 0.0, -1.0) - pp, dir, len2, lob, clp, vec3(bczzR.x, bczzG.x, bczzB.x)); // b
    easuTap(aC, aW, vec2( 1.0, -1.0) - pp, dir, len2, lob, clp, vec3(bczzR.y, bczzG.y, bczzB.y)); // c
    easuTap(aC, aW, vec2(-1.0,  1.0) - pp, dir, len2, lob, clp, vec3(ijfeR.x, ijfeG.x, ijfeB.x)); // i
    easuTap(aC, aW, vec2( 0.0,  1.0) - pp, dir, len2, lob, clp, vec3(ijfeR.y, ijfeG.y, ijfeB.y)); // j
    easuTap(aC, aW, vec2( 0.0,  0.0) - pp, dir, len2, lob, clp, vec3(ijfeR.z, ijfeG.z, ijfeB.z)); // f
    easuTap(aC, aW, vec2(-1.0,  0.0) - pp, dir, len2, lob, clp, vec3(ijfeR.w, ijfeG.w, ijfeB.w)); // e
    easuTap(aC, aW, vec2( 1.0,  1.0) - pp, dir, len2, lob, clp, vec3(klhgR.x, klhgG.x, klhgB.x)); // k
    easuTap(aC, aW, vec2( 2.0,  1.0) - pp, dir, len2, lob, clp, vec3(klhgR.y, klhgG.y, klhgB.y)); // l
    easuTap(aC, aW, vec2( 2.0,  0.0) - pp, dir, len2, lob, clp, vec3(klhgR.z, klhgG.z, klhgB.z)); // h
    easuTap(aC, aW, vec2( 1.0,  0.0) - pp, dir, len2, lob, clp, vec3(klhgR.w, klhgG.w, klhgB.w)); // g
    easuTap(aC, aW, vec2( 1.0,  2.0) - pp, dir, len2, lob, clp, vec3(zzonR.z, zzonG.z, zzonB.z)); // o
    easuTap(aC, aW, vec2( 0.0,  2.0) - pp, dir, len2, lob, clp, vec3(zzonR.w, zzonG.w, zzonB.w)); // n
    o = vec4(min(max4, max(min4, aC * (1.0 / aW))), 1.0);
}
