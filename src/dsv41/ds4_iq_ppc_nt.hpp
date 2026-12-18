// POWER9 VSX multi-token IQ/Q3_K rows for the CPU lane gate/up path.  Two tokens per pass decode the weight
// blocks once; every token keeps the exact arithmetic order of ggml-cpu's single-token PowerPC vec_dot.
#pragma once
#if defined(__POWER9_VECTOR__)
#include <altivec.h>
#include <cstdint>
#include <cstring>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "../../third_party/strata-ggml/ggml/src/ggml-common.h"

namespace strata::ds4::gguf::ppc_nt {
namespace {
constexpr int kQK = 256;
static const uint8_t keven_mask_q2xs[1024] = {
    0,0,0,0,0,0,0,0,0xff,0,0,0,0,0,0,0xff,0,0xff,0,0,0,0,0,0xff,0xff,0xff,0,0,0,0,0,0,
    0,0,0xff,0,0,0,0,0xff,0xff,0,0xff,0,0,0,0,0,0,0xff,0xff,0,0,0,0,0,0xff,0xff,0xff,0,0,0,0,0xff,
    0,0,0,0xff,0,0,0,0xff,0xff,0,0,0xff,0,0,0,0,0,0xff,0,0xff,0,0,0,0,0xff,0xff,0,0xff,0,0,0,0xff,
    0,0,0xff,0xff,0,0,0,0,0xff,0,0xff,0xff,0,0,0,0xff,0,0xff,0xff,0xff,0,0,0,0xff,0xff,0xff,0xff,0xff,0,0,0,0,
    0,0,0,0,0xff,0,0,0xff,0xff,0,0,0,0xff,0,0,0,0,0xff,0,0,0xff,0,0,0,0xff,0xff,0,0,0xff,0,0,0xff,
    0,0,0xff,0,0xff,0,0,0,0xff,0,0xff,0,0xff,0,0,0xff,0,0xff,0xff,0,0xff,0,0,0xff,0xff,0xff,0xff,0,0xff,0,0,0,
    0,0,0,0xff,0xff,0,0,0,0xff,0,0,0xff,0xff,0,0,0xff,0,0xff,0,0xff,0xff,0,0,0xff,0xff,0xff,0,0xff,0xff,0,0,0,
    0,0,0xff,0xff,0xff,0,0,0xff,0xff,0,0xff,0xff,0xff,0,0,0,0,0xff,0xff,0xff,0xff,0,0,0,0xff,0xff,0xff,0xff,0xff,0,0,0xff,
    0,0,0,0,0,0xff,0,0xff,0xff,0,0,0,0,0xff,0,0,0,0xff,0,0,0,0xff,0,0,0xff,0xff,0,0,0,0xff,0,0xff,
    0,0,0xff,0,0,0xff,0,0,0xff,0,0xff,0,0,0xff,0,0xff,0,0xff,0xff,0,0,0xff,0,0xff,0xff,0xff,0xff,0,0,0xff,0,0,
    0,0,0,0xff,0,0xff,0,0,0xff,0,0,0xff,0,0xff,0,0xff,0,0xff,0,0xff,0,0xff,0,0xff,0xff,0xff,0,0xff,0,0xff,0,0,
    0,0,0xff,0xff,0,0xff,0,0xff,0xff,0,0xff,0xff,0,0xff,0,0,0,0xff,0xff,0xff,0,0xff,0,0,0xff,0xff,0xff,0xff,0,0xff,0,0xff,
    0,0,0,0,0xff,0xff,0,0,0xff,0,0,0,0xff,0xff,0,0xff,0,0xff,0,0,0xff,0xff,0,0xff,0xff,0xff,0,0,0xff,0xff,0,0,
    0,0,0xff,0,0xff,0xff,0,0xff,0xff,0,0xff,0,0xff,0xff,0,0,0,0xff,0xff,0,0xff,0xff,0,0,0xff,0xff,0xff,0,0xff,0xff,0,0xff,
    0,0,0,0xff,0xff,0xff,0,0xff,0xff,0,0,0xff,0xff,0xff,0,0,0,0xff,0,0xff,0xff,0xff,0,0,0xff,0xff,0,0xff,0xff,0xff,0,0xff,
    0,0,0xff,0xff,0xff,0xff,0,0,0xff,0,0xff,0xff,0xff,0xff,0,0xff,0,0xff,0xff,0xff,0xff,0xff,0,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0,0,
    0,0,0,0,0,0,0xff,0xff,0xff,0,0,0,0,0,0xff,0,0,0xff,0,0,0,0,0xff,0,0xff,0xff,0,0,0,0,0xff,0xff,
    0,0,0xff,0,0,0,0xff,0,0xff,0,0xff,0,0,0,0xff,0xff,0,0xff,0xff,0,0,0,0xff,0xff,0xff,0xff,0xff,0,0,0,0xff,0,
    0,0,0,0xff,0,0,0xff,0,0xff,0,0,0xff,0,0,0xff,0xff,0,0xff,0,0xff,0,0,0xff,0xff,0xff,0xff,0,0xff,0,0,0xff,0,
    0,0,0xff,0xff,0,0,0xff,0xff,0xff,0,0xff,0xff,0,0,0xff,0,0,0xff,0xff,0xff,0,0,0xff,0,0xff,0xff,0xff,0xff,0,0,0xff,0xff,
    0,0,0,0,0xff,0,0xff,0,0xff,0,0,0,0xff,0,0xff,0xff,0,0xff,0,0,0xff,0,0xff,0xff,0xff,0xff,0,0,0xff,0,0xff,0,
    0,0,0xff,0,0xff,0,0xff,0xff,0xff,0,0xff,0,0xff,0,0xff,0,0,0xff,0xff,0,0xff,0,0xff,0,0xff,0xff,0xff,0,0xff,0,0xff,0xff,
    0,0,0,0xff,0xff,0,0xff,0xff,0xff,0,0,0xff,0xff,0,0xff,0,0,0xff,0,0xff,0xff,0,0xff,0,0xff,0xff,0,0xff,0xff,0,0xff,0xff,
    0,0,0xff,0xff,0xff,0,0xff,0,0xff,0,0xff,0xff,0xff,0,0xff,0xff,0,0xff,0xff,0xff,0xff,0,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0,0xff,0,
    0,0,0,0,0,0xff,0xff,0,0xff,0,0,0,0,0xff,0xff,0xff,0,0xff,0,0,0,0xff,0xff,0xff,0xff,0xff,0,0,0,0xff,0xff,0,
    0,0,0xff,0,0,0xff,0xff,0xff,0xff,0,0xff,0,0,0xff,0xff,0,0,0xff,0xff,0,0,0xff,0xff,0,0xff,0xff,0xff,0,0,0xff,0xff,0xff,
    0,0,0,0xff,0,0xff,0xff,0xff,0xff,0,0,0xff,0,0xff,0xff,0,0,0xff,0,0xff,0,0xff,0xff,0,0xff,0xff,0,0xff,0,0xff,0xff,0xff,
    0,0,0xff,0xff,0,0xff,0xff,0,0xff,0,0xff,0xff,0,0xff,0xff,0xff,0,0xff,0xff,0xff,0,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0,0xff,0xff,0,
    0,0,0,0,0xff,0xff,0xff,0xff,0xff,0,0,0,0xff,0xff,0xff,0,0,0xff,0,0,0xff,0xff,0xff,0,0xff,0xff,0,0,0xff,0xff,0xff,0xff,
    0,0,0xff,0,0xff,0xff,0xff,0,0xff,0,0xff,0,0xff,0xff,0xff,0xff,0,0xff,0xff,0,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0,0xff,0xff,0xff,0,
    0,0,0,0xff,0xff,0xff,0xff,0,0xff,0,0,0xff,0xff,0xff,0xff,0xff,0,0xff,0,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0,0xff,0xff,0xff,0xff,0,
    0,0,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0,0xff,0xff,0xff,0xff,0xff,0,0,0xff,0xff,0xff,0xff,0xff,0xff,0,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,
};

inline __vector float vf0() { return vec_splats(0.0f); }

// the exact fp16->fp32 conversion ggml-cpu's PowerPC vec_dot uses (simd-mappings.h)
static inline float power_fp16_to_fp32(ggml_half h) {
    float f;
    double d;
    __asm__(
        "mtfprd %0,%2\n"
        "xscvhpdp %0,%0\n"
        "frsp %1,%0\n" :
        /* temp */ "=d"(d),
        /* out */  "=f"(f):
        /* in */   "r"(h));
    return f;
}

static inline float hsum4(__vector float v) {
    v = vec_add(v, vec_sld(v, v, 4));
    v = vec_add(v, vec_sld(v, v, 8));
    return vec_extract(v, 0);
}

// ---------------------------------------------------------------- IQ2_XXS
static void dot_iq2_xxs_nt2(const block_iq2_xxs* x, const block_q8_K* y0, const block_q8_K* y1, int nb, float* s0, float* s1) {
    const __vector int v0 = vec_splats((int32_t) 0);
    __vector float f00 = vf0(), f01 = vf0(), f02 = vf0(), f03 = vf0();
    __vector float f10 = vf0(), f11 = vf0(), f12 = vf0(), f13 = vf0();
    const uint64_t* signs64 = (const uint64_t*) keven_mask_q2xs;
    for (int i = 0; i < nb; ++i) {
        const __vector float vxd = vec_splats(power_fp16_to_fp32(x[i].d));
        const __vector float vd0 = vec_mul(vxd, vec_splats(y0[i].d));
        const __vector float vd1 = vec_mul(vxd, vec_splats(y1[i].d));
        __vector signed int a0 = v0, a1 = v0, a2 = v0, a3 = v0;
        __vector signed int b0 = v0, b1 = v0, b2 = v0, b3 = v0;
        const uint16_t* q2 = x[i].qs;
        const int8_t* q80 = y0[i].qs;
        const int8_t* q81 = y1[i].qs;
        for (int j = 0; j < kQK / 32; j += 2) {
            uint32_t qw0, qw1, qw2, qw3;
            memcpy(&qw0, q2, 4); memcpy(&qw1, q2 + 2, 4); memcpy(&qw2, q2 + 4, 4); memcpy(&qw3, q2 + 6, 4);
            q2 += 8;
            const uint8_t gb0 = (uint8_t) qw0, gb1 = (uint8_t) (qw0 >> 8), gb2 = (uint8_t) (qw0 >> 16), gb3 = (uint8_t) (qw0 >> 24);
            const uint8_t gb8 = (uint8_t) qw2, gb9 = (uint8_t) (qw2 >> 8), gb10 = (uint8_t) (qw2 >> 16), gb11 = (uint8_t) (qw2 >> 24);
            __vector signed long long g0 = {*(const int64_t*) (iq2xxs_grid + gb0), *(const int64_t*) (iq2xxs_grid + gb1)};
            __vector signed long long g1 = {*(const int64_t*) (iq2xxs_grid + gb2), *(const int64_t*) (iq2xxs_grid + gb3)};
            __vector signed long long g2 = {*(const int64_t*) (iq2xxs_grid + gb8), *(const int64_t*) (iq2xxs_grid + gb9)};
            __vector signed long long g3 = {*(const int64_t*) (iq2xxs_grid + gb10), *(const int64_t*) (iq2xxs_grid + gb11)};
            __vector signed long long sg0 = {*(const int64_t*) (signs64 + ((qw1 >> 0) & 127)), *(const int64_t*) (signs64 + ((qw1 >> 7) & 127))};
            __vector signed long long sg1 = {*(const int64_t*) (signs64 + ((qw1 >> 14) & 127)), *(const int64_t*) (signs64 + ((qw1 >> 21) & 127))};
            __vector signed long long sg2 = {*(const int64_t*) (signs64 + ((qw3 >> 0) & 127)), *(const int64_t*) (signs64 + ((qw3 >> 7) & 127))};
            __vector signed long long sg3 = {*(const int64_t*) (signs64 + ((qw3 >> 14) & 127)), *(const int64_t*) (signs64 + ((qw3 >> 21) & 127))};
            __vector signed char w0 = vec_sub(vec_xor((__vector signed char) sg0, (__vector signed char) g0), (__vector signed char) sg0);
            __vector signed char w1 = vec_sub(vec_xor((__vector signed char) sg1, (__vector signed char) g1), (__vector signed char) sg1);
            __vector signed char w2 = vec_sub(vec_xor((__vector signed char) sg2, (__vector signed char) g2), (__vector signed char) sg2);
            __vector signed char w3 = vec_sub(vec_xor((__vector signed char) sg3, (__vector signed char) g3), (__vector signed char) sg3);
            const uint16_t ls0 = qw1 >> 28, ls1 = qw3 >> 28;
            const __vector signed short sc01 = vec_splats((int16_t) (2 * ls0 + 1));
            const __vector signed short sc23 = vec_splats((int16_t) (2 * ls1 + 1));
            {
                const __vector signed char q8y0 = vec_xl(0, q80), q8y1 = vec_xl(16, q80), q8y2 = vec_xl(32, q80), q8y3 = vec_xl(48, q80);
                q80 += 64;
                __vector signed short qv0 = vec_add(vec_mule(w0, q8y0), vec_mulo(w0, q8y0));
                __vector signed short qv1 = vec_add(vec_mule(w1, q8y1), vec_mulo(w1, q8y1));
                __vector signed short qv2 = vec_add(vec_mule(w2, q8y2), vec_mulo(w2, q8y2));
                __vector signed short qv3 = vec_add(vec_mule(w3, q8y3), vec_mulo(w3, q8y3));
                a0 = vec_msum(qv0, sc01, a0);
                a1 = vec_msum(qv1, sc01, a1);
                a2 = vec_msum(qv2, sc23, a2);
                a3 = vec_msum(qv3, sc23, a3);
            }
            {
                const __vector signed char q8y0 = vec_xl(0, q81), q8y1 = vec_xl(16, q81), q8y2 = vec_xl(32, q81), q8y3 = vec_xl(48, q81);
                q81 += 64;
                __vector signed short qv0 = vec_add(vec_mule(w0, q8y0), vec_mulo(w0, q8y0));
                __vector signed short qv1 = vec_add(vec_mule(w1, q8y1), vec_mulo(w1, q8y1));
                __vector signed short qv2 = vec_add(vec_mule(w2, q8y2), vec_mulo(w2, q8y2));
                __vector signed short qv3 = vec_add(vec_mule(w3, q8y3), vec_mulo(w3, q8y3));
                b0 = vec_msum(qv0, sc01, b0);
                b1 = vec_msum(qv1, sc01, b1);
                b2 = vec_msum(qv2, sc23, b2);
                b3 = vec_msum(qv3, sc23, b3);
            }
        }
        f00 = vec_madd(vec_ctf(a0, 0), vd0, f00); f01 = vec_madd(vec_ctf(a1, 0), vd0, f01);
        f02 = vec_madd(vec_ctf(a2, 0), vd0, f02); f03 = vec_madd(vec_ctf(a3, 0), vd0, f03);
        f10 = vec_madd(vec_ctf(b0, 0), vd1, f10); f11 = vec_madd(vec_ctf(b1, 0), vd1, f11);
        f12 = vec_madd(vec_ctf(b2, 0), vd1, f12); f13 = vec_madd(vec_ctf(b3, 0), vd1, f13);
    }
    *s0 = 0.125f * hsum4(vec_add(vec_add(f00, f02), vec_add(f01, f03)));
    *s1 = 0.125f * hsum4(vec_add(vec_add(f10, f12), vec_add(f11, f13)));
}

// ---------------------------------------------------------------- IQ2_XS
static void dot_iq2_xs_nt2(const block_iq2_xs* x, const block_q8_K* y0, const block_q8_K* y1, int nb, float* s0, float* s1) {
    const __vector int v0 = vec_splats((int32_t) 0);
    __vector float f00 = vf0(), f01 = vf0(), f02 = vf0(), f03 = vf0();
    __vector float f10 = vf0(), f11 = vf0(), f12 = vf0(), f13 = vf0();
    const uint64_t* signs64 = (const uint64_t*) keven_mask_q2xs;
    for (int i = 0; i < nb; ++i) {
        const __vector float vxd = vec_splats(power_fp16_to_fp32(x[i].d));
        const __vector float vd0 = vec_mul(vxd, vec_splats(y0[i].d));
        const __vector float vd1 = vec_mul(vxd, vec_splats(y1[i].d));
        __vector signed int a0 = v0, a1 = v0, a2 = v0, a3 = v0;
        __vector signed int b0 = v0, b1 = v0, b2 = v0, b3 = v0;
        const uint16_t* q2 = x[i].qs;
        const uint8_t* sc = x[i].scales;
        const int8_t* q80 = y0[i].qs;
        const int8_t* q81 = y1[i].qs;
        for (int j = 0; j < kQK / 64; ++j) {
            uint32_t qw0, qw1, qw2, qw3;
            memcpy(&qw0, q2, 4); memcpy(&qw1, q2 + 2, 4); memcpy(&qw2, q2 + 4, 4); memcpy(&qw3, q2 + 6, 4);
            q2 += 8;
            const uint16_t p0 = (uint16_t) qw0, p1 = (uint16_t) (qw0 >> 16), p2 = (uint16_t) qw1, p3 = (uint16_t) (qw1 >> 16);
            const uint16_t p4 = (uint16_t) qw2, p5 = (uint16_t) (qw2 >> 16), p6 = (uint16_t) qw3, p7 = (uint16_t) (qw3 >> 16);
            __vector signed long long g0 = {*(const int64_t*) (iq2xs_grid + (p0 & 511)), *(const int64_t*) (iq2xs_grid + (p1 & 511))};
            __vector signed long long g1 = {*(const int64_t*) (iq2xs_grid + (p2 & 511)), *(const int64_t*) (iq2xs_grid + (p3 & 511))};
            __vector signed long long g2 = {*(const int64_t*) (iq2xs_grid + (p4 & 511)), *(const int64_t*) (iq2xs_grid + (p5 & 511))};
            __vector signed long long g3 = {*(const int64_t*) (iq2xs_grid + (p6 & 511)), *(const int64_t*) (iq2xs_grid + (p7 & 511))};
            __vector signed long long sg0 = {*(const int64_t*) (signs64 + (p0 >> 9)), *(const int64_t*) (signs64 + (p1 >> 9))};
            __vector signed long long sg1 = {*(const int64_t*) (signs64 + (p2 >> 9)), *(const int64_t*) (signs64 + (p3 >> 9))};
            __vector signed long long sg2 = {*(const int64_t*) (signs64 + (p4 >> 9)), *(const int64_t*) (signs64 + (p5 >> 9))};
            __vector signed long long sg3 = {*(const int64_t*) (signs64 + (p6 >> 9)), *(const int64_t*) (signs64 + (p7 >> 9))};
            __vector signed char w0 = vec_sub(vec_xor((__vector signed char) sg0, (__vector signed char) g0), (__vector signed char) sg0);
            __vector signed char w1 = vec_sub(vec_xor((__vector signed char) sg1, (__vector signed char) g1), (__vector signed char) sg1);
            __vector signed char w2 = vec_sub(vec_xor((__vector signed char) sg2, (__vector signed char) g2), (__vector signed char) sg2);
            __vector signed char w3 = vec_sub(vec_xor((__vector signed char) sg3, (__vector signed char) g3), (__vector signed char) sg3);
            const uint16_t ls0 = sc[0] & 0xf, ls1 = sc[0] >> 4, ls2 = sc[1] & 0xf, ls3 = sc[1] >> 4;
            sc += 2;
            const __vector signed short s0v = vec_splats((int16_t) (2 * ls0 + 1));
            const __vector signed short s1v = vec_splats((int16_t) (2 * ls1 + 1));
            const __vector signed short s2v = vec_splats((int16_t) (2 * ls2 + 1));
            const __vector signed short s3v = vec_splats((int16_t) (2 * ls3 + 1));
            {
                const __vector signed char q8y0 = vec_xl(0, q80), q8y1 = vec_xl(16, q80), q8y2 = vec_xl(32, q80), q8y3 = vec_xl(48, q80);
                q80 += 64;
                __vector signed short qv0 = vec_add(vec_mule(w0, q8y0), vec_mulo(w0, q8y0));
                __vector signed short qv1 = vec_add(vec_mule(w1, q8y1), vec_mulo(w1, q8y1));
                __vector signed short qv2 = vec_add(vec_mule(w2, q8y2), vec_mulo(w2, q8y2));
                __vector signed short qv3 = vec_add(vec_mule(w3, q8y3), vec_mulo(w3, q8y3));
                a0 = vec_msum(qv0, s0v, a0); a1 = vec_msum(qv1, s1v, a1); a2 = vec_msum(qv2, s2v, a2); a3 = vec_msum(qv3, s3v, a3);
            }
            {
                const __vector signed char q8y0 = vec_xl(0, q81), q8y1 = vec_xl(16, q81), q8y2 = vec_xl(32, q81), q8y3 = vec_xl(48, q81);
                q81 += 64;
                __vector signed short qv0 = vec_add(vec_mule(w0, q8y0), vec_mulo(w0, q8y0));
                __vector signed short qv1 = vec_add(vec_mule(w1, q8y1), vec_mulo(w1, q8y1));
                __vector signed short qv2 = vec_add(vec_mule(w2, q8y2), vec_mulo(w2, q8y2));
                __vector signed short qv3 = vec_add(vec_mule(w3, q8y3), vec_mulo(w3, q8y3));
                b0 = vec_msum(qv0, s0v, b0); b1 = vec_msum(qv1, s1v, b1); b2 = vec_msum(qv2, s2v, b2); b3 = vec_msum(qv3, s3v, b3);
            }
        }
        f00 = vec_madd(vec_ctf(a0, 0), vd0, f00); f01 = vec_madd(vec_ctf(a1, 0), vd0, f01);
        f02 = vec_madd(vec_ctf(a2, 0), vd0, f02); f03 = vec_madd(vec_ctf(a3, 0), vd0, f03);
        f10 = vec_madd(vec_ctf(b0, 0), vd1, f10); f11 = vec_madd(vec_ctf(b1, 0), vd1, f11);
        f12 = vec_madd(vec_ctf(b2, 0), vd1, f12); f13 = vec_madd(vec_ctf(b3, 0), vd1, f13);
    }
    *s0 = 0.125f * hsum4(vec_add(vec_add(f00, f02), vec_add(f01, f03)));
    *s1 = 0.125f * hsum4(vec_add(vec_add(f10, f12), vec_add(f11, f13)));
}

// ---------------------------------------------------------------- IQ2_S
static void dot_iq2_s_nt2(const block_iq2_s* x, const block_q8_K* y0, const block_q8_K* y1, int nb, float* s0, float* s1) {
    static const uint8_t k_mask1[32] = {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,
                                        0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03};
    static const uint8_t k_mask2[16] = {0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80};
    const __vector int v0 = vec_splats((int32_t) 0);
    __vector float f00 = vf0(), f01 = vf0(), f02 = vf0(), f03 = vf0();
    __vector float f10 = vf0(), f11 = vf0(), f12 = vf0(), f13 = vf0();
    const __vector unsigned char mask0 = vec_xl(0, k_mask1), mask1 = vec_xl(16, k_mask1);
    const __vector signed char mask2 = (__vector signed char) vec_xl(0, k_mask2);
    for (int i = 0; i < nb; ++i) {
        const __vector float vxd = vec_splats(power_fp16_to_fp32(x[i].d));
        const __vector float vd0 = vec_mul(vxd, vec_splats(y0[i].d));
        const __vector float vd1 = vec_mul(vxd, vec_splats(y1[i].d));
        __vector signed int a0 = v0, a1 = v0, a2 = v0, a3 = v0;
        __vector signed int b0 = v0, b1 = v0, b2 = v0, b3 = v0;
        const uint8_t* q2 = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const uint16_t* signs = (const uint16_t*) (x[i].qs + kQK / 8);
        const uint8_t* sc = x[i].scales;
        const int8_t* q80 = y0[i].qs;
        const int8_t* q81 = y1[i].qs;
        for (int j = 0; j < kQK / 32; j += 2) {
            uint32_t qw0, qw1, qhw;
            memcpy(&qw0, q2, 4); memcpy(&qw1, q2 + 4, 4); q2 += 8;
            memcpy(&qhw, qh, 2); qh += 2;
            const uint8_t s0 = (uint8_t) qw0, s1 = (uint8_t) (qw0 >> 8), s2 = (uint8_t) (qw0 >> 16), s3 = (uint8_t) (qw0 >> 24);
            const uint8_t s4 = (uint8_t) qw1, s5 = (uint8_t) (qw1 >> 8), s6 = (uint8_t) (qw1 >> 16), s7 = (uint8_t) (qw1 >> 24);
            const uint8_t h0 = (uint8_t) qhw, h1 = (uint8_t) (qhw >> 8);
            __vector signed long long g0 = {*(const int64_t*) (iq2s_grid + (s0 | ((h0 << 8) & 0x300))), *(const int64_t*) (iq2s_grid + (s1 | ((h0 << 6) & 0x300)))};
            __vector signed long long g1 = {*(const int64_t*) (iq2s_grid + (s2 | ((h0 << 4) & 0x300))), *(const int64_t*) (iq2s_grid + (s3 | ((h0 << 2) & 0x300)))};
            __vector signed long long g2 = {*(const int64_t*) (iq2s_grid + (s4 | ((h1 << 8) & 0x300))), *(const int64_t*) (iq2s_grid + (s5 | ((h1 << 6) & 0x300)))};
            __vector signed long long g3 = {*(const int64_t*) (iq2s_grid + (s6 | ((h1 << 4) & 0x300))), *(const int64_t*) (iq2s_grid + (s7 | ((h1 << 2) & 0x300)))};
            const __vector signed char vs01 = (__vector signed char) vec_splats(*(const uint32_t*) &signs[0]);
            const __vector signed char vs23 = (__vector signed char) vec_splats(*(const uint32_t*) &signs[2]);
            signs += 4;
            __vector signed char sg0 = vec_perm(vs01, vs01, mask0), sg1 = vec_perm(vs01, vs01, mask1);
            __vector signed char sg2 = vec_perm(vs23, vs23, mask0), sg3 = vec_perm(vs23, vs23, mask1);
            sg0 = (__vector signed char) vec_cmpeq(vec_and(sg0, mask2), mask2);
            sg1 = (__vector signed char) vec_cmpeq(vec_and(sg1, mask2), mask2);
            sg2 = (__vector signed char) vec_cmpeq(vec_and(sg2, mask2), mask2);
            sg3 = (__vector signed char) vec_cmpeq(vec_and(sg3, mask2), mask2);
            __vector signed char w0 = vec_sub(vec_xor(sg0, (__vector signed char) g0), sg0);
            __vector signed char w1 = vec_sub(vec_xor(sg1, (__vector signed char) g1), sg1);
            __vector signed char w2 = vec_sub(vec_xor(sg2, (__vector signed char) g2), sg2);
            __vector signed char w3 = vec_sub(vec_xor(sg3, (__vector signed char) g3), sg3);
            const uint16_t ls0 = sc[0] & 0xf, ls1 = sc[0] >> 4, ls2 = sc[1] & 0xf, ls3 = sc[1] >> 4;
            sc += 2;
            const __vector signed short s0v = vec_splats((int16_t) (2 * ls0 + 1));
            const __vector signed short s1v = vec_splats((int16_t) (2 * ls1 + 1));
            const __vector signed short s2v = vec_splats((int16_t) (2 * ls2 + 1));
            const __vector signed short s3v = vec_splats((int16_t) (2 * ls3 + 1));
            {
                const __vector signed char q8y0 = vec_xl(0, q80), q8y1 = vec_xl(16, q80), q8y2 = vec_xl(32, q80), q8y3 = vec_xl(48, q80);
                q80 += 64;
                __vector signed short qv0 = vec_add(vec_mule(w0, q8y0), vec_mulo(w0, q8y0));
                __vector signed short qv1 = vec_add(vec_mule(w1, q8y1), vec_mulo(w1, q8y1));
                __vector signed short qv2 = vec_add(vec_mule(w2, q8y2), vec_mulo(w2, q8y2));
                __vector signed short qv3 = vec_add(vec_mule(w3, q8y3), vec_mulo(w3, q8y3));
                a0 = vec_msum(qv0, s0v, a0); a1 = vec_msum(qv1, s1v, a1); a2 = vec_msum(qv2, s2v, a2); a3 = vec_msum(qv3, s3v, a3);
            }
            {
                const __vector signed char q8y0 = vec_xl(0, q81), q8y1 = vec_xl(16, q81), q8y2 = vec_xl(32, q81), q8y3 = vec_xl(48, q81);
                q81 += 64;
                __vector signed short qv0 = vec_add(vec_mule(w0, q8y0), vec_mulo(w0, q8y0));
                __vector signed short qv1 = vec_add(vec_mule(w1, q8y1), vec_mulo(w1, q8y1));
                __vector signed short qv2 = vec_add(vec_mule(w2, q8y2), vec_mulo(w2, q8y2));
                __vector signed short qv3 = vec_add(vec_mule(w3, q8y3), vec_mulo(w3, q8y3));
                b0 = vec_msum(qv0, s0v, b0); b1 = vec_msum(qv1, s1v, b1); b2 = vec_msum(qv2, s2v, b2); b3 = vec_msum(qv3, s3v, b3);
            }
        }
        f00 = vec_madd(vec_ctf(a0, 0), vd0, f00); f01 = vec_madd(vec_ctf(a1, 0), vd0, f01);
        f02 = vec_madd(vec_ctf(a2, 0), vd0, f02); f03 = vec_madd(vec_ctf(a3, 0), vd0, f03);
        f10 = vec_madd(vec_ctf(b0, 0), vd1, f10); f11 = vec_madd(vec_ctf(b1, 0), vd1, f11);
        f12 = vec_madd(vec_ctf(b2, 0), vd1, f12); f13 = vec_madd(vec_ctf(b3, 0), vd1, f13);
    }
    *s0 = 0.125f * hsum4(vec_add(vec_add(f00, f02), vec_add(f01, f03)));
    *s1 = 0.125f * hsum4(vec_add(vec_add(f10, f12), vec_add(f11, f13)));
}

// ---------------------------------------------------------------- IQ3_XXS
static void dot_iq3_xxs_nt2(const block_iq3_xxs* x, const block_q8_K* y0, const block_q8_K* y1, int nb, float* s0, float* s1) {
    const uint64_t* signs64 = (const uint64_t*) keven_mask_q2xs;
    const __vector int v0 = vec_splats((int32_t) 0);
    __vector float f00 = vf0(), f01 = vf0(), f02 = vf0(), f03 = vf0();
    __vector float f10 = vf0(), f11 = vf0(), f12 = vf0(), f13 = vf0();
    for (int i = 0; i < nb; ++i) {
        const __vector float vxd = vec_splats(power_fp16_to_fp32(x[i].d));
        const __vector float vd0 = vec_mul(vxd, vec_splats(y0[i].d));
        const __vector float vd1 = vec_mul(vxd, vec_splats(y1[i].d));
        __vector signed int a0 = v0, a1 = v0, a2 = v0, a3 = v0;
        __vector signed int b0 = v0, b1 = v0, b2 = v0, b3 = v0;
        const uint8_t* q3 = x[i].qs;
        const uint32_t* signs = (const uint32_t*) (x[i].qs + kQK / 4);
        const int8_t* q80 = y0[i].qs;
        const int8_t* q81 = y1[i].qs;
        for (int j = 0; j < kQK / 32; j += 2) {
            uint32_t qb0, qb1, qb2, qb3;
            memcpy(&qb0, q3, 4); memcpy(&qb1, q3 + 4, 4); memcpy(&qb2, q3 + 8, 4); memcpy(&qb3, q3 + 12, 4);
            q3 += 16;
            __vector unsigned int g0 = {iq3xxs_grid[(uint8_t) qb0], iq3xxs_grid[(uint8_t) (qb0 >> 8)], iq3xxs_grid[(uint8_t) (qb0 >> 16)], iq3xxs_grid[(uint8_t) (qb0 >> 24)]};
            __vector unsigned int g1 = {iq3xxs_grid[(uint8_t) qb1], iq3xxs_grid[(uint8_t) (qb1 >> 8)], iq3xxs_grid[(uint8_t) (qb1 >> 16)], iq3xxs_grid[(uint8_t) (qb1 >> 24)]};
            __vector unsigned int g2 = {iq3xxs_grid[(uint8_t) qb2], iq3xxs_grid[(uint8_t) (qb2 >> 8)], iq3xxs_grid[(uint8_t) (qb2 >> 16)], iq3xxs_grid[(uint8_t) (qb2 >> 24)]};
            __vector unsigned int g3 = {iq3xxs_grid[(uint8_t) qb3], iq3xxs_grid[(uint8_t) (qb3 >> 8)], iq3xxs_grid[(uint8_t) (qb3 >> 16)], iq3xxs_grid[(uint8_t) (qb3 >> 24)]};
            __vector unsigned long long sg0 = {(uint64_t) signs64[(signs[0] >> 0) & 127], (uint64_t) signs64[(signs[0] >> 7) & 127]};
            __vector unsigned long long sg1 = {(uint64_t) signs64[(signs[0] >> 14) & 127], (uint64_t) signs64[(signs[0] >> 21) & 127]};
            __vector unsigned long long sg2 = {(uint64_t) signs64[(signs[1] >> 0) & 127], (uint64_t) signs64[(signs[1] >> 7) & 127]};
            __vector unsigned long long sg3 = {(uint64_t) signs64[(signs[1] >> 14) & 127], (uint64_t) signs64[(signs[1] >> 21) & 127]};
            __vector signed char w0 = vec_sub(vec_xor((__vector signed char) sg0, (__vector signed char) g0), (__vector signed char) sg0);
            __vector signed char w1 = vec_sub(vec_xor((__vector signed char) sg1, (__vector signed char) g1), (__vector signed char) sg1);
            __vector signed char w2 = vec_sub(vec_xor((__vector signed char) sg2, (__vector signed char) g2), (__vector signed char) sg2);
            __vector signed char w3 = vec_sub(vec_xor((__vector signed char) sg3, (__vector signed char) g3), (__vector signed char) sg3);
            const uint16_t ls0 = signs[0] >> 28, ls1 = signs[1] >> 28;
            signs += 2;
            const __vector signed short sc01 = (__vector signed short) vec_splats((uint16_t) (2 * ls0 + 1));
            const __vector signed short sc23 = (__vector signed short) vec_splats((uint16_t) (2 * ls1 + 1));
            {
                const __vector signed char q8y0 = vec_xl(0, q80), q8y1 = vec_xl(16, q80), q8y2 = vec_xl(32, q80), q8y3 = vec_xl(48, q80);
                q80 += 64;
                __vector signed short qv0 = vec_add(vec_mule(w0, q8y0), vec_mulo(w0, q8y0));
                __vector signed short qv1 = vec_add(vec_mule(w1, q8y1), vec_mulo(w1, q8y1));
                __vector signed short qv2 = vec_add(vec_mule(w2, q8y2), vec_mulo(w2, q8y2));
                __vector signed short qv3 = vec_add(vec_mule(w3, q8y3), vec_mulo(w3, q8y3));
                a0 = vec_msum(qv0, sc01, a0); a1 = vec_msum(qv1, sc01, a1); a2 = vec_msum(qv2, sc23, a2); a3 = vec_msum(qv3, sc23, a3);
            }
            {
                const __vector signed char q8y0 = vec_xl(0, q81), q8y1 = vec_xl(16, q81), q8y2 = vec_xl(32, q81), q8y3 = vec_xl(48, q81);
                q81 += 64;
                __vector signed short qv0 = vec_add(vec_mule(w0, q8y0), vec_mulo(w0, q8y0));
                __vector signed short qv1 = vec_add(vec_mule(w1, q8y1), vec_mulo(w1, q8y1));
                __vector signed short qv2 = vec_add(vec_mule(w2, q8y2), vec_mulo(w2, q8y2));
                __vector signed short qv3 = vec_add(vec_mule(w3, q8y3), vec_mulo(w3, q8y3));
                b0 = vec_msum(qv0, sc01, b0); b1 = vec_msum(qv1, sc01, b1); b2 = vec_msum(qv2, sc23, b2); b3 = vec_msum(qv3, sc23, b3);
            }
        }
        f00 = vec_madd(vec_ctf(a0, 0), vd0, f00); f01 = vec_madd(vec_ctf(a1, 0), vd0, f01);
        f02 = vec_madd(vec_ctf(a2, 0), vd0, f02); f03 = vec_madd(vec_ctf(a3, 0), vd0, f03);
        f10 = vec_madd(vec_ctf(b0, 0), vd1, f10); f11 = vec_madd(vec_ctf(b1, 0), vd1, f11);
        f12 = vec_madd(vec_ctf(b2, 0), vd1, f12); f13 = vec_madd(vec_ctf(b3, 0), vd1, f13);
    }
    *s0 = 0.25f * hsum4(vec_add(vec_add(f00, f02), vec_add(f01, f03)));
    *s1 = 0.25f * hsum4(vec_add(vec_add(f10, f12), vec_add(f11, f13)));
}

// ---------------------------------------------------------------- Q3_K
static void dot_q3_K_nt2(const block_q3_K* x, const block_q8_K* y0, const block_q8_K* y1, int nb, float* s0, float* s1) {
    const __vector signed char lowMask = vec_splats((signed char) 0x3);
    const __vector signed char lowMask1 = vec_splats((int8_t) 0xf);
    const __vector signed char lowMask2 = vec_splats((int8_t) 0x30);
    const __vector int v0 = vec_splats((int32_t) 0);
    const __vector signed char v1 = vec_splats((signed char) 0x1);
    const __vector unsigned char v2 = vec_splats((unsigned char) 0x2);
    const __vector unsigned char v3 = vec_splats((unsigned char) 0x3);
    const __vector unsigned char v4 = vec_splats((unsigned char) 0x4);
    const __vector unsigned char v6 = vec_splats((unsigned char) 0x6);
    const __vector signed char off = vec_splats((signed char) 0x20);
    __vector float f00 = vf0(), f01 = vf0(), f02 = vf0(), f03 = vf0();
    __vector float f10 = vf0(), f11 = vf0(), f12 = vf0(), f13 = vf0();
    for (int i = 0; i < nb; ++i) {
        const __vector float vxd = vec_splats(power_fp16_to_fp32(x[i].d));
        const __vector float vd0 = vec_mul(vxd, vec_splats(y0[i].d));
        const __vector float vd1 = vec_mul(vxd, vec_splats(y1[i].d));
        __vector signed char u0 = (__vector signed char) vec_xl_len(x[i].scales, 8);
        __vector signed char u1 = vec_and(u0, lowMask1);
        __vector signed char u2 = (__vector signed char) vec_xl_len(x[i].scales + 8, 4);
        __vector signed char u3 = (__vector signed char) vec_mergeh((__vector signed int) u2, (__vector signed int) vec_sr(u2, v2));
        __vector signed char u30 = vec_sl(vec_and(u3, lowMask), v4);
        __vector signed char u31 = vec_and(u3, lowMask2);
        u1 = vec_or(u1, u30);
        u2 = vec_or(vec_sr(u0, v4), u31);
        __vector signed char vscales = (__vector signed char) vec_mergeh((__vector signed long long) u1, (__vector signed long long) u2);
        __vector signed char qxhs0 = (__vector signed char) vec_xl(0, x[i].hmask);
        __vector signed char qxhs1 = (__vector signed char) vec_xl(16, x[i].hmask);
        vscales = vec_sub(vscales, off);
        __vector signed int a0 = v0, a1 = v0, a2 = v0, a3 = v0, a4 = v0, a5 = v0, a6 = v0, a7 = v0;
        __vector signed int b0 = v0, b1 = v0, b2 = v0, b3 = v0, b4 = v0, b5 = v0, b6 = v0, b7 = v0;
        const uint8_t* q3 = x[i].qs;
        const int8_t* q80 = y0[i].qs;
        const int8_t* q81 = y1[i].qs;
        for (int j = 0; j < kQK / 128; ++j) {
            __vector signed char qxs0 = (__vector signed char) vec_xl(0, q3), qxs1 = (__vector signed char) vec_xl(16, q3);
            q3 += 32;
            __vector signed char qxs00 = vec_and(qxs0, lowMask), qxs01 = vec_and(vec_sr(qxs0, v2), lowMask);
            __vector signed char qxs02 = vec_and(vec_sr(qxs0, v4), lowMask), qxs03 = vec_and(vec_sr(qxs0, v6), lowMask);
            __vector signed char qxs10 = vec_and(qxs1, lowMask), qxs11 = vec_and(vec_sr(qxs1, v2), lowMask);
            __vector signed char qxs12 = vec_and(vec_sr(qxs1, v4), lowMask), qxs13 = vec_and(vec_sr(qxs1, v6), lowMask);
            __vector signed char qxh00 = vec_sl(vec_andc(v1, qxhs0), v2), qxh01 = vec_sl(vec_andc(v1, vec_sr(qxhs0, (__vector unsigned char) v1)), v2);
            __vector signed char qxh02 = vec_sl(vec_andc(v1, vec_sr(qxhs0, v2)), v2), qxh03 = vec_sl(vec_andc(v1, vec_sr(qxhs0, v3)), v2);
            __vector signed char qxh10 = vec_sl(vec_andc(v1, qxhs1), v2), qxh11 = vec_sl(vec_andc(v1, vec_sr(qxhs1, (__vector unsigned char) v1)), v2);
            __vector signed char qxh12 = vec_sl(vec_andc(v1, vec_sr(qxhs1, v2)), v2), qxh13 = vec_sl(vec_andc(v1, vec_sr(qxhs1, v3)), v2);
            qxhs0 = vec_sr(qxhs0, v4); qxhs1 = vec_sr(qxhs1, v4);
            __vector signed char w00 = vec_sub(qxs00, qxh00), w01 = vec_sub(qxs01, qxh01);
            __vector signed char w02 = vec_sub(qxs02, qxh02), w03 = vec_sub(qxs03, qxh03);
            __vector signed char w10 = vec_sub(qxs10, qxh10), w11 = vec_sub(qxs11, qxh11);
            __vector signed char w12 = vec_sub(qxs12, qxh12), w13 = vec_sub(qxs13, qxh13);
            __vector signed short vh = vec_unpackh(vscales);
            __vector signed short vs0 = vec_splat(vh, 0), vs1 = vec_splat(vh, 1), vs2 = vec_splat(vh, 2), vs3 = vec_splat(vh, 3);
            __vector signed short vs4 = vec_splat(vh, 4), vs5 = vec_splat(vh, 5), vs6 = vec_splat(vh, 6), vs7 = vec_splat(vh, 7);
            vscales = vec_sld(vscales, vscales, 8);
            {
                __vector signed char q8y00 = vec_xl(0, q80), q8y10 = vec_xl(16, q80), q8y01 = vec_xl(32, q80), q8y11 = vec_xl(48, q80);
                __vector signed char q8y02 = vec_xl(64, q80), q8y12 = vec_xl(80, q80), q8y03 = vec_xl(96, q80), q8y13 = vec_xl(112, q80);
                q80 += 128;
                __vector signed short qv00 = vec_add(vec_mule(w00, q8y00), vec_mulo(w00, q8y00));
                __vector signed short qv01 = vec_add(vec_mule(w01, q8y01), vec_mulo(w01, q8y01));
                __vector signed short qv02 = vec_add(vec_mule(w02, q8y02), vec_mulo(w02, q8y02));
                __vector signed short qv03 = vec_add(vec_mule(w03, q8y03), vec_mulo(w03, q8y03));
                __vector signed short qv10 = vec_add(vec_mule(w10, q8y10), vec_mulo(w10, q8y10));
                __vector signed short qv11 = vec_add(vec_mule(w11, q8y11), vec_mulo(w11, q8y11));
                __vector signed short qv12 = vec_add(vec_mule(w12, q8y12), vec_mulo(w12, q8y12));
                __vector signed short qv13 = vec_add(vec_mule(w13, q8y13), vec_mulo(w13, q8y13));
                a0 = vec_msum(qv00, vs0, a0); a1 = vec_msum(qv01, vs2, a1); a2 = vec_msum(qv02, vs4, a2); a3 = vec_msum(qv03, vs6, a3);
                a4 = vec_msum(qv10, vs1, a4); a5 = vec_msum(qv11, vs3, a5); a6 = vec_msum(qv12, vs5, a6); a7 = vec_msum(qv13, vs7, a7);
            }
            {
                __vector signed char q8y00 = vec_xl(0, q81), q8y10 = vec_xl(16, q81), q8y01 = vec_xl(32, q81), q8y11 = vec_xl(48, q81);
                __vector signed char q8y02 = vec_xl(64, q81), q8y12 = vec_xl(80, q81), q8y03 = vec_xl(96, q81), q8y13 = vec_xl(112, q81);
                q81 += 128;
                __vector signed short qv00 = vec_add(vec_mule(w00, q8y00), vec_mulo(w00, q8y00));
                __vector signed short qv01 = vec_add(vec_mule(w01, q8y01), vec_mulo(w01, q8y01));
                __vector signed short qv02 = vec_add(vec_mule(w02, q8y02), vec_mulo(w02, q8y02));
                __vector signed short qv03 = vec_add(vec_mule(w03, q8y03), vec_mulo(w03, q8y03));
                __vector signed short qv10 = vec_add(vec_mule(w10, q8y10), vec_mulo(w10, q8y10));
                __vector signed short qv11 = vec_add(vec_mule(w11, q8y11), vec_mulo(w11, q8y11));
                __vector signed short qv12 = vec_add(vec_mule(w12, q8y12), vec_mulo(w12, q8y12));
                __vector signed short qv13 = vec_add(vec_mule(w13, q8y13), vec_mulo(w13, q8y13));
                b0 = vec_msum(qv00, vs0, b0); b1 = vec_msum(qv01, vs2, b1); b2 = vec_msum(qv02, vs4, b2); b3 = vec_msum(qv03, vs6, b3);
                b4 = vec_msum(qv10, vs1, b4); b5 = vec_msum(qv11, vs3, b5); b6 = vec_msum(qv12, vs5, b6); b7 = vec_msum(qv13, vs7, b7);
            }
        }
        a0 = vec_add(a0, a4); a1 = vec_add(a1, a5); a2 = vec_add(a2, a6); a3 = vec_add(a3, a7);
        b0 = vec_add(b0, b4); b1 = vec_add(b1, b5); b2 = vec_add(b2, b6); b3 = vec_add(b3, b7);
        f00 = vec_madd(vec_ctf(a0, 0), vd0, f00); f01 = vec_madd(vec_ctf(a1, 0), vd0, f01);
        f02 = vec_madd(vec_ctf(a2, 0), vd0, f02); f03 = vec_madd(vec_ctf(a3, 0), vd0, f03);
        f10 = vec_madd(vec_ctf(b0, 0), vd1, f10); f11 = vec_madd(vec_ctf(b1, 0), vd1, f11);
        f12 = vec_madd(vec_ctf(b2, 0), vd1, f12); f13 = vec_madd(vec_ctf(b3, 0), vd1, f13);
    }
    *s0 = hsum4(vec_add(vec_add(f00, f02), vec_add(f01, f03)));
    *s1 = hsum4(vec_add(vec_add(f10, f12), vec_add(f11, f13)));
}


static void dot_iq3_s_nt2(const block_iq3_s* x, const block_q8_K* y0, const block_q8_K* y1, int nb, float* s0, float* s1) {
    static const uint8_t k_mask1[32] = {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,
                                        0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03};
    static const uint8_t k_mask2[16] = {0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80};
    const __vector int v0 = vec_splats((int32_t) 0);
    __vector float f00 = vf0(), f01 = vf0(), f02 = vf0(), f03 = vf0();
    __vector float f10 = vf0(), f11 = vf0(), f12 = vf0(), f13 = vf0();
    const __vector unsigned char mask0 = vec_xl(0, k_mask1), mask1 = vec_xl(16, k_mask1);
    const __vector signed char mask2 = (__vector signed char) vec_xl(0, k_mask2);
    for (int i = 0; i < nb; ++i) {
        const __vector float vxd = vec_splats(power_fp16_to_fp32(x[i].d));
        const __vector float vd0 = vec_mul(vxd, vec_splats(y0[i].d));
        const __vector float vd1 = vec_mul(vxd, vec_splats(y1[i].d));
        __vector signed int a0 = v0, a1 = v0, a2 = v0, a3 = v0;
        __vector signed int b0 = v0, b1 = v0, b2 = v0, b3 = v0;
        const uint8_t* q3 = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const uint16_t* signs = (const uint16_t*) x[i].signs;
        const uint8_t* sc = x[i].scales;
        const int8_t* q80 = y0[i].qs;
        const int8_t* q81 = y1[i].qs;
        for (int j = 0; j < kQK / 32; j += 2) {
            uint32_t v0, v1, v2, v3, qhw;
            memcpy(&v0, q3, 4); memcpy(&v1, q3 + 4, 4); memcpy(&v2, q3 + 8, 4); memcpy(&v3, q3 + 12, 4);
            q3 += 16;
            memcpy(&qhw, qh, 2); qh += 2;
            const uint8_t h0 = (uint8_t) qhw, h1 = (uint8_t) (qhw >> 8);
            const uint8_t s0 = (uint8_t) v0, s1 = (uint8_t) (v0 >> 8), s2 = (uint8_t) (v0 >> 16), s3 = (uint8_t) (v0 >> 24);
            const uint8_t s4 = (uint8_t) v1, s5 = (uint8_t) (v1 >> 8), s6 = (uint8_t) (v1 >> 16), s7 = (uint8_t) (v1 >> 24);
            const uint8_t s8 = (uint8_t) v2, s9 = (uint8_t) (v2 >> 8), s10 = (uint8_t) (v2 >> 16), s11 = (uint8_t) (v2 >> 24);
            const uint8_t s12 = (uint8_t) v3, s13 = (uint8_t) (v3 >> 8), s14 = (uint8_t) (v3 >> 16), s15 = (uint8_t) (v3 >> 24);
            __vector unsigned int g0 = {iq3s_grid[s0 | ((h0 << 8) & 256)], iq3s_grid[s1 | ((h0 << 7) & 256)],
                                        iq3s_grid[s2 | ((h0 << 6) & 256)], iq3s_grid[s3 | ((h0 << 5) & 256)]};
            __vector unsigned int g1 = {iq3s_grid[s4 | ((h0 << 4) & 256)], iq3s_grid[s5 | ((h0 << 3) & 256)],
                                        iq3s_grid[s6 | ((h0 << 2) & 256)], iq3s_grid[s7 | ((h0 << 1) & 256)]};
            __vector unsigned int g2 = {iq3s_grid[s8 | ((h1 << 8) & 256)], iq3s_grid[s9 | ((h1 << 7) & 256)],
                                        iq3s_grid[s10 | ((h1 << 6) & 256)], iq3s_grid[s11 | ((h1 << 5) & 256)]};
            __vector unsigned int g3 = {iq3s_grid[s12 | ((h1 << 4) & 256)], iq3s_grid[s13 | ((h1 << 3) & 256)],
                                        iq3s_grid[s14 | ((h1 << 2) & 256)], iq3s_grid[s15 | ((h1 << 1) & 256)]};
            const __vector signed char vs01 = (__vector signed char) vec_splats(*(const uint32_t*) &signs[0]);
            const __vector signed char vs23 = (__vector signed char) vec_splats(*(const uint32_t*) &signs[2]);
            signs += 4;
            __vector signed char sg0 = vec_perm(vs01, vs01, mask0), sg1 = vec_perm(vs01, vs01, mask1);
            __vector signed char sg2 = vec_perm(vs23, vs23, mask0), sg3 = vec_perm(vs23, vs23, mask1);
            sg0 = (__vector signed char) vec_cmpeq(vec_and(sg0, mask2), mask2);
            sg1 = (__vector signed char) vec_cmpeq(vec_and(sg1, mask2), mask2);
            sg2 = (__vector signed char) vec_cmpeq(vec_and(sg2, mask2), mask2);
            sg3 = (__vector signed char) vec_cmpeq(vec_and(sg3, mask2), mask2);
            __vector signed char w0 = vec_sub(vec_xor(sg0, (__vector signed char) g0), sg0);
            __vector signed char w1 = vec_sub(vec_xor(sg1, (__vector signed char) g1), sg1);
            __vector signed char w2 = vec_sub(vec_xor(sg2, (__vector signed char) g2), sg2);
            __vector signed char w3 = vec_sub(vec_xor(sg3, (__vector signed char) g3), sg3);
            const uint16_t ls0 = sc[0] & 0xf, ls1 = sc[0] >> 4;
            sc++;
            const __vector signed short sc01 = (__vector signed short) vec_splats((uint16_t) (2 * ls0 + 1));
            const __vector signed short sc23 = (__vector signed short) vec_splats((uint16_t) (2 * ls1 + 1));
            {
                const __vector signed char q8y0 = vec_xl(0, q80), q8y1 = vec_xl(16, q80), q8y2 = vec_xl(32, q80), q8y3 = vec_xl(48, q80);
                q80 += 64;
                __vector signed short qv0 = vec_add(vec_mule(w0, q8y0), vec_mulo(w0, q8y0));
                __vector signed short qv1 = vec_add(vec_mule(w1, q8y1), vec_mulo(w1, q8y1));
                __vector signed short qv2 = vec_add(vec_mule(w2, q8y2), vec_mulo(w2, q8y2));
                __vector signed short qv3 = vec_add(vec_mule(w3, q8y3), vec_mulo(w3, q8y3));
                a0 = vec_msum(qv0, sc01, a0); a1 = vec_msum(qv1, sc01, a1); a2 = vec_msum(qv2, sc23, a2); a3 = vec_msum(qv3, sc23, a3);
            }
            {
                const __vector signed char q8y0 = vec_xl(0, q81), q8y1 = vec_xl(16, q81), q8y2 = vec_xl(32, q81), q8y3 = vec_xl(48, q81);
                q81 += 64;
                __vector signed short qv0 = vec_add(vec_mule(w0, q8y0), vec_mulo(w0, q8y0));
                __vector signed short qv1 = vec_add(vec_mule(w1, q8y1), vec_mulo(w1, q8y1));
                __vector signed short qv2 = vec_add(vec_mule(w2, q8y2), vec_mulo(w2, q8y2));
                __vector signed short qv3 = vec_add(vec_mule(w3, q8y3), vec_mulo(w3, q8y3));
                b0 = vec_msum(qv0, sc01, b0); b1 = vec_msum(qv1, sc01, b1); b2 = vec_msum(qv2, sc23, b2); b3 = vec_msum(qv3, sc23, b3);
            }
        }
        f00 = vec_madd(vec_ctf(a0, 0), vd0, f00); f01 = vec_madd(vec_ctf(a1, 0), vd0, f01);
        f02 = vec_madd(vec_ctf(a2, 0), vd0, f02); f03 = vec_madd(vec_ctf(a3, 0), vd0, f03);
        f10 = vec_madd(vec_ctf(b0, 0), vd1, f10); f11 = vec_madd(vec_ctf(b1, 0), vd1, f11);
        f12 = vec_madd(vec_ctf(b2, 0), vd1, f12); f13 = vec_madd(vec_ctf(b3, 0), vd1, f13);
    }
    *s0 = hsum4(vec_add(vec_add(f00, f02), vec_add(f01, f03)));
    *s1 = hsum4(vec_add(vec_add(f10, f12), vec_add(f11, f13)));
}

// ---------------------------------------------------------------- single-token IQ rows (decode once, direct loads + sign masks)
static void dot_iq2_xxs_st(const void* vx, const void* vy, int n, float* s) {

    const block_iq2_xxs*   x = (const block_iq2_xxs*) vx;
    const block_q8_K*   y = (const block_q8_K*) vy;

    const int nb = n / 256;

    const __vector int v0 = vec_splats((int32_t)0);
    __vector float vsumf0 = vec_splats(0.0f);
    __vector float vsumf1 = vec_splats(0.0f);
    __vector float vsumf2 = vec_splats(0.0f);
    __vector float vsumf3 = vec_splats(0.0f);

    const uint64_t * signs64 = (const uint64_t *)keven_mask_q2xs;

    for (int i = 0; i < nb; ++i) {
        __vector float vxd = vec_splats(power_fp16_to_fp32(x[i].d));
        __vector float vyd = vec_splats(y[i].d);
        __vector float vd = vec_mul(vxd, vyd);

        __vector signed int vsumi0 = v0;
        __vector signed int vsumi1 = v0;
        __vector signed int vsumi2 = v0;
        __vector signed int vsumi3 = v0;

        const uint16_t *  q2 = x[i].qs;
        const int8_t  *   q8 = y[i].qs;

        for (int j = 0; j < 256/32; j += 2) {
            __builtin_prefetch(q2, 0, 1);
            __builtin_prefetch(q8, 0, 1);

            uint32_t w0, w1, w2, w3;
            memcpy(&w0, q2, 4); memcpy(&w1, q2 + 2, 4); memcpy(&w2, q2 + 4, 4); memcpy(&w3, q2 + 6, 4);
            q2 += 8;
            const uint8_t b0 = (uint8_t) w0, b1 = (uint8_t) (w0 >> 8), b2 = (uint8_t) (w0 >> 16), b3 = (uint8_t) (w0 >> 24);
            const uint8_t b8 = (uint8_t) w2, b9 = (uint8_t) (w2 >> 8), b10 = (uint8_t) (w2 >> 16), b11 = (uint8_t) (w2 >> 24);

            __vector signed long long aux64x2_0 = {*(const int64_t *)(iq2xxs_grid + b0), *(const int64_t *)(iq2xxs_grid + b1)};
            __vector signed long long aux64x2_1 = {*(const int64_t *)(iq2xxs_grid + b2), *(const int64_t *)(iq2xxs_grid + b3)};
            __vector signed long long aux64x2_2 = {*(const int64_t *)(iq2xxs_grid + b8), *(const int64_t *)(iq2xxs_grid + b9)};
            __vector signed long long aux64x2_3 = {*(const int64_t *)(iq2xxs_grid + b10), *(const int64_t *)(iq2xxs_grid + b11)};

            __vector signed long long vsigns0 = {*(const int64_t *)(signs64 + ((w1 >>  0) & 127)), *(const int64_t *)(signs64 + ((w1 >>  7) & 127))};
            __vector signed long long vsigns1 = {*(const int64_t *)(signs64 + ((w1 >> 14) & 127)), *(const int64_t *)(signs64 + ((w1 >> 21) & 127))};
            __vector signed long long vsigns2 = {*(const int64_t *)(signs64 + ((w3 >>  0) & 127)), *(const int64_t *)(signs64 + ((w3 >>  7) & 127))};
            __vector signed long long vsigns3 = {*(const int64_t *)(signs64 + ((w3 >> 14) & 127)), *(const int64_t *)(signs64 + ((w3 >> 21) & 127))};

            __vector signed char q2x0 = vec_sub(vec_xor((__vector signed char)vsigns0, (__vector signed char)aux64x2_0), (__vector signed char)vsigns0);
            __vector signed char q2x1 = vec_sub(vec_xor((__vector signed char)vsigns1, (__vector signed char)aux64x2_1), (__vector signed char)vsigns1);
            __vector signed char q2x2 = vec_sub(vec_xor((__vector signed char)vsigns2, (__vector signed char)aux64x2_2), (__vector signed char)vsigns2);
            __vector signed char q2x3 = vec_sub(vec_xor((__vector signed char)vsigns3, (__vector signed char)aux64x2_3), (__vector signed char)vsigns3);

            __vector signed char q8y0 = vec_xl( 0, q8);
            __vector signed char q8y1 = vec_xl(16, q8);
            __vector signed char q8y2 = vec_xl(32, q8);
            __vector signed char q8y3 = vec_xl(48, q8);
            q8 += 64;

            __vector signed short qv0 = vec_add(vec_mule(q2x0, q8y0), vec_mulo(q2x0, q8y0));
            __vector signed short qv1 = vec_add(vec_mule(q2x1, q8y1), vec_mulo(q2x1, q8y1));
            __vector signed short qv2 = vec_add(vec_mule(q2x2, q8y2), vec_mulo(q2x2, q8y2));
            __vector signed short qv3 = vec_add(vec_mule(q2x3, q8y3), vec_mulo(q2x3, q8y3));

            const uint16_t ls0 = w1 >> 28;
            const uint16_t ls1 = w3 >> 28;

            __vector signed short vscales01 = vec_splats((int16_t)(2*ls0+1));
            __vector signed short vscales23 = vec_splats((int16_t)(2*ls1+1));

            vsumi0 = vec_msum(qv0, vscales01, vsumi0);
            vsumi1 = vec_msum(qv1, vscales01, vsumi1);
            vsumi2 = vec_msum(qv2, vscales23, vsumi2);
            vsumi3 = vec_msum(qv3, vscales23, vsumi3);
        }

        vsumf0 = vec_madd(vec_ctf(vsumi0, 0), vd, vsumf0);
        vsumf1 = vec_madd(vec_ctf(vsumi1, 0), vd, vsumf1);
        vsumf2 = vec_madd(vec_ctf(vsumi2, 0), vd, vsumf2);
        vsumf3 = vec_madd(vec_ctf(vsumi3, 0), vd, vsumf3);
    }

    vsumf0 = vec_add(vsumf0, vsumf2);
    vsumf1 = vec_add(vsumf1, vsumf3);

    vsumf0 = vec_add(vsumf0, vsumf1);

    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 4));
    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 8));

    *s = 0.125f * vec_extract(vsumf0, 0);

}

static void dot_iq2_xs_st(const void* vx, const void* vy, int n, float* s) {

    const block_iq2_xs*   x = (const block_iq2_xs*) vx;
    const block_q8_K*   y = (const block_q8_K*) vy;

    const int nb = n / 256;

    const __vector int v0 = vec_splats((int32_t)0);
    __vector float vsumf0 = vec_splats(0.0f);
    __vector float vsumf1 = vec_splats(0.0f);
    __vector float vsumf2 = vec_splats(0.0f);
    __vector float vsumf3 = vec_splats(0.0f);

    const uint64_t * signs64 = (const uint64_t *)keven_mask_q2xs;

    for (int i = 0; i < nb; ++i) {
        __vector float vxd = vec_splats(power_fp16_to_fp32(x[i].d));
        __vector float vyd = vec_splats(y[i].d);
        __vector float vd = vec_mul(vxd, vyd);

        __vector signed int vsumi0 = v0;
        __vector signed int vsumi1 = v0;
        __vector signed int vsumi2 = v0;
        __vector signed int vsumi3 = v0;

        const uint16_t *  q2 = x[i].qs;
        const uint8_t  *  sc = x[i].scales;
        const int8_t  *   q8 = y[i].qs;

        for (int j = 0; j < 256/64; ++j) {
            __builtin_prefetch(q2, 0, 1);
            __builtin_prefetch(q8, 0, 1);

            uint32_t g0, g1, g2, g3;
            memcpy(&g0, q2, 4); memcpy(&g1, q2 + 2, 4); memcpy(&g2, q2 + 4, 4); memcpy(&g3, q2 + 6, 4);
            q2 += 8;
            const uint16_t p0 = (uint16_t) g0, p1 = (uint16_t) (g0 >> 16), p2 = (uint16_t) g1, p3 = (uint16_t) (g1 >> 16);
            const uint16_t p4 = (uint16_t) g2, p5 = (uint16_t) (g2 >> 16), p6 = (uint16_t) g3, p7 = (uint16_t) (g3 >> 16);
            __vector signed long long aux64x2_0 = {*(const int64_t *)(iq2xs_grid + (p0 & 511)), *(const int64_t *)(iq2xs_grid + (p1 & 511))};
            __vector signed long long aux64x2_1 = {*(const int64_t *)(iq2xs_grid + (p2 & 511)), *(const int64_t *)(iq2xs_grid + (p3 & 511))};
            __vector signed long long aux64x2_2 = {*(const int64_t *)(iq2xs_grid + (p4 & 511)), *(const int64_t *)(iq2xs_grid + (p5 & 511))};
            __vector signed long long aux64x2_3 = {*(const int64_t *)(iq2xs_grid + (p6 & 511)), *(const int64_t *)(iq2xs_grid + (p7 & 511))};

            __vector signed long long vsigns0 = {*(const int64_t *)(signs64 + (p0 >> 9)), *(const int64_t *)(signs64 + (p1 >> 9))};
            __vector signed long long vsigns1 = {*(const int64_t *)(signs64 + (p2 >> 9)), *(const int64_t *)(signs64 + (p3 >> 9))};
            __vector signed long long vsigns2 = {*(const int64_t *)(signs64 + (p4 >> 9)), *(const int64_t *)(signs64 + (p5 >> 9))};
            __vector signed long long vsigns3 = {*(const int64_t *)(signs64 + (p6 >> 9)), *(const int64_t *)(signs64 + (p7 >> 9))};

            __vector signed char q2x0 = vec_sub(vec_xor((__vector signed char)vsigns0, (__vector signed char)aux64x2_0), (__vector signed char)vsigns0);
            __vector signed char q2x1 = vec_sub(vec_xor((__vector signed char)vsigns1, (__vector signed char)aux64x2_1), (__vector signed char)vsigns1);
            __vector signed char q2x2 = vec_sub(vec_xor((__vector signed char)vsigns2, (__vector signed char)aux64x2_2), (__vector signed char)vsigns2);
            __vector signed char q2x3 = vec_sub(vec_xor((__vector signed char)vsigns3, (__vector signed char)aux64x2_3), (__vector signed char)vsigns3);

            __vector signed char q8y0 = vec_xl( 0, q8);
            __vector signed char q8y1 = vec_xl(16, q8);
            __vector signed char q8y2 = vec_xl(32, q8);
            __vector signed char q8y3 = vec_xl(48, q8);
            q8 += 64;

            __vector signed short qv0 = vec_add(vec_mule(q2x0, q8y0), vec_mulo(q2x0, q8y0));
            __vector signed short qv1 = vec_add(vec_mule(q2x1, q8y1), vec_mulo(q2x1, q8y1));
            __vector signed short qv2 = vec_add(vec_mule(q2x2, q8y2), vec_mulo(q2x2, q8y2));
            __vector signed short qv3 = vec_add(vec_mule(q2x3, q8y3), vec_mulo(q2x3, q8y3));

            const uint16_t ls0 = (uint16_t)(sc[0] & 0xf);
            const uint16_t ls1 = (uint16_t)(sc[0] >>  4);
            const uint16_t ls2 = (uint16_t)(sc[1] & 0xf);
            const uint16_t ls3 = (uint16_t)(sc[1] >>  4);
            sc += 2;

            __vector signed short vscales0 = vec_splats((int16_t)(2*ls0+1));
            __vector signed short vscales1 = vec_splats((int16_t)(2*ls1+1));
            __vector signed short vscales2 = vec_splats((int16_t)(2*ls2+1));
            __vector signed short vscales3 = vec_splats((int16_t)(2*ls3+1));

            vsumi0 = vec_msum(qv0, vscales0, vsumi0);
            vsumi1 = vec_msum(qv1, vscales1, vsumi1);
            vsumi2 = vec_msum(qv2, vscales2, vsumi2);
            vsumi3 = vec_msum(qv3, vscales3, vsumi3);
        }

        vsumf0 = vec_madd(vec_ctf(vsumi0, 0), vd, vsumf0);
        vsumf1 = vec_madd(vec_ctf(vsumi1, 0), vd, vsumf1);
        vsumf2 = vec_madd(vec_ctf(vsumi2, 0), vd, vsumf2);
        vsumf3 = vec_madd(vec_ctf(vsumi3, 0), vd, vsumf3);
    }

    vsumf0 = vec_add(vsumf0, vsumf2);
    vsumf1 = vec_add(vsumf1, vsumf3);

    vsumf0 = vec_add(vsumf0, vsumf1);

    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 4));
    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 8));

    *s = 0.125f * vec_extract(vsumf0, 0);

}

static void dot_iq3_xxs_st(const void* vx, const void* vy, int n, float* s) {

    const block_iq3_xxs*   x = (const block_iq3_xxs*) vx;
    const block_q8_K*   y = (const block_q8_K*) vy;

    const int nb = n / 256;

    const uint64_t * signs64 = (const uint64_t *)keven_mask_q2xs;

    const __vector int v0 = vec_splats((int32_t)0);

    __vector float vsumf0 = vec_splats(0.0f);
    __vector float vsumf1 = vec_splats(0.0f);
    __vector float vsumf2 = vec_splats(0.0f);
    __vector float vsumf3 = vec_splats(0.0f);

    for (int i = 0; i < nb; ++i) {
        __vector float vxd = vec_splats(power_fp16_to_fp32(x[i].d));
        __vector float vyd = vec_splats(y[i].d);
        __vector float vd = vec_mul(vxd, vyd);

        __vector signed int vsumi0 = v0;
        __vector signed int vsumi1 = v0;
        __vector signed int vsumi2 = v0;
        __vector signed int vsumi3 = v0;

        const uint8_t *  q3 = x[i].qs;
        const uint32_t *  signs = (const uint32_t *)(x[i].qs + 256/4);
        const int8_t  *  q8 = y[i].qs;

#pragma GCC unroll 1
        for (int j = 0; j < 256/32; j += 2) {
            __builtin_prefetch(q3, 0, 1);
            __builtin_prefetch(q8, 0, 1);

            uint32_t v0, v1, v2, v3;
            memcpy(&v0, q3, 4); memcpy(&v1, q3 + 4, 4); memcpy(&v2, q3 + 8, 4); memcpy(&v3, q3 + 12, 4);
            q3 += 16;
            __vector unsigned int aux32x4_0 = {iq3xxs_grid[(uint8_t) v0], iq3xxs_grid[(uint8_t) (v0 >> 8)], iq3xxs_grid[(uint8_t) (v0 >> 16)], iq3xxs_grid[(uint8_t) (v0 >> 24)]};
            __vector unsigned int aux32x4_1 = {iq3xxs_grid[(uint8_t) v1], iq3xxs_grid[(uint8_t) (v1 >> 8)], iq3xxs_grid[(uint8_t) (v1 >> 16)], iq3xxs_grid[(uint8_t) (v1 >> 24)]};
            __vector unsigned int aux32x4_2 = {iq3xxs_grid[(uint8_t) v2], iq3xxs_grid[(uint8_t) (v2 >> 8)], iq3xxs_grid[(uint8_t) (v2 >> 16)], iq3xxs_grid[(uint8_t) (v2 >> 24)]};
            __vector unsigned int aux32x4_3 = {iq3xxs_grid[(uint8_t) v3], iq3xxs_grid[(uint8_t) (v3 >> 8)], iq3xxs_grid[(uint8_t) (v3 >> 16)], iq3xxs_grid[(uint8_t) (v3 >> 24)]};

            __vector unsigned long long aux64x2_0 = {(uint64_t)(signs64[(signs[0] >>  0) & 127]), (uint64_t)(signs64[(signs[0] >>  7) & 127])};
            __vector unsigned long long aux64x2_1 = {(uint64_t)(signs64[(signs[0] >> 14) & 127]), (uint64_t)(signs64[(signs[0] >> 21) & 127])};
            __vector unsigned long long aux64x2_2 = {(uint64_t)(signs64[(signs[1] >>  0) & 127]), (uint64_t)(signs64[(signs[1] >>  7) & 127])};
            __vector unsigned long long aux64x2_3 = {(uint64_t)(signs64[(signs[1] >> 14) & 127]), (uint64_t)(signs64[(signs[1] >> 21) & 127])};

            __vector signed char q3x0 = vec_sub(vec_xor((__vector signed char)aux64x2_0, (__vector signed char)aux32x4_0), (__vector signed char)aux64x2_0);
            __vector signed char q3x1 = vec_sub(vec_xor((__vector signed char)aux64x2_1, (__vector signed char)aux32x4_1), (__vector signed char)aux64x2_1);
            __vector signed char q3x2 = vec_sub(vec_xor((__vector signed char)aux64x2_2, (__vector signed char)aux32x4_2), (__vector signed char)aux64x2_2);
            __vector signed char q3x3 = vec_sub(vec_xor((__vector signed char)aux64x2_3, (__vector signed char)aux32x4_3), (__vector signed char)aux64x2_3);

            __vector signed char q8y0 = vec_xl( 0, q8);
            __vector signed char q8y1 = vec_xl(16, q8);
            __vector signed char q8y2 = vec_xl(32, q8);
            __vector signed char q8y3 = vec_xl(48, q8);
            q8 += 64;

            __vector signed short qv0 = vec_add(vec_mule(q3x0, q8y0), vec_mulo(q3x0, q8y0));
            __vector signed short qv1 = vec_add(vec_mule(q3x1, q8y1), vec_mulo(q3x1, q8y1));
            __vector signed short qv2 = vec_add(vec_mule(q3x2, q8y2), vec_mulo(q3x2, q8y2));
            __vector signed short qv3 = vec_add(vec_mule(q3x3, q8y3), vec_mulo(q3x3, q8y3));

            const uint16_t ls0 = (uint16_t)(signs[0] >> 28);
            const uint16_t ls1 = (uint16_t)(signs[1] >> 28);
            signs += 2;

            __vector signed short vscales01 = (__vector signed short)vec_splats((uint16_t)(2*ls0+1));
            __vector signed short vscales23 = (__vector signed short)vec_splats((uint16_t)(2*ls1+1));

            vsumi0 = vec_msum(qv0, vscales01, vsumi0);
            vsumi1 = vec_msum(qv1, vscales01, vsumi1);
            vsumi2 = vec_msum(qv2, vscales23, vsumi2);
            vsumi3 = vec_msum(qv3, vscales23, vsumi3);
        }

        vsumf0 = vec_madd(vec_ctf(vsumi0, 0), vd, vsumf0);
        vsumf1 = vec_madd(vec_ctf(vsumi1, 0), vd, vsumf1);
        vsumf2 = vec_madd(vec_ctf(vsumi2, 0), vd, vsumf2);
        vsumf3 = vec_madd(vec_ctf(vsumi3, 0), vd, vsumf3);
    }

    vsumf0 = vec_add(vsumf0, vsumf2);
    vsumf1 = vec_add(vsumf1, vsumf3);

    vsumf0 = vec_add(vsumf0, vsumf1);

    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 4));
    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 8));

    *s = 0.25f * vec_extract(vsumf0, 0);

}

static void dot_iq2_s_st(const void* vx, const void* vy, int n, float* s) {

    const block_iq2_s*   x = (const block_iq2_s*) vx;
    const block_q8_K*   y = (const block_q8_K*) vy;

    const int nb = n / 256;

    static const uint8_t k_mask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
    };

    static const uint8_t k_mask2[16] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,};

    const __vector int v0 = vec_splats((int32_t)0);

    __vector float vsumf0 = vec_splats(0.0f);
    __vector float vsumf1 = vec_splats(0.0f);
    __vector float vsumf2 = vec_splats(0.0f);
    __vector float vsumf3 = vec_splats(0.0f);

    const __vector unsigned char mask0 = vec_xl( 0, k_mask1);
    const __vector unsigned char mask1 = vec_xl(16, k_mask1);
    const __vector signed char mask2 = (__vector signed char)vec_xl( 0, k_mask2);

    for (int i = 0; i < nb; ++i) {
        __vector float vxd = vec_splats(power_fp16_to_fp32(x[i].d));
        __vector float vyd = vec_splats(y[i].d);
        __vector float vd = vec_mul(vxd, vyd);

        __vector signed int vsumi0 = v0;
        __vector signed int vsumi1 = v0;
        __vector signed int vsumi2 = v0;
        __vector signed int vsumi3 = v0;

        const uint8_t *   q2 = x[i].qs;
        const uint8_t *   qh = x[i].qh;
        const uint16_t *  signs = (const uint16_t *)(x[i].qs + 256/8);
        const uint8_t *   sc = x[i].scales;
        const int8_t  *   q8 = y[i].qs;

        for (int j = 0; j < 256/32; j += 2) {
            __builtin_prefetch(q2, 0, 1);
            __builtin_prefetch(q8, 0, 1);

            uint32_t qw0, qw1, qhw;
            memcpy(&qw0, q2, 4); memcpy(&qw1, q2 + 4, 4); q2 += 8;
            memcpy(&qhw, qh, 2); qh += 2;
            const uint8_t s0 = (uint8_t) qw0, s1 = (uint8_t) (qw0 >> 8), s2 = (uint8_t) (qw0 >> 16), s3 = (uint8_t) (qw0 >> 24);
            const uint8_t s4 = (uint8_t) qw1, s5 = (uint8_t) (qw1 >> 8), s6 = (uint8_t) (qw1 >> 16), s7 = (uint8_t) (qw1 >> 24);
            const uint8_t h0 = (uint8_t) qhw, h1 = (uint8_t) (qhw >> 8);
            __vector signed long long aux64x2_0 = {*(const int64_t *)(iq2s_grid + (s0 | ((h0 << 8) & 0x300))), *(const int64_t *)(iq2s_grid + (s1 | ((h0 << 6) & 0x300)))};
            __vector signed long long aux64x2_1 = {*(const int64_t *)(iq2s_grid + (s2 | ((h0 << 4) & 0x300))), *(const int64_t *)(iq2s_grid + (s3 | ((h0 << 2) & 0x300)))};
            __vector signed long long aux64x2_2 = {*(const int64_t *)(iq2s_grid + (s4 | ((h1 << 8) & 0x300))), *(const int64_t *)(iq2s_grid + (s5 | ((h1 << 6) & 0x300)))};
            __vector signed long long aux64x2_3 = {*(const int64_t *)(iq2s_grid + (s6 | ((h1 << 4) & 0x300))), *(const int64_t *)(iq2s_grid + (s7 | ((h1 << 2) & 0x300)))};

            __vector signed char vsigns01 = (__vector signed char)vec_splats(*(const uint32_t *)&signs[0]);
            __vector signed char vsigns23 = (__vector signed char)vec_splats(*(const uint32_t *)&signs[2]);
            signs += 4;

            __vector signed char vsigns0 = vec_perm(vsigns01, vsigns01, mask0);
            __vector signed char vsigns1 = vec_perm(vsigns01, vsigns01, mask1);
            __vector signed char vsigns2 = vec_perm(vsigns23, vsigns23, mask0);
            __vector signed char vsigns3 = vec_perm(vsigns23, vsigns23, mask1);

            vsigns0 = (__vector signed char)vec_cmpeq(vec_and(vsigns0, mask2), mask2);
            vsigns1 = (__vector signed char)vec_cmpeq(vec_and(vsigns1, mask2), mask2);
            vsigns2 = (__vector signed char)vec_cmpeq(vec_and(vsigns2, mask2), mask2);
            vsigns3 = (__vector signed char)vec_cmpeq(vec_and(vsigns3, mask2), mask2);

            __vector signed char q2x0 = vec_sub(vec_xor(vsigns0, (__vector signed char)aux64x2_0), vsigns0);
            __vector signed char q2x1 = vec_sub(vec_xor(vsigns1, (__vector signed char)aux64x2_1), vsigns1);
            __vector signed char q2x2 = vec_sub(vec_xor(vsigns2, (__vector signed char)aux64x2_2), vsigns2);
            __vector signed char q2x3 = vec_sub(vec_xor(vsigns3, (__vector signed char)aux64x2_3), vsigns3);

            __vector signed char q8y0 = vec_xl( 0, q8);
            __vector signed char q8y1 = vec_xl(16, q8);
            __vector signed char q8y2 = vec_xl(32, q8);
            __vector signed char q8y3 = vec_xl(48, q8);
            q8 += 64;

            __vector signed short qv0 = vec_add(vec_mule(q2x0, q8y0), vec_mulo(q2x0, q8y0));
            __vector signed short qv1 = vec_add(vec_mule(q2x1, q8y1), vec_mulo(q2x1, q8y1));
            __vector signed short qv2 = vec_add(vec_mule(q2x2, q8y2), vec_mulo(q2x2, q8y2));
            __vector signed short qv3 = vec_add(vec_mule(q2x3, q8y3), vec_mulo(q2x3, q8y3));

            const uint16_t ls0 = (uint16_t)(sc[0] & 0xf);
            const uint16_t ls1 = (uint16_t)(sc[0] >>  4);
            const uint16_t ls2 = (uint16_t)(sc[1] & 0xf);
            const uint16_t ls3 = (uint16_t)(sc[1] >>  4);
            sc += 2;

            __vector signed short vscales0 = vec_splats((int16_t)(2*ls0+1));
            __vector signed short vscales1 = vec_splats((int16_t)(2*ls1+1));
            __vector signed short vscales2 = vec_splats((int16_t)(2*ls2+1));
            __vector signed short vscales3 = vec_splats((int16_t)(2*ls3+1));

            vsumi0 = vec_msum(qv0, vscales0, vsumi0);
            vsumi1 = vec_msum(qv1, vscales1, vsumi1);
            vsumi2 = vec_msum(qv2, vscales2, vsumi2);
            vsumi3 = vec_msum(qv3, vscales3, vsumi3);
        }

        vsumf0 = vec_madd(vec_ctf(vsumi0, 0), vd, vsumf0);
        vsumf1 = vec_madd(vec_ctf(vsumi1, 0), vd, vsumf1);
        vsumf2 = vec_madd(vec_ctf(vsumi2, 0), vd, vsumf2);
        vsumf3 = vec_madd(vec_ctf(vsumi3, 0), vd, vsumf3);
    }

    vsumf0 = vec_add(vsumf0, vsumf2);
    vsumf1 = vec_add(vsumf1, vsumf3);

    vsumf0 = vec_add(vsumf0, vsumf1);

    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 4));
    vsumf0 = vec_add(vsumf0, vec_sld(vsumf0, vsumf0, 8));

    *s = 0.125f * vec_extract(vsumf0, 0);

}
}  // namespace

inline bool supported(int type) {
    return type == 11 || type == 16 || type == 17 || type == 18 || type == 21 || type == 22;
}

inline bool supported_st(int type) {
    return type == 16 || type == 17 || type == 18 || type == 22;
}

// rows [r0, r1) for one activation token, one matrix; out indexed by row
inline void rows_st(int type, const uint8_t* w, size_t rb, int n, const void* act, float* out, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        switch (type) {
            case 16: dot_iq2_xxs_st((const block_iq2_xxs*) row, (const block_q8_K*) act, n, &out[r]); break;
            case 17: dot_iq2_xs_st((const block_iq2_xs*) row, (const block_q8_K*) act, n, &out[r]); break;
            case 18: dot_iq3_xxs_st((const block_iq3_xxs*) row, (const block_q8_K*) act, n, &out[r]); break;
            case 22: dot_iq2_s_st((const block_iq2_s*) row, (const block_q8_K*) act, n, &out[r]); break;
            default: break;
        }
    }
}

// one matrix's rows [r0, r1) for two activation tokens at once; out0/out1 indexed as the single-token dots
inline void rows_nt2(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    (void) nt;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        switch (type) {
            case 16: dot_iq2_xxs_nt2((const block_iq2_xxs*) row, (const block_q8_K*) act[0], (const block_q8_K*) act[1], n / kQK, &out[0][r], &out[1][r]); break;
            case 17: dot_iq2_xs_nt2((const block_iq2_xs*) row, (const block_q8_K*) act[0], (const block_q8_K*) act[1], n / kQK, &out[0][r], &out[1][r]); break;
            case 18: dot_iq3_xxs_nt2((const block_iq3_xxs*) row, (const block_q8_K*) act[0], (const block_q8_K*) act[1], n / kQK, &out[0][r], &out[1][r]); break;
            case 21: dot_iq3_s_nt2((const block_iq3_s*) row, (const block_q8_K*) act[0], (const block_q8_K*) act[1], n / kQK, &out[0][r], &out[1][r]); break;
            case 22: dot_iq2_s_nt2((const block_iq2_s*) row, (const block_q8_K*) act[0], (const block_q8_K*) act[1], n / kQK, &out[0][r], &out[1][r]); break;
            case 11: dot_q3_K_nt2((const block_q3_K*) row, (const block_q8_K*) act[0], (const block_q8_K*) act[1], n / kQK, &out[0][r], &out[1][r]); break;
            default: break;
        }
    }
}

}  // namespace strata::ds4::gguf::ppc_nt
#endif
