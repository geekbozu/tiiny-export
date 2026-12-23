/* CPU MXFP4 overflow expert kernel (source packed MXFP4, lossless weights).
 *
 * Device build:
 *   gcc -O3 -march=armv9-a+sve2+i8mm+bf16 -shared -fPIC \
 *       -o liboverflow_mxfp4.so overflow_mxfp4.c
 *
 * Single-row (decode) tasks use the packed SDOT path; multi-row prefill tasks
 * use paired I8MM SMMLA with up to 16 rows per weight pass.
 */#define _GNU_SOURCE
#include <stdint.h>
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <string.h>
#include <sched.h>

#ifndef NW
#define NW 7
#endif
#define MX_CHUNK 16
#define MX_PAIRS 8
#define W1_ROWS 4096
#define W1_COLS 768
#define W1_PACK 1572864u
#define W2_PACK 1572864u
#define S1_OFF 3145728u
#define S2_OFF 3244032u
#define MX_REC_BYTES 3342336u
#define W1_ROW_PACK 384
#define W2_ROW_PACK 2048
#define W1_GROUPS 24
#define W2_GROUPS 128

static const int8_t fp4_lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};
static float e8m0_table[256];

typedef struct {
    const uint64_t *recs;
    const int32_t *row_ids;
    const int32_t *task_offsets;
    const float *latent;
    float *out;
    int ntasks;
    atomic_int next;
    atomic_int done;
} MxJob;
static MxJob mjob;
static atomic_int mgen = 0;
static atomic_int mready = 0;
static int8_t w_xi[NW + 1][MX_CHUNK * W1_COLS];
static int8_t w_ai[NW + 1][MX_CHUNK * W1_ROWS];
static float w_act[NW + 1][MX_CHUNK * W1_ROWS];
static float w_xs[NW + 1][MX_CHUNK];
static float w_as[NW + 1][MX_CHUNK];
static int8_t w_xib[NW + 1][MX_PAIRS * 96 * 16];
static int8_t w_aib[NW + 1][MX_PAIRS * 512 * 16];

static inline float e8m0_to_float(uint8_t e) {
    return e8m0_table[e];
}

static inline int32x4_t mx_group(const uint8_t *p, int8x16_t xe, int8x16_t xo, int8x16_t lut) {
    uint8x16_t v = vld1q_u8(p);
    int8x16_t wl = vqtbl1q_s8(lut, vandq_u8(v, vdupq_n_u8(0x0F)));
    int8x16_t wh = vqtbl1q_s8(lut, vshrq_n_u8(v, 4));
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl, xe), wh, xo);
}

static void run_mx_task_scalar(int tid, int task) {
    const int start = mjob.task_offsets[task];
    const int end = mjob.task_offsets[task + 1];
    const uint8_t *rec = (const uint8_t *)(uintptr_t)mjob.recs[task];
    const uint8_t *w1p = rec;
    const uint8_t *w2p = rec + W1_PACK;
    const uint8_t *s1p = rec + S1_OFF;
    const uint8_t *s2p = rec + S2_OFF;
    int8_t *xi = w_xi[tid];
    int8_t *ai = w_ai[tid];
    float *act = w_act[tid];
    float *xs = w_xs[tid];
    float *as = w_as[tid];
    const int8x16_t lut = vld1q_s8(fp4_lut);

    for (int a = start; a < end; a += MX_CHUNK) {
        int n = end - a;
        if (n > MX_CHUNK) n = MX_CHUNK;
        for (int m = 0; m < n; ++m) {
            const float *x = mjob.latent + (int64_t)mjob.row_ids[a + m] * W1_COLS;
            float xmax = 0.0f;
            for (int i = 0; i < W1_COLS; ++i) {
                float v = fabsf(x[i]);
                if (v > xmax) xmax = v;
            }
            float xscale = xmax > 1e-12f ? xmax / 127.0f : 1.0f;
            xs[m] = xscale;
            float inv = 1.0f / xscale;
            int8_t *xim = xi + (int64_t)m * W1_COLS;
            for (int i = 0; i < W1_COLS; ++i) {
                float v = rintf(x[i] * inv);
                if (v > 127.0f) v = 127.0f;
                if (v < -127.0f) v = -127.0f;
                xim[i] = (int8_t)v;
            }
        }
        float amax[MX_CHUNK];
        for (int m = 0; m < n; ++m) amax[m] = 0.0f;

        if (n == 1) {
            const int8_t *xi0 = xi;
            float xsum = 0.0f;
            for (int r = 0; r < W1_ROWS; r += 4) {
                const uint8_t *p0 = w1p + (int64_t)(r + 0) * W1_ROW_PACK;
                const uint8_t *p1 = w1p + (int64_t)(r + 1) * W1_ROW_PACK;
                const uint8_t *p2 = w1p + (int64_t)(r + 2) * W1_ROW_PACK;
                const uint8_t *p3 = w1p + (int64_t)(r + 3) * W1_ROW_PACK;
                const uint8_t *c0 = s1p + (int64_t)(r + 0) * W1_GROUPS;
                const uint8_t *c1 = s1p + (int64_t)(r + 1) * W1_GROUPS;
                const uint8_t *c2 = s1p + (int64_t)(r + 2) * W1_GROUPS;
                const uint8_t *c3 = s1p + (int64_t)(r + 3) * W1_GROUPS;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
                for (int g = 0; g < W1_GROUPS; ++g) {
                    int8x16x2_t xv = vld2q_s8(xi0 + g * 32);
                    int8x16_t xe = xv.val[0], xo = xv.val[1];
                    uint8x16_t v0 = vld1q_u8(p0 + g * 16);
                    int8x16_t w0l = vqtbl1q_s8(lut, vandq_u8(v0, vdupq_n_u8(0x0F)));
                    int8x16_t w0h = vqtbl1q_s8(lut, vshrq_n_u8(v0, 4));
                    int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, xe), w0h, xo);
                    a0 = vmlaq_n_f32(a0, vcvtq_f32_s32(d0), e8m0_to_float(c0[g]));
                    uint8x16_t v1 = vld1q_u8(p1 + g * 16);
                    int8x16_t w1l = vqtbl1q_s8(lut, vandq_u8(v1, vdupq_n_u8(0x0F)));
                    int8x16_t w1h = vqtbl1q_s8(lut, vshrq_n_u8(v1, 4));
                    int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, xe), w1h, xo);
                    a1 = vmlaq_n_f32(a1, vcvtq_f32_s32(d1), e8m0_to_float(c1[g]));
                    uint8x16_t v2 = vld1q_u8(p2 + g * 16);
                    int8x16_t w2l = vqtbl1q_s8(lut, vandq_u8(v2, vdupq_n_u8(0x0F)));
                    int8x16_t w2h = vqtbl1q_s8(lut, vshrq_n_u8(v2, 4));
                    int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, xe), w2h, xo);
                    a2 = vmlaq_n_f32(a2, vcvtq_f32_s32(d2), e8m0_to_float(c2[g]));
                    uint8x16_t v3 = vld1q_u8(p3 + g * 16);
                    int8x16_t w3l = vqtbl1q_s8(lut, vandq_u8(v3, vdupq_n_u8(0x0F)));
                    int8x16_t w3h = vqtbl1q_s8(lut, vshrq_n_u8(v3, 4));
                    int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, xe), w3h, xo);
                    a3 = vmlaq_n_f32(a3, vcvtq_f32_s32(d3), e8m0_to_float(c3[g]));
                }
                float vals[4] = {vaddvq_f32(a0) * 0.5f * xs[0], vaddvq_f32(a1) * 0.5f * xs[0],
                                 vaddvq_f32(a2) * 0.5f * xs[0], vaddvq_f32(a3) * 0.5f * xs[0]};
                for (int k = 0; k < 4; ++k) {
                    float c = 16.0f * tanhf(vals[k] / 16.0f);
                    float outv = c > 0.0f ? c * c : 0.0f;
                    act[r + k] = outv;
                    if (outv > amax[0]) amax[0] = outv;
                }
            }
            float ascale = amax[0] > 1e-12f ? amax[0] / 127.0f : 1.0f;
            as[0] = ascale;
            float inv = 1.0f / ascale;
            for (int i = 0; i < W1_ROWS; ++i) {
                float v = rintf(act[i] * inv);
                if (v > 127.0f) v = 127.0f;
                if (v < -127.0f) v = -127.0f;
                ai[i] = (int8_t)v;
            }
            for (int r = 0; r < 768; r += 4) {
                const uint8_t *p0 = w2p + (int64_t)(r + 0) * W2_ROW_PACK;
                const uint8_t *p1 = w2p + (int64_t)(r + 1) * W2_ROW_PACK;
                const uint8_t *p2 = w2p + (int64_t)(r + 2) * W2_ROW_PACK;
                const uint8_t *p3 = w2p + (int64_t)(r + 3) * W2_ROW_PACK;
                const uint8_t *c0 = s2p + (int64_t)(r + 0) * W2_GROUPS;
                const uint8_t *c1 = s2p + (int64_t)(r + 1) * W2_GROUPS;
                const uint8_t *c2 = s2p + (int64_t)(r + 2) * W2_GROUPS;
                const uint8_t *c3 = s2p + (int64_t)(r + 3) * W2_GROUPS;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
                for (int g = 0; g < W2_GROUPS; ++g) {
                    int8x16x2_t av = vld2q_s8(ai + g * 32);
                    int8x16_t ae = av.val[0], ao = av.val[1];
                    uint8x16_t v0 = vld1q_u8(p0 + g * 16);
                    int8x16_t w0l = vqtbl1q_s8(lut, vandq_u8(v0, vdupq_n_u8(0x0F)));
                    int8x16_t w0h = vqtbl1q_s8(lut, vshrq_n_u8(v0, 4));
                    int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, ae), w0h, ao);
                    a0 = vmlaq_n_f32(a0, vcvtq_f32_s32(d0), e8m0_to_float(c0[g]));
                    uint8x16_t v1 = vld1q_u8(p1 + g * 16);
                    int8x16_t w1l = vqtbl1q_s8(lut, vandq_u8(v1, vdupq_n_u8(0x0F)));
                    int8x16_t w1h = vqtbl1q_s8(lut, vshrq_n_u8(v1, 4));
                    int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, ae), w1h, ao);
                    a1 = vmlaq_n_f32(a1, vcvtq_f32_s32(d1), e8m0_to_float(c1[g]));
                    uint8x16_t v2 = vld1q_u8(p2 + g * 16);
                    int8x16_t w2l = vqtbl1q_s8(lut, vandq_u8(v2, vdupq_n_u8(0x0F)));
                    int8x16_t w2h = vqtbl1q_s8(lut, vshrq_n_u8(v2, 4));
                    int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, ae), w2h, ao);
                    a2 = vmlaq_n_f32(a2, vcvtq_f32_s32(d2), e8m0_to_float(c2[g]));
                    uint8x16_t v3 = vld1q_u8(p3 + g * 16);
                    int8x16_t w3l = vqtbl1q_s8(lut, vandq_u8(v3, vdupq_n_u8(0x0F)));
                    int8x16_t w3h = vqtbl1q_s8(lut, vshrq_n_u8(v3, 4));
                    int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, ae), w3h, ao);
                    a3 = vmlaq_n_f32(a3, vcvtq_f32_s32(d3), e8m0_to_float(c3[g]));
                }
                float asc = 0.5f * ascale;
                float *o = mjob.out + (int64_t)a * W1_COLS + r;
                o[0] = vaddvq_f32(a0) * asc; o[1] = vaddvq_f32(a1) * asc;
                o[2] = vaddvq_f32(a2) * asc; o[3] = vaddvq_f32(a3) * asc;
            }
            continue;
        }

        if (n == 4) {
            const int8_t *xi0 = xi;
            const int8_t *xi1 = xi + W1_COLS;
            const int8_t *xi2 = xi + 2 * W1_COLS;
            const int8_t *xi3 = xi + 3 * W1_COLS;
            for (int r = 0; r < W1_ROWS; r += 2) {
                const uint8_t *p0 = w1p + (int64_t)(r + 0) * W1_ROW_PACK;
                const uint8_t *p1 = w1p + (int64_t)(r + 1) * W1_ROW_PACK;
                const uint8_t *c0 = s1p + (int64_t)(r + 0) * W1_GROUPS;
                const uint8_t *c1 = s1p + (int64_t)(r + 1) * W1_GROUPS;
                float32x4_t a00 = vdupq_n_f32(0.0f), a01 = a00, a02 = a00, a03 = a00;
                float32x4_t a10 = a00, a11 = a00, a12 = a00, a13 = a00;
                for (int g = 0; g < W1_GROUPS; ++g) {
                    int8x16x2_t x0 = vld2q_s8(xi0 + g * 32);
                    int8x16x2_t x1 = vld2q_s8(xi1 + g * 32);
                    int8x16x2_t x2 = vld2q_s8(xi2 + g * 32);
                    int8x16x2_t x3 = vld2q_s8(xi3 + g * 32);
                    float sc0 = e8m0_to_float(c0[g]);
                    a00 = vmlaq_n_f32(a00, vcvtq_f32_s32(mx_group(p0 + g * 16, x0.val[0], x0.val[1], lut)), sc0);
                    a01 = vmlaq_n_f32(a01, vcvtq_f32_s32(mx_group(p0 + g * 16, x1.val[0], x1.val[1], lut)), sc0);
                    a02 = vmlaq_n_f32(a02, vcvtq_f32_s32(mx_group(p0 + g * 16, x2.val[0], x2.val[1], lut)), sc0);
                    a03 = vmlaq_n_f32(a03, vcvtq_f32_s32(mx_group(p0 + g * 16, x3.val[0], x3.val[1], lut)), sc0);
                    float sc1 = e8m0_to_float(c1[g]);
                    a10 = vmlaq_n_f32(a10, vcvtq_f32_s32(mx_group(p1 + g * 16, x0.val[0], x0.val[1], lut)), sc1);
                    a11 = vmlaq_n_f32(a11, vcvtq_f32_s32(mx_group(p1 + g * 16, x1.val[0], x1.val[1], lut)), sc1);
                    a12 = vmlaq_n_f32(a12, vcvtq_f32_s32(mx_group(p1 + g * 16, x2.val[0], x2.val[1], lut)), sc1);
                    a13 = vmlaq_n_f32(a13, vcvtq_f32_s32(mx_group(p1 + g * 16, x3.val[0], x3.val[1], lut)), sc1);
                }
                float vals0[4] = {vaddvq_f32(a00), vaddvq_f32(a01), vaddvq_f32(a02), vaddvq_f32(a03)};
                float vals1[4] = {vaddvq_f32(a10), vaddvq_f32(a11), vaddvq_f32(a12), vaddvq_f32(a13)};
                for (int m = 0; m < 4; ++m) {
                    int base = m * W1_ROWS + r;
                    float v0 = vals0[m] * 0.5f * xs[m];
                    float c0v = 16.0f * tanhf(v0 / 16.0f);
                    float o0 = c0v > 0.0f ? c0v * c0v : 0.0f;
                    act[base] = o0; if (o0 > amax[m]) amax[m] = o0;
                    float v1 = vals1[m] * 0.5f * xs[m];
                    float c1v = 16.0f * tanhf(v1 / 16.0f);
                    float o1 = c1v > 0.0f ? c1v * c1v : 0.0f;
                    act[base + 1] = o1; if (o1 > amax[m]) amax[m] = o1;
                }
            }
            for (int m = 0; m < 4; ++m) {
                float ascale = amax[m] > 1e-12f ? amax[m] / 127.0f : 1.0f;
                as[m] = ascale;
                float inv = 1.0f / ascale;
                const float *actm = act + (int64_t)m * W1_ROWS;
                int8_t *aim = ai + (int64_t)m * W1_ROWS;
                for (int i = 0; i < W1_ROWS; ++i) {
                    float v = rintf(actm[i] * inv);
                    if (v > 127.0f) v = 127.0f;
                    if (v < -127.0f) v = -127.0f;
                    aim[i] = (int8_t)v;
                }
            }
            const int8_t *ai0 = ai;
            const int8_t *ai1 = ai + W1_ROWS;
            const int8_t *ai2 = ai + 2 * W1_ROWS;
            const int8_t *ai3 = ai + 3 * W1_ROWS;
            for (int r = 0; r < 768; r += 2) {
                const uint8_t *p0 = w2p + (int64_t)(r + 0) * W2_ROW_PACK;
                const uint8_t *p1 = w2p + (int64_t)(r + 1) * W2_ROW_PACK;
                const uint8_t *c0 = s2p + (int64_t)(r + 0) * W2_GROUPS;
                const uint8_t *c1 = s2p + (int64_t)(r + 1) * W2_GROUPS;
                float32x4_t a00 = vdupq_n_f32(0.0f), a01 = a00, a02 = a00, a03 = a00;
                float32x4_t a10 = a00, a11 = a00, a12 = a00, a13 = a00;
                for (int g = 0; g < W2_GROUPS; ++g) {
                    int8x16x2_t x0 = vld2q_s8(ai0 + g * 32);
                    int8x16x2_t x1 = vld2q_s8(ai1 + g * 32);
                    int8x16x2_t x2 = vld2q_s8(ai2 + g * 32);
                    int8x16x2_t x3 = vld2q_s8(ai3 + g * 32);
                    float sc0 = e8m0_to_float(c0[g]);
                    a00 = vmlaq_n_f32(a00, vcvtq_f32_s32(mx_group(p0 + g * 16, x0.val[0], x0.val[1], lut)), sc0);
                    a01 = vmlaq_n_f32(a01, vcvtq_f32_s32(mx_group(p0 + g * 16, x1.val[0], x1.val[1], lut)), sc0);
                    a02 = vmlaq_n_f32(a02, vcvtq_f32_s32(mx_group(p0 + g * 16, x2.val[0], x2.val[1], lut)), sc0);
                    a03 = vmlaq_n_f32(a03, vcvtq_f32_s32(mx_group(p0 + g * 16, x3.val[0], x3.val[1], lut)), sc0);
                    float sc1 = e8m0_to_float(c1[g]);
                    a10 = vmlaq_n_f32(a10, vcvtq_f32_s32(mx_group(p1 + g * 16, x0.val[0], x0.val[1], lut)), sc1);
                    a11 = vmlaq_n_f32(a11, vcvtq_f32_s32(mx_group(p1 + g * 16, x1.val[0], x1.val[1], lut)), sc1);
                    a12 = vmlaq_n_f32(a12, vcvtq_f32_s32(mx_group(p1 + g * 16, x2.val[0], x2.val[1], lut)), sc1);
                    a13 = vmlaq_n_f32(a13, vcvtq_f32_s32(mx_group(p1 + g * 16, x3.val[0], x3.val[1], lut)), sc1);
                }
                float vals0[4] = {vaddvq_f32(a00), vaddvq_f32(a01), vaddvq_f32(a02), vaddvq_f32(a03)};
                float vals1[4] = {vaddvq_f32(a10), vaddvq_f32(a11), vaddvq_f32(a12), vaddvq_f32(a13)};
                for (int m = 0; m < 4; ++m) {
                    float asc = 0.5f * as[m];
                    float *o = mjob.out + (int64_t)(a + m) * W1_COLS + r;
                    o[0] = vals0[m] * asc;
                    o[1] = vals1[m] * asc;
                }
            }
            continue;
        }

        for (int r = 0; r < W1_ROWS; ++r) {
            const uint8_t *p = w1p + (int64_t)r * W1_ROW_PACK;
            const uint8_t *sc = s1p + (int64_t)r * W1_GROUPS;
            float32x4_t accs[MX_CHUNK];
            for (int m = 0; m < n; ++m) accs[m] = vdupq_n_f32(0.0f);
            for (int g = 0; g < W1_GROUPS; ++g) {
                uint8x16_t pv = vld1q_u8(p + g * 16);
                uint8x16_t lo = vandq_u8(pv, vdupq_n_u8(0x0F));
                uint8x16_t hi = vshrq_n_u8(pv, 4);
                int8x16_t wlo = vqtbl1q_s8(lut, lo);
                int8x16_t whi = vqtbl1q_s8(lut, hi);
                float scale = e8m0_to_float(sc[g]);
                for (int m = 0; m < n; ++m) {
                    int8x16x2_t xv = vld2q_s8(xi + (int64_t)m * W1_COLS + g * 32);
                    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), wlo, xv.val[0]);
                    acc = vdotq_s32(acc, whi, xv.val[1]);
                    accs[m] = vmlaq_n_f32(accs[m], vcvtq_f32_s32(acc), scale);
                }
            }
            float *act_row = act + r;
            for (int m = 0; m < n; ++m) {
                float v = vaddvq_f32(accs[m]) * 0.5f * xs[m];
                float c = 16.0f * tanhf(v / 16.0f);
                float outv = c > 0.0f ? c * c : 0.0f;
                act_row[(int64_t)m * W1_ROWS] = outv;
                if (outv > amax[m]) amax[m] = outv;
            }
        }
        for (int m = 0; m < n; ++m) {
            float ascale = amax[m] > 1e-12f ? amax[m] / 127.0f : 1.0f;
            as[m] = ascale;
            float inv = 1.0f / ascale;
            const float *actm = act + (int64_t)m * W1_ROWS;
            int8_t *aim = ai + (int64_t)m * W1_ROWS;
            for (int i = 0; i < W1_ROWS; ++i) {
                float v = rintf(actm[i] * inv);
                if (v > 127.0f) v = 127.0f;
                if (v < -127.0f) v = -127.0f;
                aim[i] = (int8_t)v;
            }
        }
        for (int r = 0; r < 768; ++r) {
            const uint8_t *p = w2p + (int64_t)r * W2_ROW_PACK;
            const uint8_t *sc = s2p + (int64_t)r * W2_GROUPS;
            float32x4_t accs[MX_CHUNK];
            for (int m = 0; m < n; ++m) accs[m] = vdupq_n_f32(0.0f);
            for (int g = 0; g < W2_GROUPS; ++g) {
                uint8x16_t pv = vld1q_u8(p + g * 16);
                uint8x16_t lo = vandq_u8(pv, vdupq_n_u8(0x0F));
                uint8x16_t hi = vshrq_n_u8(pv, 4);
                int8x16_t wlo = vqtbl1q_s8(lut, lo);
                int8x16_t whi = vqtbl1q_s8(lut, hi);
                float scale = e8m0_to_float(sc[g]);
                for (int m = 0; m < n; ++m) {
                    int8x16x2_t av = vld2q_s8(ai + (int64_t)m * W1_ROWS + g * 32);
                    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), wlo, av.val[0]);
                    acc = vdotq_s32(acc, whi, av.val[1]);
                    accs[m] = vmlaq_n_f32(accs[m], vcvtq_f32_s32(acc), scale);
                }
            }
            for (int m = 0; m < n; ++m) {
                mjob.out[(int64_t)(a + m) * W1_COLS + r] = vaddvq_f32(accs[m]) * 0.5f * as[m];
            }
        }
    }
}


static void pack_blocked(int8_t *dst, const int8_t *src, int cols, int nrows, int npairs, int blocks) {
    const int groups = blocks / 4;
    for (int p = 0; p < npairs; ++p) {
        int r0 = p * 2 < nrows ? p * 2 : nrows - 1;
        int r1 = p * 2 + 1 < nrows ? p * 2 + 1 : r0;
        const int8_t *s0 = src + (int64_t)r0 * cols;
        const int8_t *s1 = src + (int64_t)r1 * cols;
        int8_t *dp = dst + (int64_t)p * blocks * 16;
        for (int g = 0; g < groups; ++g) {
            int8x16x2_t a0 = vld2q_s8(s0 + g * 32);
            int8x16x2_t a1 = vld2q_s8(s1 + g * 32);
            int8_t *d = dp + g * 64;
            vst1q_s8(d, vcombine_s8(vget_low_s8(a0.val[0]), vget_low_s8(a1.val[0])));
            vst1q_s8(d + 16, vcombine_s8(vget_high_s8(a0.val[0]), vget_high_s8(a1.val[0])));
            vst1q_s8(d + 32, vcombine_s8(vget_low_s8(a0.val[1]), vget_low_s8(a1.val[1])));
            vst1q_s8(d + 48, vcombine_s8(vget_high_s8(a0.val[1]), vget_high_s8(a1.val[1])));
        }
    }
}

static inline float act_tanh_sq(float v) {
    float c = 16.0f * tanhf(v / 16.0f);
    return c > 0.0f ? c * c : 0.0f;
}

static inline void decode_pair_group(const uint8_t *p0, const uint8_t *p1, int8x16_t lut,
                                     int8x16_t *a0, int8x16_t *a1, int8x16_t *a2, int8x16_t *a3) {
    uint8x16_t v0 = vld1q_u8(p0), v1 = vld1q_u8(p1);
    uint8x16_t m = vdupq_n_u8(0x0F);
    int8x16_t l0 = vqtbl1q_s8(lut, vandq_u8(v0, m));
    int8x16_t h0 = vqtbl1q_s8(lut, vshrq_n_u8(v0, 4));
    int8x16_t l1 = vqtbl1q_s8(lut, vandq_u8(v1, m));
    int8x16_t h1 = vqtbl1q_s8(lut, vshrq_n_u8(v1, 4));
    *a0 = vcombine_s8(vget_low_s8(l0), vget_low_s8(l1));
    *a1 = vcombine_s8(vget_high_s8(l0), vget_high_s8(l1));
    *a2 = vcombine_s8(vget_low_s8(h0), vget_low_s8(h1));
    *a3 = vcombine_s8(vget_high_s8(h0), vget_high_s8(h1));
}

#define DEFINE_RUN_CHUNK(NP) \
static void run_chunk_##NP( \
    const uint8_t *rec, int a, int n, \
    int8_t *xi, int8_t *ai, int8_t *xib, int8_t *aib, float *act, float *xs, float *as) { \
    const uint8_t *w1p = rec; \
    const uint8_t *w2p = rec + W1_PACK; \
    const uint8_t *s1p = rec + S1_OFF; \
    const uint8_t *s2p = rec + S2_OFF; \
    const int8x16_t lut = vld1q_s8(fp4_lut); \
    const int npairs = NP; \
    for (int m = 0; m < n; ++m) { \
        const float *x = mjob.latent + (int64_t)mjob.row_ids[a + m] * W1_COLS; \
        float xmax = 0.0f; \
        for (int i = 0; i < W1_COLS; ++i) { \
            float v = fabsf(x[i]); \
            if (v > xmax) xmax = v; \
        } \
        float xscale = xmax > 1e-12f ? xmax / 127.0f : 1.0f; \
        xs[m] = xscale; \
        float inv = 1.0f / xscale; \
        int8_t *xim = xi + (int64_t)m * W1_COLS; \
        for (int i = 0; i < W1_COLS; ++i) { \
            float v = rintf(x[i] * inv); \
            if (v > 127.0f) v = 127.0f; \
            if (v < -127.0f) v = -127.0f; \
            xim[i] = (int8_t)v; \
        } \
    } \
    pack_blocked(xib, xi, W1_COLS, n, npairs, 96); \
    float amax[MX_CHUNK]; \
    for (int m = 0; m < n; ++m) amax[m] = 0.0f; \
    for (int rp = 0; rp < 2048; ++rp) { \
        const uint8_t *w0 = w1p + (int64_t)(rp * 2) * W1_ROW_PACK; \
        const uint8_t *w1r = w0 + W1_ROW_PACK; \
        const uint8_t *sp0 = s1p + (int64_t)(rp * 2) * W1_GROUPS; \
        const uint8_t *sp1 = sp0 + W1_GROUPS; \
        float32x4_t acc[NP]; \
        for (int p = 0; p < NP; ++p) acc[p] = vdupq_n_f32(0.0f); \
        for (int g = 0; g < 24; ++g) { \
            int bx = g * 4; \
            int8x16_t A0, A1, A2, A3; \
            decode_pair_group(w0 + g * 16, w1r + g * 16, lut, &A0, &A1, &A2, &A3); \
            float sc0 = e8m0_table[sp0[g]]; \
            float sc1 = e8m0_table[sp1[g]]; \
            float svf[4] = {sc0, sc0, sc1, sc1}; \
            float32x4_t sv = vld1q_f32(svf); \
            for (int p = 0; p < NP; ++p) { \
                const int8_t *bp = xib + (int64_t)p * 96 * 16 + bx * 16; \
                int32x4_t d = vdupq_n_s32(0); \
                d = vmmlaq_s32(d, A0, vld1q_s8(bp + 0)); \
                d = vmmlaq_s32(d, A1, vld1q_s8(bp + 16)); \
                d = vmmlaq_s32(d, A2, vld1q_s8(bp + 32)); \
                d = vmmlaq_s32(d, A3, vld1q_s8(bp + 48)); \
                acc[p] = vmlaq_f32(acc[p], vcvtq_f32_s32(d), sv); \
            } \
        } \
        int r0 = rp * 2, r1 = r0 + 1; \
        for (int p = 0; p < NP; ++p) { \
            float ov[4]; vst1q_f32(ov, acc[p]); \
            for (int c = 0; c < 2; ++c) { \
                int m = p * 2 + c; \
                if (m >= n) continue; \
                float v0 = ov[c] * 0.5f * xs[m]; \
                float v1 = ov[2 + c] * 0.5f * xs[m]; \
                float out0 = act_tanh_sq(v0); \
                float out1 = act_tanh_sq(v1); \
                act[(int64_t)m * W1_ROWS + r0] = out0; \
                act[(int64_t)m * W1_ROWS + r1] = out1; \
                if (out0 > amax[m]) amax[m] = out0; \
                if (out1 > amax[m]) amax[m] = out1; \
            } \
        } \
    } \
    for (int m = 0; m < n; ++m) { \
        float ascale = amax[m] > 1e-12f ? amax[m] / 127.0f : 1.0f; \
        as[m] = ascale; \
        float inv = 1.0f / ascale; \
        const float *actm = act + (int64_t)m * W1_ROWS; \
        int8_t *aim = ai + (int64_t)m * W1_ROWS; \
        for (int i = 0; i < W1_ROWS; ++i) { \
            float v = rintf(actm[i] * inv); \
            if (v > 127.0f) v = 127.0f; \
            if (v < -127.0f) v = -127.0f; \
            aim[i] = (int8_t)v; \
        } \
    } \
    pack_blocked(aib, ai, W1_ROWS, n, npairs, 512); \
    for (int rp = 0; rp < 384; ++rp) { \
        const uint8_t *w0 = w2p + (int64_t)(rp * 2) * W2_ROW_PACK; \
        const uint8_t *w1r = w0 + W2_ROW_PACK; \
        const uint8_t *sp0 = s2p + (int64_t)(rp * 2) * W2_GROUPS; \
        const uint8_t *sp1 = sp0 + W2_GROUPS; \
        float32x4_t acc[NP]; \
        for (int p = 0; p < NP; ++p) acc[p] = vdupq_n_f32(0.0f); \
        for (int g = 0; g < 128; ++g) { \
            int bx = g * 4; \
            int8x16_t A0, A1, A2, A3; \
            decode_pair_group(w0 + g * 16, w1r + g * 16, lut, &A0, &A1, &A2, &A3); \
            float sc0 = e8m0_table[sp0[g]]; \
            float sc1 = e8m0_table[sp1[g]]; \
            float svf[4] = {sc0, sc0, sc1, sc1}; \
            float32x4_t sv = vld1q_f32(svf); \
            for (int p = 0; p < NP; ++p) { \
                const int8_t *bp = aib + (int64_t)p * 512 * 16 + bx * 16; \
                int32x4_t d = vdupq_n_s32(0); \
                d = vmmlaq_s32(d, A0, vld1q_s8(bp + 0)); \
                d = vmmlaq_s32(d, A1, vld1q_s8(bp + 16)); \
                d = vmmlaq_s32(d, A2, vld1q_s8(bp + 32)); \
                d = vmmlaq_s32(d, A3, vld1q_s8(bp + 48)); \
                acc[p] = vmlaq_f32(acc[p], vcvtq_f32_s32(d), sv); \
            } \
        } \
        int r0 = rp * 2, r1 = r0 + 1; \
        for (int p = 0; p < NP; ++p) { \
            float ov[4]; vst1q_f32(ov, acc[p]); \
            for (int c = 0; c < 2; ++c) { \
                int m = p * 2 + c; \
                if (m >= n) continue; \
                float asc = 0.5f * as[m]; \
                mjob.out[(int64_t)(a + m) * W1_COLS + r0] = ov[c] * asc; \
                mjob.out[(int64_t)(a + m) * W1_COLS + r1] = ov[2 + c] * asc; \
            } \
        } \
    } \
}

DEFINE_RUN_CHUNK(1)
DEFINE_RUN_CHUNK(2)
DEFINE_RUN_CHUNK(3)
DEFINE_RUN_CHUNK(4)
DEFINE_RUN_CHUNK(5)
DEFINE_RUN_CHUNK(6)
DEFINE_RUN_CHUNK(7)
DEFINE_RUN_CHUNK(8)

static void run_mx_task_smm(int tid, int task) {
    const int start = mjob.task_offsets[task];
    const int end = mjob.task_offsets[task + 1];
    const uint8_t *rec = (const uint8_t *)(uintptr_t)mjob.recs[task];
    int8_t *xi = w_xi[tid];
    int8_t *ai = w_ai[tid];
    int8_t *xib = w_xib[tid];
    int8_t *aib = w_aib[tid];
    float *act = w_act[tid];
    float *xs = w_xs[tid];
    float *as = w_as[tid];
    for (int a = start; a < end; a += MX_CHUNK) {
        int n = end - a;
        if (n > MX_CHUNK) n = MX_CHUNK;
        int np = (n + 1) >> 1;
        switch (np) {
            case 1: run_chunk_1(rec, a, n, xi, ai, xib, aib, act, xs, as); break;
            case 2: run_chunk_2(rec, a, n, xi, ai, xib, aib, act, xs, as); break;
            case 3: run_chunk_3(rec, a, n, xi, ai, xib, aib, act, xs, as); break;
            case 4: run_chunk_4(rec, a, n, xi, ai, xib, aib, act, xs, as); break;
            case 5: run_chunk_5(rec, a, n, xi, ai, xib, aib, act, xs, as); break;
            case 6: run_chunk_6(rec, a, n, xi, ai, xib, aib, act, xs, as); break;
            case 7: run_chunk_7(rec, a, n, xi, ai, xib, aib, act, xs, as); break;
            default: run_chunk_8(rec, a, n, xi, ai, xib, aib, act, xs, as); break;
        }
    }
}

static void multi_worker(int tid) {
    for (;;) {
        int task = atomic_fetch_add_explicit(&mjob.next, 1, memory_order_relaxed);
        if (task >= mjob.ntasks) break;
        {
            int rows = mjob.task_offsets[task + 1] - mjob.task_offsets[task];
            if (rows <= 1) run_mx_task_scalar(tid, task);
            else run_mx_task_smm(tid, task);
        }
    }
}

static void *worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    static const int big_cores[7] = {0, 5, 6, 7, 8, 9, 10};
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(big_cores[tid % 7], &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    atomic_fetch_add_explicit(&mready, 1, memory_order_release);
    int seen = 0;
    for (;;) {
        int g = 0;
        for (;;) {
            g = atomic_load_explicit(&mgen, memory_order_acquire);
            if (g != seen) break;
            __asm__ volatile("yield");
        }
        seen = g;
        multi_worker(tid);
        atomic_fetch_add_explicit(&mjob.done, 1, memory_order_release);
    }
    return NULL;
}

static pthread_once_t once = PTHREAD_ONCE_INIT;
static void init_pool(void) {
    for (int e = 0; e < 256; ++e) {
        if (e == 255) e8m0_table[e] = NAN;
        else e8m0_table[e] = ldexpf(1.0f, e - 127);
    }
    cpu_set_t main_set;
    CPU_ZERO(&main_set);
    CPU_SET(11, &main_set);
    pthread_setaffinity_np(pthread_self(), sizeof(main_set), &main_set);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    pthread_t th[NW];
    for (int i = 0; i < NW; ++i) pthread_create(&th[i], &attr, worker, (void *)(intptr_t)i);
    pthread_attr_destroy(&attr);
    while (atomic_load_explicit(&mready, memory_order_acquire) < NW) __asm__ volatile("yield");
}

void nemochonk_mxfp4_multi_forward(
    int ntasks,
    const uint64_t *recs,
    const int32_t *row_ids,
    const int32_t *task_offsets,
    const float *weights,
    const float *latent,
    float *out) {
    (void)weights;
    if (ntasks <= 0) return;
    pthread_once(&once, init_pool);
    mjob.recs = recs;
    mjob.row_ids = row_ids;
    mjob.task_offsets = task_offsets;
    mjob.latent = latent;
    mjob.out = out;
    mjob.ntasks = ntasks;
    atomic_store_explicit(&mjob.next, 0, memory_order_relaxed);
    atomic_store_explicit(&mjob.done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&mgen, 1, memory_order_release);
    multi_worker(NW);
    while (atomic_load_explicit(&mjob.done, memory_order_acquire) < NW) __asm__ volatile("yield");
}
