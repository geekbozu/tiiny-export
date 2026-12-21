/* Persistent int8 expert kernel for CPU overflow experts. */
#define _GNU_SOURCE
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
#ifndef MAXM
#define MAXM 512
#endif
typedef struct {
    const int8_t *w1; const float *s1; int rows1, cols1;
    const int8_t *w2; const float *s2; int rows2, cols2;
    const int8_t *xi; int8_t *act_i8; float *act; float *out;
    float xs, as;
    int batch;
} Job;

static Job job;
typedef struct {
    const int8_t *w1; const float *s1; int rows1, cols1;
    const int8_t *w2; const float *s2; int rows2, cols2;
    const float *x; float *out; int M;
    int8_t xi[MAXM * 768];
    int8_t act_i8[MAXM * 4096];
    float act[MAXM * 4096];
    float xs[MAXM];
    float as[MAXM];
} BatchJob;
static BatchJob bjob;
static float btmax[NW * MAXM];
static atomic_int gen = 0;
static atomic_int phase = 0;
static atomic_int done = 0;
static float tmax[NW];
static pthread_once_t once = PTHREAD_ONCE_INIT;

static int32_t dot8(const int8_t *a, const int8_t *b, int n) {
    int32x4_t acc = vdupq_n_s32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) acc = vdotq_s32(acc, vld1q_s8(a + i), vld1q_s8(b + i));
    int32_t s = vaddvq_s32(acc);
    for (; i < n; ++i) s += (int32_t)a[i] * (int32_t)b[i];
    return s;
}
static void dot8x4(const int8_t *a0, const int8_t *a1, const int8_t *a2, const int8_t *a3,
                   const int8_t *x, int n, int32_t o[4]) {
    int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        int8x16_t vx = vld1q_s8(x + i);
        s0 = vdotq_s32(s0, vld1q_s8(a0 + i), vx);
        s1 = vdotq_s32(s1, vld1q_s8(a1 + i), vx);
        s2 = vdotq_s32(s2, vld1q_s8(a2 + i), vx);
        s3 = vdotq_s32(s3, vld1q_s8(a3 + i), vx);
    }
    int32_t r0 = vaddvq_s32(s0), r1 = vaddvq_s32(s1), r2 = vaddvq_s32(s2), r3 = vaddvq_s32(s3);
    for (; i < n; ++i) {
        r0 += (int32_t)a0[i] * x[i]; r1 += (int32_t)a1[i] * x[i];
        r2 += (int32_t)a2[i] * x[i]; r3 += (int32_t)a3[i] * x[i];
    }
    o[0] = r0; o[1] = r1; o[2] = r2; o[3] = r3;
}
#define REC_W1_BYTES 3145728
#define REC_W2_OFF 3145728
#define REC_S1_OFF 6291456
#define REC_S2_OFF (6291456 + 16384)
#define MULTI_CHUNK 4

typedef struct {
    const uint64_t *recs;
    const int32_t *row_ids;
    const int32_t *task_offsets;
    const float *weights;
    const float *latent;
    float *out;
    int ntasks;
    atomic_int next;
    atomic_int done;
} MultiJob;
static MultiJob mjob;
static atomic_int mgen = 0;
static int8_t m_xi[NW + 1][MULTI_CHUNK * 768];
static float m_act[NW + 1][MULTI_CHUNK * 4096];
static int8_t m_ai[NW + 1][MULTI_CHUNK * 4096];

static void run_multi_task(int tid, int task) {
    const int start = mjob.task_offsets[task];
    const int end = mjob.task_offsets[task + 1];
    const int8_t *rec = (const int8_t *)(uintptr_t)mjob.recs[task];
    const int8_t *w1 = rec;
    const int8_t *w2 = rec + REC_W2_OFF;
    const float *s1 = (const float *)(rec + REC_S1_OFF);
    const float *s2 = (const float *)(rec + REC_S2_OFF);
    int8_t *xi = m_xi[tid];
    float *act = m_act[tid];
    int8_t *ai = m_ai[tid];
    for (int a = start; a < end; a += MULTI_CHUNK) {
        int n = end - a;
        if (n > MULTI_CHUNK) n = MULTI_CHUNK;
        float xs[MULTI_CHUNK], as[MULTI_CHUNK];
        for (int m = 0; m < n; ++m) {
            const float *x = mjob.latent + (int64_t)mjob.row_ids[a + m] * 768;
            float xmax = 0.0f;
            for (int i = 0; i < 768; ++i) { float v = fabsf(x[i]); if (v > xmax) xmax = v; }
            xs[m] = xmax > 1e-12f ? xmax / 127.0f : 1.0f;
            float inv = 1.0f / xs[m];
            int8_t *xim = xi + (int64_t)m * 768;
            for (int i = 0; i < 768; ++i) {
                float v = rintf(x[i] * inv);
                if (v > 127.0f) v = 127.0f; if (v < -127.0f) v = -127.0f;
                xim[i] = (int8_t)v;
            }
        }
        for (int r = 0; r < 4096; r += 4) {
            const int8_t *w[4] = {
                w1 + (int64_t)(r + 0) * 768, w1 + (int64_t)(r + 1) * 768,
                w1 + (int64_t)(r + 2) * 768, w1 + (int64_t)(r + 3) * 768,
            };
            for (int m = 0; m < n; ++m) {
                int32_t d[4];
                dot8x4(w[0], w[1], w[2], w[3], xi + (int64_t)m * 768, 768, d);
                float *actm = act + (int64_t)m * 4096;
                for (int k = 0; k < 4; ++k) {
                    float v = (float)d[k] * s1[r + k] * xs[m];
                    float c = 16.0f * tanhf(v / 16.0f);
                    actm[r + k] = c > 0.0f ? c * c : 0.0f;
                }
            }
        }
        for (int m = 0; m < n; ++m) {
            const float *actm = act + (int64_t)m * 4096;
            float amax = 0.0f;
            for (int i = 0; i < 4096; ++i) { float v = actm[i]; if (v > amax) amax = v; }
            as[m] = amax > 1e-12f ? amax / 127.0f : 1.0f;
            float inv = 1.0f / as[m];
            int8_t *aim = ai + (int64_t)m * 4096;
            for (int i = 0; i < 4096; ++i) {
                float v = rintf(actm[i] * inv);
                if (v > 127.0f) v = 127.0f; if (v < -127.0f) v = -127.0f;
                aim[i] = (int8_t)v;
            }
        }
        for (int r = 0; r < 768; r += 4) {
            const int8_t *w[4] = {
                w2 + (int64_t)(r + 0) * 4096, w2 + (int64_t)(r + 1) * 4096,
                w2 + (int64_t)(r + 2) * 4096, w2 + (int64_t)(r + 3) * 4096,
            };
            for (int m = 0; m < n; ++m) {
                int32_t d[4];
                dot8x4(w[0], w[1], w[2], w[3], ai + (int64_t)m * 4096, 4096, d);
                float *out = mjob.out + (int64_t)(a + m) * 768;
                for (int k = 0; k < 4; ++k) out[r + k] = (float)d[k] * s2[r + k] * as[m];
            }
        }
    }
}

static void multi_worker(int tid) {
    for (;;) {
        int task = atomic_fetch_add_explicit(&mjob.next, 1, memory_order_relaxed);
        if (task >= mjob.ntasks) break;
        run_multi_task(tid, task);
    }
}

static void *worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    static const int big_cores[7] = {0, 5, 6, 7, 8, 9, 10};
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(big_cores[tid % 7], &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    int seen = 0;
    int mseen = 0;
    for (;;) {
        int g = 0, mg = 0;
        for (;;) {
            g = atomic_load_explicit(&gen, memory_order_acquire);
            mg = atomic_load_explicit(&mgen, memory_order_acquire);
            if (g != seen || mg != mseen) break;
            __asm__ volatile("yield");
        }
        if (mg != mseen) {
            mseen = mg;
            multi_worker(tid);
            atomic_fetch_add_explicit(&mjob.done, 1, memory_order_release);
        }
        if (g == seen) continue;
        seen = g;
        int ph = atomic_load_explicit(&phase, memory_order_relaxed);
        if (job.batch) {
            int M = bjob.M;
            int Mpad = (M + 3) & ~3;
            if (ph == 1) {
                for (int m0 = 0; m0 < Mpad; m0 += 4) {
                    float mx0 = 0.0f, mx1 = 0.0f, mx2 = 0.0f, mx3 = 0.0f;
                    const int8_t *x0 = bjob.xi + (int64_t)m0 * bjob.cols1;
                    const int8_t *x1 = x0 + bjob.cols1;
                    const int8_t *x2 = x1 + bjob.cols1;
                    const int8_t *x3 = x2 + bjob.cols1;
                    for (int r = tid * 4; r + 4 <= bjob.rows1; r += 4 * NW) {
                        const int8_t *w[4] = {
                            bjob.w1 + (int64_t)(r + 0) * bjob.cols1,
                            bjob.w1 + (int64_t)(r + 1) * bjob.cols1,
                            bjob.w1 + (int64_t)(r + 2) * bjob.cols1,
                            bjob.w1 + (int64_t)(r + 3) * bjob.cols1,
                        };
                        int32x4_t a00 = vdupq_n_s32(0), a01 = a00, a02 = a00, a03 = a00;
                        int32x4_t a10 = a00, a11 = a00, a12 = a00, a13 = a00;
                        int32x4_t a20 = a00, a21 = a00, a22 = a00, a23 = a00;
                        int32x4_t a30 = a00, a31 = a00, a32 = a00, a33 = a00;
                        for (int i = 0; i + 16 <= bjob.cols1; i += 16) {
                            int8x16_t w0 = vld1q_s8(w[0] + i), w1 = vld1q_s8(w[1] + i);
                            int8x16_t w2 = vld1q_s8(w[2] + i), w3 = vld1q_s8(w[3] + i);
                            int8x16_t v0 = vld1q_s8(x0 + i), v1 = vld1q_s8(x1 + i);
                            int8x16_t v2 = vld1q_s8(x2 + i), v3 = vld1q_s8(x3 + i);
                            a00 = vdotq_s32(a00, w0, v0); a10 = vdotq_s32(a10, w1, v0);
                            a20 = vdotq_s32(a20, w2, v0); a30 = vdotq_s32(a30, w3, v0);
                            a01 = vdotq_s32(a01, w0, v1); a11 = vdotq_s32(a11, w1, v1);
                            a21 = vdotq_s32(a21, w2, v1); a31 = vdotq_s32(a31, w3, v1);
                            a02 = vdotq_s32(a02, w0, v2); a12 = vdotq_s32(a12, w1, v2);
                            a22 = vdotq_s32(a22, w2, v2); a32 = vdotq_s32(a32, w3, v2);
                            a03 = vdotq_s32(a03, w0, v3); a13 = vdotq_s32(a13, w1, v3);
                            a23 = vdotq_s32(a23, w2, v3); a33 = vdotq_s32(a33, w3, v3);
                        }
                        int32_t d[4][4] = {
                            {vaddvq_s32(a00), vaddvq_s32(a01), vaddvq_s32(a02), vaddvq_s32(a03)},
                            {vaddvq_s32(a10), vaddvq_s32(a11), vaddvq_s32(a12), vaddvq_s32(a13)},
                            {vaddvq_s32(a20), vaddvq_s32(a21), vaddvq_s32(a22), vaddvq_s32(a23)},
                            {vaddvq_s32(a30), vaddvq_s32(a31), vaddvq_s32(a32), vaddvq_s32(a33)},
                        };
                        float xs[4] = {bjob.xs[m0], bjob.xs[m0 + 1], bjob.xs[m0 + 2], bjob.xs[m0 + 3]};
                        for (int k = 0; k < 4; ++k) {
                            if (m0 + 0 < M) {
                                float v0 = (float)d[k][0] * bjob.s1[r + k] * xs[0];
                                float c0 = 16.0f * tanhf(v0 / 16.0f);
                                float a0 = c0 > 0.0f ? c0 * c0 : 0.0f;
                                bjob.act[(int64_t)(m0 + 0) * bjob.rows1 + r + k] = a0;
                                if (a0 > mx0) mx0 = a0;
                            }
                            if (m0 + 1 < M) {
                                float v1 = (float)d[k][1] * bjob.s1[r + k] * xs[1];
                                float c1 = 16.0f * tanhf(v1 / 16.0f);
                                float a1 = c1 > 0.0f ? c1 * c1 : 0.0f;
                                bjob.act[(int64_t)(m0 + 1) * bjob.rows1 + r + k] = a1;
                                if (a1 > mx1) mx1 = a1;
                            }
                            if (m0 + 2 < M) {
                                float v2 = (float)d[k][2] * bjob.s1[r + k] * xs[2];
                                float c2 = 16.0f * tanhf(v2 / 16.0f);
                                float a2 = c2 > 0.0f ? c2 * c2 : 0.0f;
                                bjob.act[(int64_t)(m0 + 2) * bjob.rows1 + r + k] = a2;
                                if (a2 > mx2) mx2 = a2;
                            }
                            if (m0 + 3 < M) {
                                float v3 = (float)d[k][3] * bjob.s1[r + k] * xs[3];
                                float c3 = 16.0f * tanhf(v3 / 16.0f);
                                float a3 = c3 > 0.0f ? c3 * c3 : 0.0f;
                                bjob.act[(int64_t)(m0 + 3) * bjob.rows1 + r + k] = a3;
                                if (a3 > mx3) mx3 = a3;
                            }
                        }
                    }
                    btmax[tid * MAXM + m0 + 0] = mx0;
                    btmax[tid * MAXM + m0 + 1] = mx1;
                    btmax[tid * MAXM + m0 + 2] = mx2;
                    btmax[tid * MAXM + m0 + 3] = mx3;
                }
                atomic_fetch_add_explicit(&done, 1, memory_order_release);
            } else {
                for (int m0 = 0; m0 < Mpad; m0 += 4) {
                    const int8_t *x0 = bjob.act_i8 + (int64_t)m0 * bjob.cols2;
                    const int8_t *x1 = x0 + bjob.cols2;
                    const int8_t *x2 = x1 + bjob.cols2;
                    const int8_t *x3 = x2 + bjob.cols2;
                    for (int r = tid * 4; r + 4 <= bjob.rows2; r += 4 * NW) {
                        const int8_t *w[4] = {
                            bjob.w2 + (int64_t)(r + 0) * bjob.cols2,
                            bjob.w2 + (int64_t)(r + 1) * bjob.cols2,
                            bjob.w2 + (int64_t)(r + 2) * bjob.cols2,
                            bjob.w2 + (int64_t)(r + 3) * bjob.cols2,
                        };
                        int32x4_t a00 = vdupq_n_s32(0), a01 = a00, a02 = a00, a03 = a00;
                        int32x4_t a10 = a00, a11 = a00, a12 = a00, a13 = a00;
                        int32x4_t a20 = a00, a21 = a00, a22 = a00, a23 = a00;
                        int32x4_t a30 = a00, a31 = a00, a32 = a00, a33 = a00;
                        for (int i = 0; i + 16 <= bjob.cols2; i += 16) {
                            int8x16_t w0 = vld1q_s8(w[0] + i), w1 = vld1q_s8(w[1] + i);
                            int8x16_t w2 = vld1q_s8(w[2] + i), w3 = vld1q_s8(w[3] + i);
                            int8x16_t v0 = vld1q_s8(x0 + i), v1 = vld1q_s8(x1 + i);
                            int8x16_t v2 = vld1q_s8(x2 + i), v3 = vld1q_s8(x3 + i);
                            a00 = vdotq_s32(a00, w0, v0); a10 = vdotq_s32(a10, w1, v0);
                            a20 = vdotq_s32(a20, w2, v0); a30 = vdotq_s32(a30, w3, v0);
                            a01 = vdotq_s32(a01, w0, v1); a11 = vdotq_s32(a11, w1, v1);
                            a21 = vdotq_s32(a21, w2, v1); a31 = vdotq_s32(a31, w3, v1);
                            a02 = vdotq_s32(a02, w0, v2); a12 = vdotq_s32(a12, w1, v2);
                            a22 = vdotq_s32(a22, w2, v2); a32 = vdotq_s32(a32, w3, v2);
                            a03 = vdotq_s32(a03, w0, v3); a13 = vdotq_s32(a13, w1, v3);
                            a23 = vdotq_s32(a23, w2, v3); a33 = vdotq_s32(a33, w3, v3);
                        }
                        int32_t d[4][4] = {
                            {vaddvq_s32(a00), vaddvq_s32(a01), vaddvq_s32(a02), vaddvq_s32(a03)},
                            {vaddvq_s32(a10), vaddvq_s32(a11), vaddvq_s32(a12), vaddvq_s32(a13)},
                            {vaddvq_s32(a20), vaddvq_s32(a21), vaddvq_s32(a22), vaddvq_s32(a23)},
                            {vaddvq_s32(a30), vaddvq_s32(a31), vaddvq_s32(a32), vaddvq_s32(a33)},
                        };
                        for (int k = 0; k < 4; ++k) {
                            for (int j = 0; j < 4; ++j) {
                                if (m0 + j < M)
                                    bjob.out[(int64_t)(m0 + j) * bjob.rows2 + r + k] =
                                        (float)d[k][j] * bjob.s2[r + k] * bjob.as[m0 + j];
                            }
                        }
                    }
                }
                atomic_fetch_add_explicit(&done, 1, memory_order_release);
            }
            continue;
        }
        if (ph == 1) {
            float mx = 0.0f;
            for (int r = tid * 4; r + 4 <= job.rows1; r += 4 * NW) {
                int32_t d[4];
                dot8x4(job.w1 + (int64_t)(r + 0) * job.cols1, job.w1 + (int64_t)(r + 1) * job.cols1,
                       job.w1 + (int64_t)(r + 2) * job.cols1, job.w1 + (int64_t)(r + 3) * job.cols1,
                       job.xi, job.cols1, d);
                for (int k = 0; k < 4; ++k) {
                    float v = (float)d[k] * job.s1[r + k] * job.xs;
                    float c = 16.0f * tanhf(v / 16.0f);
                    float a = c > 0.0f ? c * c : 0.0f;
                    job.act[r + k] = a;
                    if (a > mx) mx = a;
                }
            }
            tmax[tid] = mx;
            atomic_fetch_add_explicit(&done, 1, memory_order_release);
        } else {
            for (int r = tid * 4; r + 4 <= job.rows2; r += 4 * NW) {
                int32_t d[4];
                dot8x4(job.w2 + (int64_t)(r + 0) * job.cols2, job.w2 + (int64_t)(r + 1) * job.cols2,
                       job.w2 + (int64_t)(r + 2) * job.cols2, job.w2 + (int64_t)(r + 3) * job.cols2,
                       job.act_i8, job.cols2, d);
                for (int k = 0; k < 4; ++k) job.out[r + k] = (float)d[k] * job.s2[r + k] * job.as;
            }
            atomic_fetch_add_explicit(&done, 1, memory_order_release);
        }
    }
    return NULL;
}
static void init_pool(void) {
    // Keep the calling thread on the remaining big core (11); the 7 worker
    // threads occupy the other 7 big cores. The 4 little cores stay free.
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
}
static void wait_done(int target) {
    while (atomic_load_explicit(&done, memory_order_acquire) < target) __asm__ volatile("yield");
}
void nemochonk_expert_forward(
    const int8_t *w1, const float *s1, int rows1, int cols1,
    const int8_t *w2, const float *s2, int rows2, int cols2,
    const float *x, float *act, int8_t *xi, int8_t *ai, float *out) {
    pthread_once(&once, init_pool);
    float xmax = 0.0f;
    for (int i = 0; i < cols1; ++i) { float v = fabsf(x[i]); if (v > xmax) xmax = v; }
    float xs = xmax > 1e-12f ? xmax / 127.0f : 1.0f;
    float inv = 1.0f / xs;
    for (int i = 0; i < cols1; ++i) {
        float v = rintf(x[i] * inv);
        if (v > 127.0f) v = 127.0f; if (v < -127.0f) v = -127.0f;
        xi[i] = (int8_t)v;
    }
    job.batch = 0;
    job.w1 = w1; job.s1 = s1; job.rows1 = rows1; job.cols1 = cols1;
    job.w2 = w2; job.s2 = s2; job.rows2 = rows2; job.cols2 = cols2;
    job.xi = xi; job.act = act; job.act_i8 = ai; job.out = out; job.xs = xs;
    atomic_store_explicit(&done, 0, memory_order_relaxed);
    atomic_store_explicit(&phase, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&gen, 1, memory_order_release);
    wait_done(NW);
    float amax = 0.0f;
    for (int i = 0; i < NW; ++i) if (tmax[i] > amax) amax = tmax[i];
    float as = amax > 1e-12f ? amax / 127.0f : 1.0f;
    inv = 1.0f / as;
    for (int i = 0; i < rows1; ++i) {
        float v = rintf(act[i] * inv);
        if (v > 127.0f) v = 127.0f; if (v < -127.0f) v = -127.0f;
        ai[i] = (int8_t)v;
    }
    job.as = as;
    atomic_store_explicit(&done, 0, memory_order_relaxed);
    atomic_store_explicit(&phase, 2, memory_order_relaxed);
    atomic_fetch_add_explicit(&gen, 1, memory_order_release);
    wait_done(NW);
}

void nemochonk_expert_batch_forward(
    const int8_t *w1, const float *s1, int rows1, int cols1,
    const int8_t *w2, const float *s2, int rows2, int cols2,
    const float *x, int M, float *out) {
    if (M <= 0 || M > MAXM) return;
    if (M == 1) {
        nemochonk_expert_forward(w1, s1, rows1, cols1, w2, s2, rows2, cols2, x,
                                 bjob.act, bjob.xi, bjob.act_i8, out);
        return;
    }
    pthread_once(&once, init_pool);
    bjob.w1 = w1; bjob.s1 = s1; bjob.rows1 = rows1; bjob.cols1 = cols1;
    bjob.w2 = w2; bjob.s2 = s2; bjob.rows2 = rows2; bjob.cols2 = cols2;
    bjob.x = x; bjob.out = out; bjob.M = M;
    int Mpad = (M + 3) & ~3;
    for (int m = M; m < Mpad && m < MAXM; ++m) {
        bjob.xs[m] = 1.0f; bjob.as[m] = 1.0f;
        memset(bjob.xi + (int64_t)m * cols1, 0, cols1);
        memset(bjob.act_i8 + (int64_t)m * rows1, 0, rows1);
    }
    for (int m = 0; m < M; ++m) {
        const float *xm = x + (int64_t)m * cols1;
        float xmax = 0.0f;
        for (int i = 0; i < cols1; ++i) { float v = fabsf(xm[i]); if (v > xmax) xmax = v; }
        float xs = xmax > 1e-12f ? xmax / 127.0f : 1.0f;
        bjob.xs[m] = xs;
        float inv = 1.0f / xs;
        int8_t *xi = bjob.xi + (int64_t)m * cols1;
        for (int i = 0; i < cols1; ++i) {
            float v = rintf(xm[i] * inv);
            if (v > 127.0f) v = 127.0f; if (v < -127.0f) v = -127.0f;
            xi[i] = (int8_t)v;
        }
    }
    job.batch = 1;
    atomic_store_explicit(&done, 0, memory_order_relaxed);
    atomic_store_explicit(&phase, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&gen, 1, memory_order_release);
    wait_done(NW);
    for (int m = 0; m < M; ++m) {
        float amax = 0.0f;
        for (int t = 0; t < NW; ++t) if (btmax[t * MAXM + m] > amax) amax = btmax[t * MAXM + m];
        float as = amax > 1e-12f ? amax / 127.0f : 1.0f;
        bjob.as[m] = as;
        float inv = 1.0f / as;
        const float *act = bjob.act + (int64_t)m * rows1;
        int8_t *ai = bjob.act_i8 + (int64_t)m * rows1;
        for (int i = 0; i < rows1; ++i) {
            float v = rintf(act[i] * inv);
            if (v > 127.0f) v = 127.0f; if (v < -127.0f) v = -127.0f;
            ai[i] = (int8_t)v;
        }
    }
    atomic_store_explicit(&done, 0, memory_order_relaxed);
    atomic_store_explicit(&phase, 2, memory_order_relaxed);
    atomic_fetch_add_explicit(&gen, 1, memory_order_release);
    wait_done(NW);
}

void nemochonk_experts_multi_forward(
    int ntasks,
    const uint64_t *recs,
    const int32_t *row_ids,
    const int32_t *task_offsets,
    const float *weights,
    const float *latent,
    float *out) {
    if (ntasks <= 0) return;
    pthread_once(&once, init_pool);
    mjob.recs = recs;
    mjob.row_ids = row_ids;
    mjob.task_offsets = task_offsets;
    mjob.weights = weights;
    mjob.latent = latent;
    mjob.out = out;
    mjob.ntasks = ntasks;
    atomic_store_explicit(&mjob.next, 0, memory_order_relaxed);
    atomic_store_explicit(&mjob.done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&mgen, 1, memory_order_release);
    multi_worker(NW);
    while (atomic_load_explicit(&mjob.done, memory_order_acquire) < NW) __asm__ volatile("yield");
}
