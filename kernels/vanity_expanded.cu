#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "vanity_expanded.h"
#include "base58.h"
#include "sha256.h"
#include "ed25519/fe9.cuh"

#ifndef EXP_PAIRS
#define EXP_PAIRS 512
#endif

#ifndef EXP_THREADS
#define EXP_THREADS 128
#endif

#ifndef EXP_MIN_BLOCKS
#define EXP_MIN_BLOCKS 4
#endif

#define EXP_CONST_HEADS_MAX 16
#define EXP_CONST_RES_MAX   64
#define EXP_CONST_CPREF_MAX 8
#define EXP_CONST_CSUF_MAX  8

#define EXP_HEAD_LO_44    0x0edbafda67ca3718ULL
#define EXP_HEAD_LO_Z1_43 0x004194afe74e855dULL
#define EXP_HEAD_LO_Z1_42 0x00012175ca9bd629ULL
#define EXP_K44           0x89d637efced13ad5ULL
#define EXP_ERR44         51ULL
#define EXP_K43           0xf9d44562a6db3aa2ULL
#define EXP_ERR43         1060ULL
#define EXP_ERR43_Z1      1005ULL
#define EXP_K42           0xe2685ee16736ad23ULL
#define EXP_ERR42_Z1      58027ULL
#define EXP_D0_44_MASK    0x3FFFEULL

struct ExpNumEntry {
    fe9 yinv;
    fe9 xx_y;
    fe9 x_yy;
    fe9 x;
};

/* Precomputed 32x32 byte matrix T_r = (B * 2^(8r)) mod p in permuted
   mma.m16n8k32.row.col B-fragment layout (4 tiles x 32 lanes x uint2).
   Column permutation: tile t, subcol (2*t4 + b) -> byte column (8*t4 + 2*t + b),
   so after the 4 tiles, lane (4*g + t4) holds contiguous bytes 8*t4..8*t4+7
   of rows g and g+8 without any 4x4 transpose shuffles. */
struct ExpTcMatB {
    uint2 tile[4][32];
};

struct ExpTcPairB {
    ExpTcMatB yinv;
    ExpTcMatB neg_xx_y;
    ExpTcMatB neg_x;
    /* Pre-extracted bytes of q.x_yy for mma_u8 initial accumulator:
       x_yy_c[t][t4] = { byte(8*t4 + 2*t + 0), byte(8*t4 + 2*t + 1) }. */
    uint2 x_yy_c[4][4];
};

struct ExpStride {
    fe9 sx;
    fe9 sy;
    fe9 sdxy;
};

struct ExpPatternMasks {
    uint8_t prefix_len;
    uint8_t suffix_len;
    uint8_t pad[6];
    uint64_t prefix_masks[VANITY_MAX_PATTERN_LEN];
    uint64_t suffix_masks[VANITY_MAX_PATTERN_LEN];
};

struct ExpClassPrefix {
    uint8_t full_len;
    uint8_t check_len;
    uint8_t pad[6];
    uint64_t masks[8];
};

struct ExpClassSuffix {
    uint8_t len;
    uint8_t pad[7];
    uint64_t masks[4];
};

struct ExpSieveHeader {
    uint32_t pass_all;
    uint32_t has_tail;
    uint32_t n_heads;
    uint32_t n_residues;
    uint32_t n_class_prefixes;
    uint32_t n_class_suffixes;
    uint64_t keys_per_y;
    uint64_t tail_low_lo;
    uint64_t tail_low_hi;
    uint64_t tail_modulus;
    uint64_t tail_pow[4];
    uint64_t ctail_low_lo;
    uint64_t ctail_low_hi;
    uint64_t ctail_modulus;
    uint64_t ctail_pow[4];
};

__device__ static int exp_done = 0;
__device__ static unsigned long long exp_count = 0;

__constant__ static uint32_t d_exp_n_patterns = 0u;
__constant__ static unsigned long long d_exp_active_mask = ~0ULL;
__constant__ static ExpSieveHeader d_sieve_hdr;
__constant__ static uint64_t d_tail_recip;
__constant__ static uint64_t d_ctail_recip;
__constant__ static uint64_t d_sieve_heads_c[EXP_CONST_HEADS_MAX * 2];
__constant__ static uint32_t d_sieve_res_c[EXP_CONST_RES_MAX];
__constant__ static ExpClassPrefix d_sieve_cpref_c[EXP_CONST_CPREF_MAX];
__constant__ static ExpClassSuffix d_sieve_csuf_c[EXP_CONST_CSUF_MAX];

static __device__ __forceinline__ unsigned long long exp_wall_ns()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

/* Build Q_i = i*B for i=1..EXP_PAIRS and stride = (2*EXP_PAIRS + 1)*B once. */
static __global__ void build_expanded_table(
    fe9 *d_rr,
    ExpNumEntry *d_num,
    ExpStride *d_stride)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    fe9 d, d2;
    fe9_edwards_d(d);
    fe9_add(d2, d, d);

    ge9_p3 base, cur;
    ge9_base(base);
    cur = base;

    for (int i = 0; i < EXP_PAIRS; i++) {
        fe9 zinv, x, y, yinv, r, xx_y, x_yy, rr;
        fe9_invert(zinv, cur.Z);
        fe9_mul(x, cur.X, zinv);
        fe9_mul(y, cur.Y, zinv);
        fe9_invert(yinv, y);
        fe9_mul(r, x, yinv);
        fe9_mul(xx_y, x, r);
        fe9_mul(x_yy, r, yinv);
        fe9_sq(rr, r);

        fe9_canonical_slow(rr);
        fe9_canonical_slow(yinv);
        fe9_canonical_slow(xx_y);
        fe9_canonical_slow(x_yy);
        fe9_canonical_slow(x);

        d_rr[i] = rr;
        d_num[i].yinv = yinv;
        d_num[i].xx_y = xx_y;
        d_num[i].x_yy = x_yy;
        d_num[i].x = x;

        ge9_p3 next;
        ge9_add(next, cur, base, d2);
        cur = next;
    }

    /* Advance from (EXP_PAIRS + 1)*B to (2*EXP_PAIRS + 1)*B. */
    for (int i = EXP_PAIRS; i < 2 * EXP_PAIRS; i++) {
        ge9_p3 next;
        ge9_add(next, cur, base, d2);
        cur = next;
    }

    fe9 zinv, sx, sy, sxy, sdxy;
    fe9_invert(zinv, cur.Z);
    fe9_mul(sx, cur.X, zinv);
    fe9_mul(sy, cur.Y, zinv);
    fe9_mul(sxy, sx, sy);
    fe9_mul(sdxy, sxy, d);

    fe9_canonical_slow(sx);
    fe9_canonical_slow(sy);
    fe9_canonical_slow(sdxy);

    d_stride->sx = sx;
    d_stride->sy = sy;
    d_stride->sdxy = sdxy;
}

static __device__ __forceinline__ void tc_syncwarp(int warp_id)
{
    /* Static per-warp barrier IDs (0..3) so ptxas reports 4 barriers/block
       (fitting 4 blocks/SM in the 16 barriers/SM hardware limit) while
       emitting inline BAR.SYNC instead of -dc CALL __cuda_sm70_warpsync. */
    switch (warp_id) {
        case 0:  asm volatile("bar.sync 0, 32;\n" ::: "memory"); break;
        case 1:  asm volatile("bar.sync 1, 32;\n" ::: "memory"); break;
        case 2:  asm volatile("bar.sync 2, 32;\n" ::: "memory"); break;
        default: asm volatile("bar.sync 3, 32;\n" ::: "memory"); break;
    }
}

/* Pack T_r = (val * 2^(8r)) mod p (r=0..31) into ExpTcMatB in parallel across 32 lanes. */
static __device__ void build_tc_mat_b_warp(
    ExpTcMatB &out,
    uint8_t s_T[32][32],
    const fe9 &val_in,
    int lane)
{
    if (lane == 0) {
        fe9 cur = val_in;
        fe9_canonical_slow(cur);
        for (int r = 0; r < 32; r++) {
            uint32_t u[8];
            fe9_to_u32x8(u, cur);
            for (int w = 0; w < 8; w++) {
                s_T[r][4 * w + 0] = (uint8_t)(u[w] & 0xffu);
                s_T[r][4 * w + 1] = (uint8_t)((u[w] >> 8) & 0xffu);
                s_T[r][4 * w + 2] = (uint8_t)((u[w] >> 16) & 0xffu);
                s_T[r][4 * w + 3] = (uint8_t)((u[w] >> 24) & 0xffu);
            }
            uint32_t top_byte = u[7] >> 24;
            uint32_t nu[8];
            nu[0] = u[0] << 8;
            for (int w = 1; w < 8; w++) nu[w] = (u[w] << 8) | (u[w - 1] >> 24);
            uint64_t acc = (uint64_t)nu[0] + (uint64_t)top_byte * 38ULL;
            nu[0] = (uint32_t)acc;
            uint64_t carry = acc >> 32;
            for (int w = 1; w < 8 && carry; w++) {
                acc = (uint64_t)nu[w] + carry;
                nu[w] = (uint32_t)acc;
                carry = acc >> 32;
            }
            uint32_t b255 = nu[7] >> 31;
            nu[7] &= 0x7fffffffu;
            fe9_from_u32x8(cur, nu);
            cur.v[0] += b255 * 19u + (uint32_t)carry * 38u;
            fe9_canonical_slow(cur);
        }
    }
    tc_syncwarp(0);

    int col = lane >> 2;
    int kg  = lane & 3;
    int t4  = col >> 1;
    int b   = col & 1;
    int k0  = 4 * kg;
    int k1  = 16 + 4 * kg;

    #pragma unroll
    for (int t = 0; t < 4; t++) {
        int byte_col = 8 * t4 + 2 * t + b;
        uint32_t w0 = (uint32_t)s_T[k0 + 0][byte_col]
                    | ((uint32_t)s_T[k0 + 1][byte_col] << 8)
                    | ((uint32_t)s_T[k0 + 2][byte_col] << 16)
                    | ((uint32_t)s_T[k0 + 3][byte_col] << 24);
        uint32_t w1 = (uint32_t)s_T[k1 + 0][byte_col]
                    | ((uint32_t)s_T[k1 + 1][byte_col] << 8)
                    | ((uint32_t)s_T[k1 + 2][byte_col] << 16)
                    | ((uint32_t)s_T[k1 + 3][byte_col] << 24);
        out.tile[t][lane] = make_uint2(w0, w1);
    }
    tc_syncwarp(0);
}

static __global__ void build_expanded_tc_tables(
    const ExpNumEntry * __restrict__ d_num,
    ExpTcPairB * __restrict__ d_tc)
{
    __shared__ uint8_t s_T[32][32];
    int i = blockIdx.x;
    int lane = threadIdx.x;
    if (i >= EXP_PAIRS || lane >= 32) return;

    fe9 neg_xx_y, neg_x;
    if (lane == 0) {
        fe9_neg(neg_xx_y, d_num[i].xx_y);
        fe9_canonical_slow(neg_xx_y);
        fe9_neg(neg_x, d_num[i].x);
        fe9_canonical_slow(neg_x);
    }
    build_tc_mat_b_warp(d_tc[i].yinv, s_T, d_num[i].yinv, lane);
    build_tc_mat_b_warp(d_tc[i].neg_xx_y, s_T, neg_xx_y, lane);
    build_tc_mat_b_warp(d_tc[i].neg_x, s_T, neg_x, lane);

    if (lane == 0) {
        uint32_t u[8];
        fe9_to_u32x8(u, d_num[i].x_yy);
        uint8_t bytes[32];
        for (int w = 0; w < 8; w++) {
            bytes[4 * w + 0] = (uint8_t)(u[w] & 0xffu);
            bytes[4 * w + 1] = (uint8_t)((u[w] >> 8) & 0xffu);
            bytes[4 * w + 2] = (uint8_t)((u[w] >> 16) & 0xffu);
            bytes[4 * w + 3] = (uint8_t)((u[w] >> 24) & 0xffu);
        }
        for (int t = 0; t < 4; t++) {
            for (int t4 = 0; t4 < 4; t4++) {
                d_tc[i].x_yy_c[t][t4] = make_uint2(
                    (uint32_t)bytes[8 * t4 + 2 * t + 0],
                    (uint32_t)bytes[8 * t4 + 2 * t + 1]);
            }
        }
    }
}

/* Tail residue check using Barrett reduction (folded < 2^63). */
static __device__ __noinline__ bool exp_tail_residue_pass(
    fe9 y,
    const uint32_t * __restrict__ g_residues)
{
    uint32_t u[8];
    fe9_to_u32x8(u, y);

    uint64_t w0 = ((uint64_t)__byte_perm(u[0], 0u, 0x0123u) << 32)
                | (uint64_t)__byte_perm(u[1], 0u, 0x0123u);
    uint64_t w1 = ((uint64_t)__byte_perm(u[2], 0u, 0x0123u) << 32)
                | (uint64_t)__byte_perm(u[3], 0u, 0x0123u);
    uint64_t w2 = ((uint64_t)__byte_perm(u[4], 0u, 0x0123u) << 32)
                | (uint64_t)__byte_perm(u[5], 0u, 0x0123u);
    uint64_t w3 = ((uint64_t)__byte_perm(u[6], 0u, 0x0123u) << 32)
                | (uint64_t)__byte_perm(u[7], 0u, 0x0123u);

    uint64_t p32  = d_sieve_hdr.tail_pow[0];
    uint64_t p64  = d_sieve_hdr.tail_pow[1];
    uint64_t p128 = d_sieve_hdr.tail_pow[2];
    uint64_t p192 = d_sieve_hdr.tail_pow[3];

    uint64_t lo = w3;
    uint64_t hi = 0ULL;

    uint64_t plo, phi;
    plo = w0 * p192; phi = __umul64hi(w0, p192);
    lo += plo; hi += phi + (lo < plo ? 1ULL : 0ULL);

    plo = w1 * p128; phi = __umul64hi(w1, p128);
    lo += plo; hi += phi + (lo < plo ? 1ULL : 0ULL);

    plo = w2 * p64; phi = __umul64hi(w2, p64);
    lo += plo; hi += phi + (lo < plo ? 1ULL : 0ULL);

    uint64_t folded = hi * p64 + (lo >> 32) * p32 + (lo & 0xffffffffULL);
    uint64_t mod = d_sieve_hdr.tail_modulus;
    uint64_t q = __umul64hi(folded, d_tail_recip);
    uint64_t rem = folded - q * mod;
    if (rem >= mod) rem -= mod;
    uint32_t res = (uint32_t)rem;

    uint32_t n = d_sieve_hdr.n_residues;
    if (n <= EXP_CONST_RES_MAX) {
        uint32_t l = 0u, r = n;
        while (l < r) {
            uint32_t m = (l + r) >> 1;
            uint32_t val = d_sieve_res_c[m];
            if (val == res) return true;
            if (val < res) l = m + 1u;
            else r = m;
        }
        return false;
    } else {
        uint32_t l = 0u, r = n;
        while (l < r) {
            uint32_t m = (l + r) >> 1;
            uint32_t val = __ldg(&g_residues[m]);
            if (val == res) return true;
            if (val < res) l = m + 1u;
            else r = m;
        }
        return false;
    }
}

static __device__ __noinline__ bool exp_heads_bsearch(
    uint64_t head,
    const uint64_t * __restrict__ g_heads,
    uint32_t n)
{
    uint32_t l = 0u, r = n;
    while (l < r) {
        uint32_t m = (l + r) >> 1;
        uint64_t hi = __ldg(&g_heads[2u * m + 1u]);
        if (hi < head) l = m + 1u;
        else r = m;
    }
    return l < n && __ldg(&g_heads[2u * l]) <= head;
}

static __device__ __forceinline__ uint64_t fe9_head_be64(const fe9 &y)
{
    uint32_t u0 =  y.v[0]       | (y.v[1] << 29);
    uint32_t u1 = (y.v[1] >> 3) | (y.v[2] << 26);
    return ((uint64_t)__byte_perm(u0, 0u, 0x0123u) << 32)
         | (uint64_t)__byte_perm(u1, 0u, 0x0123u);
}

static __device__ __forceinline__ bool exp_step_digits_const(
    uint32_t d0,
    uint64_t frac,
    uint64_t err,
    const uint64_t *masks,
    uint32_t start,
    uint32_t end)
{
    if (frac > ~0ULL - err) return true;
    if (((masks[start] >> d0) & 1ULL) == 0ULL) return false;
    for (uint32_t i = start + 1u; i < end; i++) {
        uint32_t di = (uint32_t)__umul64hi(frac, 58ULL);
        frac *= 58ULL;
        err *= 58ULL;
        if (err >= (1ULL << 63) || frac > ~0ULL - err) return true;
        if (((masks[i] >> di) & 1ULL) == 0ULL) return false;
    }
    return true;
}

static __device__ __noinline__ bool exp_class_prefix_pass_short_one(
    uint64_t head,
    uint32_t idx,
    const ExpClassPrefix * __restrict__ g_cpref)
{
    ExpClassPrefix cp;
    if (idx < EXP_CONST_CPREF_MAX) {
        cp = d_sieve_cpref_c[idx];
    } else {
        cp = g_cpref[idx];
    }
    uint32_t check = cp.check_len;
    if (head >= (1ULL << 56)) {
        if (head == EXP_HEAD_LO_44) return true;
        if (cp.full_len >= 44u) return false;
        uint64_t plo = head * EXP_K43;
        uint64_t phi = __umul64hi(head, EXP_K43);
        uint32_t d0 = (uint32_t)(phi >> 54);
        uint64_t frac = (phi << 10) | (plo >> 54);
        uint32_t lim = check < 7u ? check : 7u;
        return exp_step_digits_const(d0, frac, EXP_ERR43, cp.masks, 0u, lim);
    }
    if ((cp.masks[0] & 1ULL) == 0ULL) return false;
    if (head < (1ULL << 48)) {
        if (cp.full_len >= 44u) return false;
        if (check >= 2u && (cp.masks[1] & 1ULL) == 0ULL) return false;
        return true;
    }
    if (head > EXP_HEAD_LO_Z1_43) {
        if (check <= 1u) return true;
        uint64_t plo = head * EXP_K43;
        uint64_t phi = __umul64hi(head, EXP_K43);
        uint32_t d0 = (uint32_t)(phi >> 54);
        uint64_t frac = (phi << 10) | (plo >> 54);
        uint32_t lim = check < 8u ? check : 8u;
        return exp_step_digits_const(d0, frac, EXP_ERR43_Z1, cp.masks, 1u, lim);
    }
    if (head == EXP_HEAD_LO_Z1_43) return true;
    if (cp.full_len >= 44u) return false;
    if (check <= 1u) return true;
    if (head > EXP_HEAD_LO_Z1_42) {
        uint64_t plo = head * EXP_K42;
        uint64_t phi = __umul64hi(head, EXP_K42);
        uint32_t d0 = (uint32_t)(phi >> 48);
        uint64_t frac = (phi << 16) | (plo >> 48);
        uint32_t lim = check < 7u ? check : 7u;
        return exp_step_digits_const(d0, frac, EXP_ERR42_Z1, cp.masks, 1u, lim);
    }
    if (head == EXP_HEAD_LO_Z1_42) return true;
    return cp.full_len < 43u;
}

static __device__ __forceinline__ bool exp_class_prefix_pass_const(
    uint64_t head,
    uint32_t n_cpref)
{
    if (head > EXP_HEAD_LO_44) {
        if (n_cpref == 1u && (d_sieve_cpref_c[0].masks[0] & EXP_D0_44_MASK) == 0ULL) {
            return false;
        }
        /* 44-char fast path (93.6% of keys). Compute d0/frac once across all patterns. */
        uint64_t plo = head * EXP_K44;
        uint64_t phi = __umul64hi(head, EXP_K44);
        uint32_t d0 = (uint32_t)(phi >> 59);
        uint64_t frac = (phi << 5) | (plo >> 59);
        for (uint32_t p = 0u; p < n_cpref; p++) {
            const uint64_t *masks = d_sieve_cpref_c[p].masks;
            if ((masks[0] & EXP_D0_44_MASK) == 0ULL) continue;
            if (exp_step_digits_const(d0, frac, EXP_ERR44, masks, 0u, d_sieve_cpref_c[p].check_len)) {
                return true;
            }
        }
        return false;
    }
    for (uint32_t p = 0u; p < n_cpref; p++) {
        if (exp_class_prefix_pass_short_one(head, p, nullptr)) return true;
    }
    return false;
}

static __device__ __noinline__ bool exp_class_prefix_pass_global(
    uint64_t head,
    const ExpClassPrefix * __restrict__ g_cpref,
    uint32_t n_cpref)
{
    if (head > EXP_HEAD_LO_44) {
        uint64_t plo = head * EXP_K44;
        uint64_t phi = __umul64hi(head, EXP_K44);
        uint32_t d0 = (uint32_t)(phi >> 59);
        uint64_t frac = (phi << 5) | (plo >> 59);
        for (uint32_t p = 0u; p < n_cpref; p++) {
            ExpClassPrefix cp = g_cpref[p];
            if ((cp.masks[0] & EXP_D0_44_MASK) == 0ULL) continue;
            if (exp_step_digits_const(d0, frac, EXP_ERR44, cp.masks, 0u, cp.check_len)) {
                return true;
            }
        }
        return false;
    }
    for (uint32_t p = 0u; p < n_cpref; p++) {
        if (exp_class_prefix_pass_short_one(head, p, g_cpref)) return true;
    }
    return false;
}

static __device__ __forceinline__ bool exp_class_tail_matches_res(
    uint32_t r,
    uint32_t n_csuf,
    const ExpClassSuffix * __restrict__ g_csuf)
{
    uint32_t d0 = r % 58u; r /= 58u;
    uint32_t d1 = r % 58u; r /= 58u;
    uint32_t d2 = r % 58u;
    uint32_t d3 = r / 58u;
    if (n_csuf <= EXP_CONST_CSUF_MAX) {
        for (uint32_t i = 0u; i < n_csuf; i++) {
            uint32_t len = d_sieve_csuf_c[i].len;
            if (((d_sieve_csuf_c[i].masks[0] >> d0) & 1ULL) == 0ULL) continue;
            if (len >= 2u && ((d_sieve_csuf_c[i].masks[1] >> d1) & 1ULL) == 0ULL) continue;
            if (len >= 3u && ((d_sieve_csuf_c[i].masks[2] >> d2) & 1ULL) == 0ULL) continue;
            if (len >= 4u && ((d_sieve_csuf_c[i].masks[3] >> d3) & 1ULL) == 0ULL) continue;
            return true;
        }
    } else {
        for (uint32_t i = 0u; i < n_csuf; i++) {
            ExpClassSuffix cs = g_csuf[i];
            if (((cs.masks[0] >> d0) & 1ULL) == 0ULL) continue;
            if (cs.len >= 2u && ((cs.masks[1] >> d1) & 1ULL) == 0ULL) continue;
            if (cs.len >= 3u && ((cs.masks[2] >> d2) & 1ULL) == 0ULL) continue;
            if (cs.len >= 4u && ((cs.masks[3] >> d3) & 1ULL) == 0ULL) continue;
            return true;
        }
    }
    return false;
}

static __device__ __noinline__ bool exp_class_tail_pass(
    fe9 y,
    const ExpClassSuffix * __restrict__ g_csuf)
{
    uint32_t u[8];
    fe9_to_u32x8(u, y);

    uint64_t w0 = ((uint64_t)__byte_perm(u[0], 0u, 0x0123u) << 32)
                | (uint64_t)__byte_perm(u[1], 0u, 0x0123u);
    uint64_t w1 = ((uint64_t)__byte_perm(u[2], 0u, 0x0123u) << 32)
                | (uint64_t)__byte_perm(u[3], 0u, 0x0123u);
    uint64_t w2 = ((uint64_t)__byte_perm(u[4], 0u, 0x0123u) << 32)
                | (uint64_t)__byte_perm(u[5], 0u, 0x0123u);
    uint64_t w3 = ((uint64_t)__byte_perm(u[6], 0u, 0x0123u) << 32)
                | (uint64_t)__byte_perm(u[7], 0u, 0x0123u);

    uint64_t p32  = d_sieve_hdr.ctail_pow[0];
    uint64_t p64  = d_sieve_hdr.ctail_pow[1];
    uint64_t p128 = d_sieve_hdr.ctail_pow[2];
    uint64_t p192 = d_sieve_hdr.ctail_pow[3];

    uint64_t lo = w3;
    uint64_t hi = 0ULL;
    uint64_t plo, phi;
    plo = w0 * p192; phi = __umul64hi(w0, p192);
    lo += plo; hi += phi + (lo < plo ? 1ULL : 0ULL);
    plo = w1 * p128; phi = __umul64hi(w1, p128);
    lo += plo; hi += phi + (lo < plo ? 1ULL : 0ULL);
    plo = w2 * p64; phi = __umul64hi(w2, p64);
    lo += plo; hi += phi + (lo < plo ? 1ULL : 0ULL);

    uint64_t folded = hi * p64 + (lo >> 32) * p32 + (lo & 0xffffffffULL);
    uint64_t mod = d_sieve_hdr.ctail_modulus;
    uint64_t q = __umul64hi(folded, d_ctail_recip);
    uint64_t rem = folded - q * mod;
    if (rem >= mod) rem -= mod;
    uint32_t r0 = (uint32_t)rem;

    uint32_t n_csuf = d_sieve_hdr.n_class_suffixes;
    if (exp_class_tail_matches_res(r0, n_csuf, g_csuf)) return true;
    uint32_t r1 = r0 + 128u;
    uint32_t m32 = (uint32_t)mod;
    if (r1 >= m32) r1 %= m32;
    return exp_class_tail_matches_res(r1, n_csuf, g_csuf);
}

template<int MODE>
static __device__ __forceinline__ bool exp_sieve_pass(
    const fe9 &y,
    const uint64_t * __restrict__ g_heads,
    const uint32_t * __restrict__ g_residues,
    const ExpClassPrefix * __restrict__ g_cpref,
    const ExpClassSuffix * __restrict__ g_csuf)
{
    if (MODE == 0) {
        /* Prefix-only with <= EXP_CONST_HEADS_MAX head ranges. */
        uint64_t head = fe9_head_be64(y);
        uint32_t nh = d_sieve_hdr.n_heads;
        for (uint32_t i = 0u; i < nh; i++) {
            uint64_t lo = d_sieve_heads_c[2u * i];
            uint64_t hi = d_sieve_heads_c[2u * i + 1u];
            if (head - lo <= hi - lo) return true;
        }
        return false;
    } else if (MODE == 1) {
        /* Suffix-only: top byte of y is bits 16..22 of limb 8. */
        uint32_t low = y.v[8] >> 16;
        uint64_t bits = (low < 64u) ? d_sieve_hdr.tail_low_lo : d_sieve_hdr.tail_low_hi;
        if (((bits >> (low & 63u)) & 1ULL) != 0ULL) {
            return exp_tail_residue_pass(y, g_residues);
        }
        return false;
    } else if (MODE == 2) {
        /* Class-prefix-only with <= EXP_CONST_CPREF_MAX patterns. */
        uint64_t head = fe9_head_be64(y);
        return exp_class_prefix_pass_const(head, d_sieve_hdr.n_class_prefixes);
    } else {
        if (d_sieve_hdr.pass_all) return true;
        uint32_t nh = d_sieve_hdr.n_heads;
        uint32_t ncp = d_sieve_hdr.n_class_prefixes;
        if (nh > 0u || ncp > 0u) {
            uint64_t head = fe9_head_be64(y);
            if (nh > 0u) {
                if (nh <= EXP_CONST_HEADS_MAX) {
                    for (uint32_t i = 0u; i < nh; i++) {
                        uint64_t lo = d_sieve_heads_c[2u * i];
                        uint64_t hi = d_sieve_heads_c[2u * i + 1u];
                        if (head - lo <= hi - lo) return true;
                    }
                } else if (exp_heads_bsearch(head, g_heads, nh)) {
                    return true;
                }
            }
            if (ncp > 0u) {
                if (ncp <= EXP_CONST_CPREF_MAX) {
                    if (exp_class_prefix_pass_const(head, ncp)) return true;
                } else if (exp_class_prefix_pass_global(head, g_cpref, ncp)) {
                    return true;
                }
            }
        }
        if (d_sieve_hdr.has_tail) {
            uint32_t low = y.v[8] >> 16;
            uint64_t bits = (low < 64u) ? d_sieve_hdr.tail_low_lo : d_sieve_hdr.tail_low_hi;
            if (((bits >> (low & 63u)) & 1ULL) != 0ULL) {
                if (exp_tail_residue_pass(y, g_residues)) return true;
            }
        }
        if (d_sieve_hdr.n_class_suffixes > 0u) {
            uint32_t low = y.v[8] >> 16;
            uint64_t bits = (low < 64u) ? d_sieve_hdr.ctail_low_lo : d_sieve_hdr.ctail_low_hi;
            if (((bits >> (low & 63u)) & 1ULL) != 0ULL) {
                if (exp_class_tail_pass(y, g_csuf)) return true;
            }
        }
        return false;
    }
}

static __device__ bool exp_base58_check_match_masks_32_words(
    const uint state[8],
    const ExpPatternMasks * __restrict__ g_pats)
{
    ulong in_leading_0s = 0UL;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ulong lz_bytes = (ulong)((unsigned)__clz((int)state[i]) >> 3);
        in_leading_0s += lz_bytes;
        if (lz_bytes != 4UL) break;
    }

    ulong R1div = 656356768UL;
    ulong intermediate[9] = {0};
    for (ulong i = 0UL; i < 8UL; i++)
        for (ulong j = 0UL; j < 8UL; j++)
            intermediate[j + 1UL] += (ulong)state[i] * (ulong)enc_table_32[i][j];

    for (ulong i = 8UL; i > 0UL; i--) {
        intermediate[i - 1UL] += (intermediate[i] / R1div);
        intermediate[i] %= R1div;
    }

    uint8_t raw_base58[45];
    ulong limbs_done = 0UL;
    #define EXP_EMIT_LIMB(L) do { \
        uint v = (uint)intermediate[(L)]; \
        raw_base58[5UL*(L) + 4UL] = (uint8_t)((v / 1U) % 58U); \
        raw_base58[5UL*(L) + 3UL] = (uint8_t)((v / 58U) % 58U); \
        raw_base58[5UL*(L) + 2UL] = (uint8_t)((v / 3364U) % 58U); \
        raw_base58[5UL*(L) + 1UL] = (uint8_t)((v / 195112U) % 58U); \
        raw_base58[5UL*(L) + 0UL] = (uint8_t)(v / 11316496U); \
    } while (0)
    #define EXP_ENSURE_LIMB(L) do { \
        while (limbs_done <= (L)) { EXP_EMIT_LIMB(limbs_done); limbs_done++; } \
    } while (0)

    EXP_ENSURE_LIMB(0UL);

    ulong raw_leading_0s = 0UL;
    while (raw_leading_0s < 45UL) {
        if (raw_leading_0s / 5UL >= limbs_done)
            EXP_ENSURE_LIMB(raw_leading_0s / 5UL);
        if (raw_base58[raw_leading_0s])
            break;
        raw_leading_0s++;
    }

    ulong skip = raw_leading_0s - in_leading_0s;
    ulong encoded_length = 45UL - skip;

    uint32_t n_pat = d_exp_n_patterns;
    if (n_pat == 0u) return true;

    for (uint32_t pi = 0u; pi < n_pat; pi++) {
        if ((d_exp_active_mask & (1ULL << pi)) == 0ULL) continue;
        uint8_t plen = __ldg(&g_pats[pi].prefix_len);
        uint8_t slen = __ldg(&g_pats[pi].suffix_len);
        if ((ulong)plen > encoded_length || (ulong)slen > encoded_length) continue;

        bool ok = true;
        for (ulong i = 0UL; i < (ulong)plen; i++) {
            ulong rb_idx = skip + i;
            EXP_ENSURE_LIMB(rb_idx / 5UL);
            uint64_t m = __ldg(&g_pats[pi].prefix_masks[i]);
            if (((m >> raw_base58[rb_idx]) & 1ULL) == 0ULL) {
                ok = false;
                break;
            }
        }
        if (ok && slen > 0u) {
            ulong tail_start = skip + encoded_length - (ulong)slen;
            ulong last_limb = (skip + encoded_length - 1UL) / 5UL;
            EXP_ENSURE_LIMB(last_limb);
            for (ulong i = 0UL; i < (ulong)slen; i++) {
                uint64_t m = __ldg(&g_pats[pi].suffix_masks[i]);
                if (((m >> raw_base58[tail_start + i]) & 1ULL) == 0ULL) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) return true;
    }

    #undef EXP_EMIT_LIMB
    #undef EXP_ENSURE_LIMB
    return false;
}

static __device__ __noinline__ bool exp_verify_both_signs(
    fe9 y,
    const ExpPatternMasks * __restrict__ g_pats)
{
    uint32_t u[8];
    fe9_to_u32x8(u, y);
    uint pk_words[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        pk_words[k] = __byte_perm(u[k], 0u, 0x0123u);
    }
    if (exp_base58_check_match_masks_32_words(pk_words, g_pats)) return true;
    pk_words[7] |= 0x80u;
    return exp_base58_check_match_masks_32_words(pk_words, g_pats);
}

static __device__ __noinline__ void exp_derive_c0(
    uint8_t c0[32],
    const uint8_t *host_seed,
    uint64_t idx)
{
    CUDA_SHA256_CTX ctx;
    cuda_sha256_init(&ctx);
    cuda_sha256_update(&ctx, (const BYTE *)host_seed, 32);
    cuda_sha256_update(&ctx, (const BYTE *)&idx, 8);
    cuda_sha256_final(&ctx, (BYTE *)c0);
    c0[31] &= 0x0fu;
    c0[31] |= 0x08u;
}

static __device__ __noinline__ void exp_record_match(
    uint8_t *out,
    const uint8_t *host_seed,
    uint64_t idx,
    uint64_t sweep_num,
    int64_t offset)
{
    if (atomicMax(&exp_done, 1) != 0) return;

    uint8_t centre[32];
    exp_derive_c0(centre, host_seed, idx);

    uint64_t carry = sweep_num * (uint64_t)(2 * EXP_PAIRS + 1);
    for (int i = 0; i < 32 && carry > 0ULL; i++) {
        uint64_t sum = (uint64_t)centre[i] + (carry & 0xffULL);
        centre[i] = (uint8_t)(sum & 0xffULL);
        carry = (carry >> 8) + (sum >> 8);
    }

    for (int i = 0; i < 32; i++) out[i] = centre[i];
    memcpy(out + 32, &offset, 8);
}

static __device__ __noinline__ void exp_init_centre(
    const uint8_t *host_seed,
    uint64_t idx,
    fe9 *my_centre)
{
    uint8_t c0[32];
    exp_derive_c0(c0, host_seed, idx);

    ge9_p3 C;
    ge9_scalarmult_base(C, c0);
    fe9 zinv, cx, cy, cxinv, cyinv;
    fe9_invert(zinv, C.Z);
    fe9_mul(cx, C.X, zinv);
    fe9_mul(cy, C.Y, zinv);
    fe9_invert(cxinv, cx);
    fe9_invert(cyinv, cy);

    my_centre[0] = cx;
    my_centre[1] = cy;
    my_centre[2] = cxinv;
    my_centre[3] = cyinv;
}

static __device__ __noinline__ void exp_step_and_invert(
    fe9 *my_centre,
    const ExpStride *d_stride,
    const fe9 *d_prod)
{
    fe9 cx    = my_centre[0];
    fe9 cy    = my_centre[1];
    fe9 cxinv = my_centre[2];
    fe9 cyinv = my_centre[3];

    fe9 u_yinv, u_xx_y, w_x;
    fe9_mul(u_yinv, cx, cyinv);
    fe9_mul(u_xx_y, cxinv, cyinv);
    fe9_sq(w_x, cyinv);
    fe9_canonical_slow(u_yinv);
    fe9_canonical_slow(u_xx_y);
    fe9_canonical_slow(w_x);
    my_centre[4] = u_yinv;
    my_centre[5] = u_xx_y;
    my_centre[6] = w_x;

    fe9 sx   = d_stride->sx;
    fe9 sy   = d_stride->sy;
    fe9 sdxy = d_stride->sdxy;

    fe9 xy, k, one, kp, km, t0, t1, xn, yn;
    fe9_one(one);
    fe9_mul(xy, cx, cy);
    fe9_mul(k, xy, sdxy);
    fe9_add(kp, one, k);
    fe9_sub(km, one, k);

    fe9_mul(t0, cx, sy);
    fe9_mul(t1, cy, sx);
    fe9_add(xn, t0, t1);

    fe9_mul(t0, cy, sy);
    fe9_mul(t1, cx, sx);
    fe9_add(yn, t0, t1);

    fe9 p0, p1, p2, p3, p4, acc;
    p0 = *d_prod;
    fe9_mul(p1, p0, kp);
    fe9_mul(p2, p1, km);
    fe9_mul(p3, p2, xn);
    fe9_mul(p4, p3, yn);

    fe9_invert(acc, p4);

    fe9 yn_inv, xn_inv, km_inv, kp_inv, prod_inv, inv;
    fe9_mul(yn_inv, acc, p3); fe9_mul(acc, acc, yn);
    fe9_mul(xn_inv, acc, p2); fe9_mul(acc, acc, xn);
    fe9_mul(km_inv, acc, p1); fe9_mul(acc, acc, km);
    fe9_mul(kp_inv, acc, p0); fe9_mul(prod_inv, acc, kp);

    fe9_mul(inv, prod_inv, cx);
    my_centre[7] = inv;

    fe9 ncx, ncy, ncxinv, ncyinv;
    fe9_mul(ncx, xn, kp_inv);
    fe9_mul(ncy, yn, km_inv);
    fe9_mul(ncxinv, kp, xn_inv);
    fe9_mul(ncyinv, km, yn_inv);

    my_centre[0] = ncx;
    my_centre[1] = ncy;
    my_centre[2] = ncxinv;
    my_centre[3] = ncyinv;
}

static __device__ __forceinline__ void store_before(
    uint32_t * __restrict__ base_warp,
    int pair,
    int lane,
    const fe9 &v)
{
    #pragma unroll
    for (int k = 0; k < 9; k++) {
        base_warp[(pair * 9 + k) * 32 + lane] = v.v[k];
    }
}

static __device__ __forceinline__ void load_before(
    const uint32_t * __restrict__ base_warp,
    int pair,
    int lane,
    fe9 &v)
{
    #pragma unroll
    for (int k = 0; k < 9; k++) {
        v.v[k] = __ldcs(&base_warp[(pair * 9 + k) * 32 + lane]);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ void tc_mma_u8(
    uint32_t &d0, uint32_t &d1, uint32_t &d2, uint32_t &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

static __device__ __forceinline__ void tc_pack_chunk(
    uint2 &w_out, uint32_t &c_out,
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3)
{
    uint64_t s_lo = (uint64_t)p0 + ((uint64_t)p1 << 16);
    uint32_t t2 = p2 + (uint32_t)(s_lo >> 32);
    uint64_t s_hi = (uint64_t)t2 + ((uint64_t)p3 << 16);
    w_out = make_uint2((uint32_t)s_lo, (uint32_t)s_hi);
    c_out = (uint32_t)(s_hi >> 32);
}

/* Fold 4 64-bit chunks (q0..q3) + 4 14-bit carries (c0..c3) directly into redundant fe9. */
static __device__ __forceinline__ void fe9_from_u2x4_carries(
    fe9 &r, const uint2 q0, const uint2 q1, const uint2 q2, const uint2 q3,
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3)
{
    uint32_t b255 = q3.y >> 31;
    r.v[0] = (q0.x & FE9_M29) + b255 * 19u + c3 * 38u;
    r.v[1] = ((q0.x >> 29) | (q0.y <<  3)) & FE9_M29;
    r.v[2] = (((q0.y >> 26) | (q1.x <<  6)) & FE9_M29) + (c0 << 6);
    r.v[3] = ((q1.x >> 23) | (q1.y <<  9)) & FE9_M29;
    r.v[4] = (((q1.y >> 20) | (q2.x << 12)) & FE9_M29) + (c1 << 12);
    r.v[5] = ((q2.x >> 17) | (q2.y << 15)) & FE9_M29;
    r.v[6] = (((q2.y >> 14) | (q3.x << 18)) & FE9_M29) + ((c2 & 0x7ffu) << 18);
    r.v[7] = (((q3.x >> 11) | (q3.y << 21)) & FE9_M29) + (c2 >> 11);
    r.v[8] =  (q3.y >>  8) & FE9_M23;
}

static __device__ __forceinline__ void store_tc_A(
    uint4 s_A[3][2][EXP_THREADS],
    uint2 s_tmp[EXP_THREADS / 32][4][36],
    int slot, int warp_id, int tx, int lane,
    const fe9 &val)
{
    uint32_t u[8];
    fe9_to_u32x8(u, val);
    s_tmp[warp_id][0][lane] = make_uint2(u[0], u[1]);
    s_tmp[warp_id][1][lane] = make_uint2(u[2], u[3]);
    s_tmp[warp_id][2][lane] = make_uint2(u[4], u[5]);
    s_tmp[warp_id][3][lane] = make_uint2(u[6], u[7]);
    tc_syncwarp(warp_id);

    int g = lane >> 2;
    int kg = lane & 3;
    auto get_word = [&](int row, int w) -> uint32_t {
        uint2 p = s_tmp[warp_id][w >> 1][row];
        return (w & 1) ? p.y : p.x;
    };
    s_A[slot][0][tx] = make_uint4(
        get_word(g, kg), get_word(g + 8, kg),
        get_word(g, kg + 4), get_word(g + 8, kg + 4));
    s_A[slot][1][tx] = make_uint4(
        get_word(g + 16, kg), get_word(g + 24, kg),
        get_word(g + 16, kg + 4), get_word(g + 24, kg + 4));
    tc_syncwarp(warp_id);
}

/* Compute u = u_yinv*q.yinv - u_xx_y*q.xx_y and w = q.x_yy - w_x*q.x via INT8 Tensor Cores. */
static __device__ __forceinline__ void tc_compute_u_w(
    fe9 &u_out, fe9 &w_out,
    const uint4 s_A[3][2][EXP_THREADS],
    uint2 s_tmp[EXP_THREADS / 32][4][36],
    uint32_t s_car[EXP_THREADS / 32][4][40],
    const ExpTcPairB &qb,
    int warp_id, int tx, int lane)
{
    int g  = lane >> 2;
    int t4 = lane & 3;

    /* Part 1: u = u_yinv * q.yinv + u_xx_y * (-q.xx_y) (fused in TC accumulators). */
    uint4 a0 = s_A[0][0][tx], a1 = s_A[1][0][tx];
    uint4 b0 = s_A[0][1][tx], b1 = s_A[1][1][tx];
    uint32_t pA0[4], pB0[4], pA1[4], pB1[4];
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        uint2 by = __ldg(&qb.yinv.tile[t][lane]);
        uint2 bx = __ldg(&qb.neg_xx_y.tile[t][lane]);
        uint32_t d0, d1, d2, d3, e0, e1, e2, e3;
        tc_mma_u8(d0, d1, d2, d3, a0.x, a0.y, a0.z, a0.w, by.x, by.y, 0u, 0u, 0u, 0u);
        tc_mma_u8(d0, d1, d2, d3, a1.x, a1.y, a1.z, a1.w, bx.x, bx.y, d0, d1, d2, d3);
        tc_mma_u8(e0, e1, e2, e3, b0.x, b0.y, b0.z, b0.w, by.x, by.y, 0u, 0u, 0u, 0u);
        tc_mma_u8(e0, e1, e2, e3, b1.x, b1.y, b1.z, b1.w, bx.x, bx.y, e0, e1, e2, e3);
        pA0[t] = d0 + (d1 << 8);
        pB0[t] = d2 + (d3 << 8);
        pA1[t] = e0 + (e1 << 8);
        pB1[t] = e2 + (e3 << 8);
    }

    uint2 wu; uint32_t cu;
    tc_pack_chunk(wu, cu, pA0[0], pA0[1], pA0[2], pA0[3]);
    s_tmp[warp_id][t4][g     ] = wu; s_car[warp_id][t4][g     ] = cu;
    tc_pack_chunk(wu, cu, pB0[0], pB0[1], pB0[2], pB0[3]);
    s_tmp[warp_id][t4][g +  8] = wu; s_car[warp_id][t4][g +  8] = cu;
    tc_pack_chunk(wu, cu, pA1[0], pA1[1], pA1[2], pA1[3]);
    s_tmp[warp_id][t4][g + 16] = wu; s_car[warp_id][t4][g + 16] = cu;
    tc_pack_chunk(wu, cu, pB1[0], pB1[1], pB1[2], pB1[3]);
    s_tmp[warp_id][t4][g + 24] = wu; s_car[warp_id][t4][g + 24] = cu;
    tc_syncwarp(warp_id);
    fe9_from_u2x4_carries(
        u_out,
        s_tmp[warp_id][0][lane], s_tmp[warp_id][1][lane],
        s_tmp[warp_id][2][lane], s_tmp[warp_id][3][lane],
        s_car[warp_id][0][lane], s_car[warp_id][1][lane],
        s_car[warp_id][2][lane], s_car[warp_id][3][lane]);

    /* Part 2: w = q.x_yy + w_x * (-q.x) (q.x_yy bytes folded into initial mma accumulators). */
    uint4 c0 = s_A[2][0][tx], c1 = s_A[2][1][tx];
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        uint2 bnx = __ldg(&qb.neg_x.tile[t][lane]);
        uint2 xc  = __ldg(&qb.x_yy_c[t][t4]);
        uint32_t d0, d1, d2, d3, e0, e1, e2, e3;
        tc_mma_u8(d0, d1, d2, d3, c0.x, c0.y, c0.z, c0.w, bnx.x, bnx.y, xc.x, xc.y, xc.x, xc.y);
        tc_mma_u8(e0, e1, e2, e3, c1.x, c1.y, c1.z, c1.w, bnx.x, bnx.y, xc.x, xc.y, xc.x, xc.y);
        pA0[t] = d0 + (d1 << 8);
        pB0[t] = d2 + (d3 << 8);
        pA1[t] = e0 + (e1 << 8);
        pB1[t] = e2 + (e3 << 8);
    }
    tc_syncwarp(warp_id);
    tc_pack_chunk(wu, cu, pA0[0], pA0[1], pA0[2], pA0[3]);
    s_tmp[warp_id][t4][g     ] = wu; s_car[warp_id][t4][g     ] = cu;
    tc_pack_chunk(wu, cu, pB0[0], pB0[1], pB0[2], pB0[3]);
    s_tmp[warp_id][t4][g +  8] = wu; s_car[warp_id][t4][g +  8] = cu;
    tc_pack_chunk(wu, cu, pA1[0], pA1[1], pA1[2], pA1[3]);
    s_tmp[warp_id][t4][g + 16] = wu; s_car[warp_id][t4][g + 16] = cu;
    tc_pack_chunk(wu, cu, pB1[0], pB1[1], pB1[2], pB1[3]);
    s_tmp[warp_id][t4][g + 24] = wu; s_car[warp_id][t4][g + 24] = cu;
    tc_syncwarp(warp_id);
    fe9_from_u2x4_carries(
        w_out,
        s_tmp[warp_id][0][lane], s_tmp[warp_id][1][lane],
        s_tmp[warp_id][2][lane], s_tmp[warp_id][3][lane],
        s_car[warp_id][0][lane], s_car[warp_id][1][lane],
        s_car[warp_id][2][lane], s_car[warp_id][3][lane]);
}

#else

static __device__ __forceinline__ void store_smem_fe(
    uint32_t s[3][9][EXP_THREADS], int slot, int tx, const fe9 &v)
{
    #pragma unroll
    for (int k = 0; k < 9; k++) s[slot][k][tx] = v.v[k];
}

static __device__ __forceinline__ void load_smem_fe(
    const uint32_t s[3][9][EXP_THREADS], int slot, int tx, fe9 &v)
{
    #pragma unroll
    for (int k = 0; k < 9; k++) v.v[k] = s[slot][k][tx];
}

#endif

struct ExpWarpState {
    unsigned long long start_ns;
    uint64_t sweep_num;
    uint64_t attempts;
    uint32_t watchdog;
};

template<int SIEVE_MODE>
static __global__ void __launch_bounds__(EXP_THREADS, EXP_MIN_BLOCKS)
vanity_expanded_search(
    const uint8_t * __restrict__ host_seed,
    uint8_t * __restrict__ out,
    const fe9 * __restrict__ d_rr,
    const ExpNumEntry * __restrict__ d_num,
    const ExpTcPairB * __restrict__ d_tc,
    const ExpStride * __restrict__ d_stride,
    uint32_t * __restrict__ d_before,
    fe9 * __restrict__ d_centre,
    const uint64_t * __restrict__ g_heads,
    const uint32_t * __restrict__ g_residues,
    const ExpClassPrefix * __restrict__ g_cpref,
    const ExpClassSuffix * __restrict__ g_csuf,
    const ExpPatternMasks * __restrict__ g_pats,
    unsigned long long max_ns)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 s_A[3][2][EXP_THREADS];
    __shared__ uint2 s_tmp[EXP_THREADS / 32][4][36];
    __shared__ uint32_t s_car[EXP_THREADS / 32][4][40];
    (void)d_num;
#else
    __shared__ uint32_t s_c[3][9][EXP_THREADS];
    (void)d_tc;
#endif
    __shared__ ExpWarpState s_state[EXP_THREADS / 32];

    const int tx = threadIdx.x;
    const int warp_id = tx >> 5;
    const int lane = tx & 31;
    uint32_t *my_before = d_before +
        (((uint64_t)blockIdx.x * blockDim.x + (uint64_t)tx) >> 5) *
        ((size_t)EXP_PAIRS * 9u * 32u);

    {
        uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + (uint64_t)tx;
        exp_init_centre(host_seed, idx, d_centre + idx * 8u);
    }

    if (lane == 0) {
        s_state[warp_id].start_ns = exp_wall_ns();
        s_state[warp_id].sweep_num = 0ULL;
        s_state[warp_id].attempts = 0ULL;
        s_state[warp_id].watchdog = 1u;
    }
    __syncwarp();

    for (;;) {
        int stop = 0;
        if (lane == 0) {
            uint32_t wd = s_state[warp_id].watchdog - 1u;
            if (wd == 0u) {
                wd = 8u;
                if (atomicMax(&exp_done, 0) == 1 ||
                    exp_wall_ns() - s_state[warp_id].start_ns >= max_ns) {
                    stop = 1;
                }
            }
            s_state[warp_id].watchdog = wd;
        }
        if (__shfl_sync(0xffffffffu, stop, 0)) {
            if (lane == 0) {
                atomicAdd(&exp_count, s_state[warp_id].attempts * 32ULL);
            }
            return;
        }

        /* Phase-stagger warps on sweep 0 so forward writes and backward reads
           interleave across warps instead of spiking GDDR6X write bandwidth. */
        int n_pairs = EXP_PAIRS;
        if (s_state[warp_id].sweep_num == 0ULL && EXP_PAIRS >= 16) {
            uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + (uint64_t)tx) >> 5;
            n_pairs = EXP_PAIRS - (int)((warp & 7ULL) * (EXP_PAIRS / 8));
        }

        /* Compute rr1 = (cx * cyinv)^2 for the forward pass. */
        fe9 rr1;
        {
            uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + (uint64_t)tx;
            fe9 *my_centre = d_centre + idx * 8u;
            fe9 cx = my_centre[0];
            fe9 cyinv = my_centre[3];
            fe9 r1;
            fe9_mul(r1, cx, cyinv);
            fe9_sq(rr1, r1);
        }

        /* Forward pass: prefix products of D_i = rr1 - q.rr. */
        fe9 prod;
        fe9_one(prod);
        for (int i = 0; i < n_pairs; i++) {
            store_before(my_before, i, lane, prod);
            fe9 q_rr = d_rr[i];
            fe9 d;
            fe9_sub_2p(d, rr1, q_rr);
            fe9_mul(prod, prod, d);
        }

        /* Advance centre + single batch invert; stash constants in smem. */
        fe9 inv;
        {
            uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + (uint64_t)tx;
            fe9 *my_centre = d_centre + idx * 8u;
            my_centre[7] = prod;
            exp_step_and_invert(my_centre, d_stride, &my_centre[7]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            store_tc_A(s_A, s_tmp, 0, warp_id, tx, lane, my_centre[4]);
            store_tc_A(s_A, s_tmp, 1, warp_id, tx, lane, my_centre[5]);
            store_tc_A(s_A, s_tmp, 2, warp_id, tx, lane, my_centre[6]);
#else
            store_smem_fe(s_c, 0, tx, my_centre[4]);
            store_smem_fe(s_c, 1, tx, my_centre[5]);
            store_smem_fe(s_c, 2, tx, my_centre[6]);
#endif
            inv = my_centre[7];
        }

        /* Backward pass: peel 1/D_i, compute y(C +- i*B), sieve & verify. */
        bool found_hit = false;
        int64_t found_offset = 0;

        for (int i = n_pairs - 1; i >= 0; i--) {
            fe9 r_inv;
            {
                fe9 before;
                load_before(my_before, i, lane, before);
                fe9_mul(r_inv, inv, before);
            }
            {
                fe9 q_rr = d_rr[i];
                fe9 d;
                fe9_sub_2p(d, rr1, q_rr);
                fe9_mul(inv, inv, d);
            }

            fe9 u, w;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            tc_compute_u_w(u, w, s_A, s_tmp, s_car, d_tc[i], warp_id, tx, lane);
#else
            {
                fe9 c0, qf, m1, m2;
                load_smem_fe(s_c, 0, tx, c0);
                qf = d_num[i].yinv;
                fe9_mul(m1, c0, qf);
                load_smem_fe(s_c, 1, tx, c0);
                qf = d_num[i].xx_y;
                fe9_mul(m2, c0, qf);
                fe9_sub_2p(u, m1, m2);
            }
            {
                fe9 c2, qf, m3;
                load_smem_fe(s_c, 2, tx, c2);
                qf = d_num[i].x;
                fe9_mul(m3, c2, qf);
                qf = d_num[i].x_yy;
                fe9_sub_2p(w, qf, m3);
            }
#endif

            fe9 num_p, num_m;
            fe9_add_raw(num_p, u, w);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            fe9_sub_2p(num_m, u, w);
#else
            fe9_sub_4p(num_m, u, w);
#endif

            {
                fe9 yp;
                fe9_mul(yp, num_p, r_inv);
                fe9_canonical(yp);
                if (exp_sieve_pass<SIEVE_MODE>(yp, g_heads, g_residues, g_cpref, g_csuf)) {
                    if (exp_verify_both_signs(yp, g_pats)) {
                        found_hit = true;
                        found_offset = (int64_t)(i + 1);
                    }
                }
            }
            {
                fe9 ym;
                fe9_mul(ym, num_m, r_inv);
                fe9_canonical(ym);
                if (!found_hit && exp_sieve_pass<SIEVE_MODE>(ym, g_heads, g_residues, g_cpref, g_csuf)) {
                    if (exp_verify_both_signs(ym, g_pats)) {
                        found_hit = true;
                        found_offset = -(int64_t)(i + 1);
                    }
                }
            }

            if (__builtin_expect(__any_sync(0xffffffffu, found_hit), 0)) {
                break;
            }
        }

        uint64_t sweep_keys = (uint64_t)(2 * n_pairs) * d_sieve_hdr.keys_per_y;
        if (__builtin_expect(__any_sync(0xffffffffu, found_hit), 0)) {
            if (found_hit) {
                uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + (uint64_t)tx;
                exp_record_match(out, host_seed, idx, s_state[warp_id].sweep_num, found_offset);
            }
            if (lane == 0) {
                atomicAdd(&exp_count, (s_state[warp_id].attempts + sweep_keys) * 32ULL);
            }
            return;
        }

        if (lane == 0) {
            s_state[warp_id].sweep_num += 1ULL;
            s_state[warp_id].attempts += sweep_keys;
        }
        __syncwarp();
    }
}

// ─── host context ────────────────────────────────────────────────────────────

typedef struct {
    int device_id;
    cudaStream_t stream;
    int num_blocks;
    int num_threads;
    int sieve_mode;
    unsigned long long target_ns;
    uint8_t *d_seed;
    uint8_t *d_out;
    fe9 *d_rr;
    ExpNumEntry *d_num;
    ExpTcPairB *d_tc;
    ExpStride *d_stride;
    uint32_t *d_before;
    fe9 *d_centre;
    ExpPatternMasks *d_pats;
    uint64_t *d_heads;
    size_t d_heads_cap;
    uint32_t *d_residues;
    size_t d_residues_cap;
    ExpClassPrefix *d_cpref;
    size_t d_cpref_cap;
    ExpClassSuffix *d_csuf;
    size_t d_csuf_cap;
} GpuExpandedCtx;

static int exp_one_wave_blocks(int nthreads, int sms)
{
    cudaFuncSetAttribute(vanity_expanded_search<0>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(vanity_expanded_search<1>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(vanity_expanded_search<2>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(vanity_expanded_search<3>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    int bps0 = 0, bps1 = 0, bps2 = 0, bps3 = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps0, vanity_expanded_search<0>, nthreads, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps1, vanity_expanded_search<1>, nthreads, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps2, vanity_expanded_search<2>, nthreads, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps3, vanity_expanded_search<3>, nthreads, 0);
    int bps = bps0;
    if (bps1 > 0 && (bps == 0 || bps1 < bps)) bps = bps1;
    if (bps2 > 0 && (bps == 0 || bps2 < bps)) bps = bps2;
    if (bps3 > 0 && (bps == 0 || bps3 < bps)) bps = bps3;
    if (bps < 1) bps = 1;
    return bps * sms;
}

extern "C" void* gpu_expanded_init(
    int id,
    const uint8_t *patterns,
    uint64_t patterns_len,
    bool case_insensitive)
{
    (void)case_insensitive;
    cudaSetDevice(id);

    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, id);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_expanded_init(%d): cudaGetDeviceProperties: %s\n",
                id, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }

    uint32_t n_pats = 0u;
    ExpPatternMasks host_pats[VANITY_MAX_PATTERNS];
    memset(host_pats, 0, sizeof(host_pats));
    if (patterns && patterns_len >= 8u) {
        memcpy(&n_pats, patterns, 4);
        if (n_pats > VANITY_MAX_PATTERNS) n_pats = VANITY_MAX_PATTERNS;
        const uint8_t *cur = patterns + 8;
        const uint8_t *end = patterns + patterns_len;
        for (uint32_t pi = 0u; pi < n_pats; pi++) {
            if (cur + 8 > end) break;
            uint8_t plen = cur[0];
            uint8_t slen = cur[1];
            cur += 8;
            if (plen > VANITY_MAX_PATTERN_LEN) plen = VANITY_MAX_PATTERN_LEN;
            if (slen > VANITY_MAX_PATTERN_LEN) slen = VANITY_MAX_PATTERN_LEN;
            size_t pbytes = (size_t)plen * sizeof(uint64_t);
            size_t sbytes = (size_t)slen * sizeof(uint64_t);
            if (cur + pbytes + sbytes > end) break;
            host_pats[pi].prefix_len = plen;
            host_pats[pi].suffix_len = slen;
            if (pbytes > 0u) memcpy(host_pats[pi].prefix_masks, cur, pbytes);
            cur += pbytes;
            if (sbytes > 0u) memcpy(host_pats[pi].suffix_masks, cur, sbytes);
            cur += sbytes;
        }
    }
    cudaMemcpyToSymbol(d_exp_n_patterns, &n_pats, sizeof(n_pats));

    GpuExpandedCtx *ctx = (GpuExpandedCtx *)calloc(1, sizeof(GpuExpandedCtx));
    ctx->device_id = id;
    ctx->num_threads = EXP_THREADS;
    ctx->num_blocks = exp_one_wave_blocks(EXP_THREADS, prop.multiProcessorCount);
    ctx->sieve_mode = 3;
    ctx->target_ns = 2000000000ULL;

    cudaStreamCreate(&ctx->stream);

    size_t total_threads = (size_t)ctx->num_blocks * (size_t)ctx->num_threads;
    size_t num_warps = (total_threads + 31u) / 32u;
    size_t before_bytes = num_warps * (size_t)EXP_PAIRS * 9u * 32u * sizeof(uint32_t);
    size_t centre_bytes = total_threads * 8u * sizeof(fe9);
    size_t pats_bytes = (size_t)(n_pats > 0u ? n_pats : 1u) * sizeof(ExpPatternMasks);

    if (cudaMalloc((void **)&ctx->d_seed, 32) != cudaSuccess ||
        cudaMalloc((void **)&ctx->d_out, 40) != cudaSuccess ||
        cudaMalloc((void **)&ctx->d_rr, (size_t)EXP_PAIRS * sizeof(fe9)) != cudaSuccess ||
        cudaMalloc((void **)&ctx->d_num, (size_t)EXP_PAIRS * sizeof(ExpNumEntry)) != cudaSuccess ||
        cudaMalloc((void **)&ctx->d_stride, sizeof(ExpStride)) != cudaSuccess ||
        cudaMalloc((void **)&ctx->d_before, before_bytes) != cudaSuccess ||
        cudaMalloc((void **)&ctx->d_centre, centre_bytes) != cudaSuccess ||
        cudaMalloc((void **)&ctx->d_pats, pats_bytes) != cudaSuccess) {
        fprintf(stderr, "gpu_expanded_init(%d): cudaMalloc failed (%s)\n",
                id, cudaGetErrorString(cudaGetLastError()));
        exit(EXIT_FAILURE);
    }
    cudaMemcpy(ctx->d_pats, host_pats, pats_bytes, cudaMemcpyHostToDevice);

    if (prop.major >= 8) {
        if (cudaMalloc((void **)&ctx->d_tc, (size_t)EXP_PAIRS * sizeof(ExpTcPairB)) != cudaSuccess) {
            fprintf(stderr, "gpu_expanded_init(%d): cudaMalloc(d_tc) failed (%s)\n",
                    id, cudaGetErrorString(cudaGetLastError()));
            exit(EXIT_FAILURE);
        }
    }

    build_expanded_table<<<1, 1, 0, ctx->stream>>>(ctx->d_rr, ctx->d_num, ctx->d_stride);
    if (ctx->d_tc) {
        build_expanded_tc_tables<<<EXP_PAIRS, 32, 0, ctx->stream>>>(ctx->d_num, ctx->d_tc);
    }
    err = cudaStreamSynchronize(ctx->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "gpu_expanded_init(%d): table build failed: %s\n",
                id, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }

    return (void *)ctx;
}

extern "C" void gpu_expanded_set_sieve(
    void *opaque,
    const uint8_t *sieve_blob,
    uint64_t sieve_len,
    unsigned long long active_mask)
{
    GpuExpandedCtx *ctx = (GpuExpandedCtx *)opaque;
    cudaSetDevice(ctx->device_id);

    cudaMemcpyToSymbol(d_exp_active_mask, &active_mask, sizeof(active_mask));

    if (sieve_len < sizeof(ExpSieveHeader)) return;
    ExpSieveHeader hdr;
    memcpy(&hdr, sieve_blob, sizeof(ExpSieveHeader));
    cudaMemcpyToSymbol(d_sieve_hdr, &hdr, sizeof(ExpSieveHeader));

    uint64_t recip = 0ULL;
    if (hdr.has_tail && hdr.tail_modulus >= 2ULL) {
        recip = (uint64_t)((((unsigned __int128)1) << 64) / hdr.tail_modulus);
    }
    cudaMemcpyToSymbol(d_tail_recip, &recip, sizeof(recip));

    uint64_t crecip = 0ULL;
    if (hdr.n_class_suffixes > 0u && hdr.ctail_modulus >= 2ULL) {
        crecip = (uint64_t)((((unsigned __int128)1) << 64) / hdr.ctail_modulus);
    }
    cudaMemcpyToSymbol(d_ctail_recip, &crecip, sizeof(crecip));

    if (!hdr.pass_all && !hdr.has_tail && hdr.n_class_prefixes == 0u && hdr.n_class_suffixes == 0u &&
        hdr.n_heads > 0u && hdr.n_heads <= EXP_CONST_HEADS_MAX) {
        ctx->sieve_mode = 0;
    } else if (!hdr.pass_all && hdr.has_tail && hdr.n_heads == 0u &&
               hdr.n_class_prefixes == 0u && hdr.n_class_suffixes == 0u) {
        ctx->sieve_mode = 1;
    } else if (!hdr.pass_all && !hdr.has_tail && hdr.n_heads == 0u && hdr.n_class_suffixes == 0u &&
               hdr.n_class_prefixes > 0u && hdr.n_class_prefixes <= EXP_CONST_CPREF_MAX) {
        ctx->sieve_mode = 2;
    } else {
        ctx->sieve_mode = 3;
    }

    const uint8_t *p = sieve_blob + sizeof(ExpSieveHeader);
    size_t heads_bytes = (size_t)hdr.n_heads * 2u * sizeof(uint64_t);
    size_t res_bytes   = (size_t)hdr.n_residues * sizeof(uint32_t);
    size_t cpref_bytes = (size_t)hdr.n_class_prefixes * sizeof(ExpClassPrefix);
    size_t csuf_bytes  = (size_t)hdr.n_class_suffixes * sizeof(ExpClassSuffix);

    if (hdr.n_heads > 0u) {
        if (hdr.n_heads <= EXP_CONST_HEADS_MAX) {
            cudaMemcpyToSymbol(d_sieve_heads_c, p, heads_bytes);
        } else {
            if (heads_bytes > ctx->d_heads_cap) {
                if (ctx->d_heads) cudaFree(ctx->d_heads);
                cudaMalloc((void **)&ctx->d_heads, heads_bytes);
                ctx->d_heads_cap = heads_bytes;
            }
            cudaMemcpy(ctx->d_heads, p, heads_bytes, cudaMemcpyHostToDevice);
        }
    }
    p += heads_bytes;

    if (hdr.n_residues > 0u) {
        if (hdr.n_residues <= EXP_CONST_RES_MAX) {
            cudaMemcpyToSymbol(d_sieve_res_c, p, res_bytes);
        } else {
            if (res_bytes > ctx->d_residues_cap) {
                if (ctx->d_residues) cudaFree(ctx->d_residues);
                cudaMalloc((void **)&ctx->d_residues, res_bytes);
                ctx->d_residues_cap = res_bytes;
            }
            cudaMemcpy(ctx->d_residues, p, res_bytes, cudaMemcpyHostToDevice);
        }
    }
    p += res_bytes;

    if (hdr.n_class_prefixes > 0u) {
        if (hdr.n_class_prefixes <= EXP_CONST_CPREF_MAX) {
            cudaMemcpyToSymbol(d_sieve_cpref_c, p, cpref_bytes);
        } else {
            if (cpref_bytes > ctx->d_cpref_cap) {
                if (ctx->d_cpref) cudaFree(ctx->d_cpref);
                cudaMalloc((void **)&ctx->d_cpref, cpref_bytes);
                ctx->d_cpref_cap = cpref_bytes;
            }
            cudaMemcpy(ctx->d_cpref, p, cpref_bytes, cudaMemcpyHostToDevice);
        }
    }
    p += cpref_bytes;

    if (hdr.n_class_suffixes > 0u) {
        if (hdr.n_class_suffixes <= EXP_CONST_CSUF_MAX) {
            cudaMemcpyToSymbol(d_sieve_csuf_c, p, csuf_bytes);
        } else {
            if (csuf_bytes > ctx->d_csuf_cap) {
                if (ctx->d_csuf) cudaFree(ctx->d_csuf);
                cudaMalloc((void **)&ctx->d_csuf, csuf_bytes);
                ctx->d_csuf_cap = csuf_bytes;
            }
            cudaMemcpy(ctx->d_csuf, p, csuf_bytes, cudaMemcpyHostToDevice);
        }
    }
}

extern "C" void gpu_expanded_launch(void *opaque, const uint8_t *seed)
{
    GpuExpandedCtx *ctx = (GpuExpandedCtx *)opaque;
    cudaSetDevice(ctx->device_id);

    cudaMemcpy(ctx->d_seed, seed, 32, cudaMemcpyHostToDevice);
    cudaMemset(ctx->d_out, 0, 40);

    int zero = 0;
    unsigned long long zero_ull = 0ULL;
    cudaMemcpyToSymbol(exp_done, &zero, sizeof(int));
    cudaMemcpyToSymbol(exp_count, &zero_ull, sizeof(unsigned long long));

    if (ctx->sieve_mode == 0) {
        vanity_expanded_search<0><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
            ctx->d_seed, ctx->d_out, ctx->d_rr, ctx->d_num, ctx->d_tc, ctx->d_stride,
            ctx->d_before, ctx->d_centre, ctx->d_heads, ctx->d_residues,
            ctx->d_cpref, ctx->d_csuf, ctx->d_pats, ctx->target_ns);
    } else if (ctx->sieve_mode == 1) {
        vanity_expanded_search<1><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
            ctx->d_seed, ctx->d_out, ctx->d_rr, ctx->d_num, ctx->d_tc, ctx->d_stride,
            ctx->d_before, ctx->d_centre, ctx->d_heads, ctx->d_residues,
            ctx->d_cpref, ctx->d_csuf, ctx->d_pats, ctx->target_ns);
    } else if (ctx->sieve_mode == 2) {
        vanity_expanded_search<2><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
            ctx->d_seed, ctx->d_out, ctx->d_rr, ctx->d_num, ctx->d_tc, ctx->d_stride,
            ctx->d_before, ctx->d_centre, ctx->d_heads, ctx->d_residues,
            ctx->d_cpref, ctx->d_csuf, ctx->d_pats, ctx->target_ns);
    } else {
        vanity_expanded_search<3><<<ctx->num_blocks, ctx->num_threads, 0, ctx->stream>>>(
            ctx->d_seed, ctx->d_out, ctx->d_rr, ctx->d_num, ctx->d_tc, ctx->d_stride,
            ctx->d_before, ctx->d_centre, ctx->d_heads, ctx->d_residues,
            ctx->d_cpref, ctx->d_csuf, ctx->d_pats, ctx->target_ns);
    }

    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        fprintf(stderr, "gpu_expanded_launch: kernel launch failed: %s\n",
                cudaGetErrorString(launch_err));
        exit(EXIT_FAILURE);
    }
}

extern "C" int gpu_expanded_query(void *opaque)
{
    GpuExpandedCtx *ctx = (GpuExpandedCtx *)opaque;
    cudaSetDevice(ctx->device_id);
    return cudaStreamQuery(ctx->stream) == cudaSuccess ? 1 : 0;
}

/* out layout (48 bytes): [centre_scalar:32][offset_i64:8][attempts_u64:8] */
extern "C" void gpu_expanded_read(void *opaque, uint8_t *out)
{
    GpuExpandedCtx *ctx = (GpuExpandedCtx *)opaque;
    cudaSetDevice(ctx->device_id);
    cudaMemcpy(out, ctx->d_out, 40, cudaMemcpyDeviceToHost);
    cudaMemcpyFromSymbol(out + 40, exp_count, 8, 0, cudaMemcpyDeviceToHost);
}

extern "C" void gpu_expanded_destroy(void *opaque)
{
    GpuExpandedCtx *ctx = (GpuExpandedCtx *)opaque;
    cudaSetDevice(ctx->device_id);
    cudaStreamSynchronize(ctx->stream);
    cudaStreamDestroy(ctx->stream);
    cudaFree(ctx->d_seed);
    cudaFree(ctx->d_out);
    cudaFree(ctx->d_rr);
    cudaFree(ctx->d_num);
    if (ctx->d_tc) cudaFree(ctx->d_tc);
    cudaFree(ctx->d_stride);
    cudaFree(ctx->d_before);
    cudaFree(ctx->d_centre);
    if (ctx->d_pats) cudaFree(ctx->d_pats);
    if (ctx->d_heads) cudaFree(ctx->d_heads);
    if (ctx->d_residues) cudaFree(ctx->d_residues);
    if (ctx->d_cpref) cudaFree(ctx->d_cpref);
    if (ctx->d_csuf) cudaFree(ctx->d_csuf);
    free(ctx);
}
