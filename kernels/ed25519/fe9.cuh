#ifndef ED25519_FE9_CUH
#define ED25519_FE9_CUH

#include <stdint.h>

/* 9-limb unsigned radix-2^29 field element mod p = 2^255 - 19.
   Weights: v[i] * 2^(29*i) for i = 0..8.
   Normalized outputs of fe9_mul / fe9_sq satisfy:
     v[0], v[1], v[3..7] < 2^29, v[2] <= 2^29, v[8] < 2^23.
   Since 8*29 + 23 = 255 and 2^255 === 19 (mod p), 2^261 === 1216 (mod p),
   every 9x9 schoolbook product runs completely carry-free in 64-bit
   IMAD.WIDE.U32 accumulators (81 IMAD.WIDE for mul, 45 for sq). */
struct fe9 {
    uint32_t v[9];
};

static constexpr uint32_t FE9_M29 = (1u << 29) - 1u;
static constexpr uint32_t FE9_M23 = (1u << 23) - 1u;

static __device__ __forceinline__ void fe9_zero(fe9 &r) {
    #pragma unroll
    for (int i = 0; i < 9; i++) r.v[i] = 0u;
}

static __device__ __forceinline__ void fe9_one(fe9 &r) {
    r.v[0] = 1u;
    #pragma unroll
    for (int i = 1; i < 9; i++) r.v[i] = 0u;
}

static __device__ __forceinline__ void fe9_copy(fe9 &r, const fe9 &a) {
    #pragma unroll
    for (int i = 0; i < 9; i++) r.v[i] = a.v[i];
}

/* Carry-free addition (valid while limbs stay below multiplication bounds). */
static __device__ __forceinline__ void fe9_add_raw(fe9 &r, const fe9 &a, const fe9 &b) {
    #pragma unroll
    for (int i = 0; i < 9; i++) r.v[i] = a.v[i] + b.v[i];
}

/* Carry-free subtraction: r = a + 2p - b (requires b.v[0..7] <= 2^29, b.v[8] < 2^23). */
static __device__ __forceinline__ void fe9_sub_2p(fe9 &r, const fe9 &a, const fe9 &b) {
    r.v[0] = a.v[0] + (2u * ((1u << 29) - 19u)) - b.v[0];
    #pragma unroll
    for (int i = 1; i < 8; i++) {
        r.v[i] = a.v[i] + (2u * FE9_M29) - b.v[i];
    }
    r.v[8] = a.v[8] + (2u * FE9_M23) - b.v[8];
}

/* Carry-free subtraction: r = a + 4p - b (for u - w where w < 3*2^29, w[8] < 3*2^23). */
static __device__ __forceinline__ void fe9_sub_4p(fe9 &r, const fe9 &a, const fe9 &b) {
    r.v[0] = a.v[0] + (4u * ((1u << 29) - 19u)) - b.v[0];
    #pragma unroll
    for (int i = 1; i < 8; i++) {
        r.v[i] = a.v[i] + (4u * FE9_M29) - b.v[i];
    }
    r.v[8] = a.v[8] + (4u * FE9_M23) - b.v[8];
}

/* Normalized carry pass (brings loose limbs from add/sub back to < 2^29 / < 2^23). */
static __device__ __forceinline__ void fe9_reduce_loose(fe9 &r) {
    uint32_t c = 0u;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint32_t s = r.v[i] + c;
        r.v[i] = s & FE9_M29;
        c = s >> 29;
    }
    uint32_t s8 = r.v[8] + c;
    r.v[8] = s8 & FE9_M23;
    uint32_t wrap = (s8 >> 23) * 19u;
    uint32_t s0 = r.v[0] + wrap;
    r.v[0] = s0 & FE9_M29;
    uint32_t s1 = r.v[1] + (s0 >> 29);
    r.v[1] = s1 & FE9_M29;
    r.v[2] += s1 >> 29;
}

static __device__ __forceinline__ void fe9_add(fe9 &r, const fe9 &a, const fe9 &b) {
    fe9_add_raw(r, a, b);
    fe9_reduce_loose(r);
}

static __device__ __forceinline__ void fe9_sub(fe9 &r, const fe9 &a, const fe9 &b) {
    fe9_sub_2p(r, a, b);
    fe9_reduce_loose(r);
}

static __device__ __forceinline__ void fe9_neg(fe9 &r, const fe9 &a) {
    fe9 z;
    fe9_zero(z);
    fe9_sub(r, z, a);
}

static __device__ __forceinline__ void fe9_reduce_cols(fe9 &R, uint64_t c[17]) {
    /* Reduce high columns 9..16 into 29-bit limbs and fold * 1216 into 0..7. */
    uint32_t hi[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        hi[k] = (uint32_t)c[9 + k] & FE9_M29;
        if (k < 7) c[10 + k] += c[9 + k] >> 29;
    }
    uint32_t top_ov = (uint32_t)(c[16] >> 29);
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        c[k] += (uint64_t)hi[k] * 1216ULL;
    }
    c[8] += (uint64_t)top_ov * 1216ULL;

    /* Carry propagate c[0..8]; wrap above bit 255 (23 bits in limb 8) * 19. */
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        R.v[k] = (uint32_t)c[k] & FE9_M29;
        c[k + 1] += c[k] >> 29;
    }
    R.v[8] = (uint32_t)c[8] & FE9_M23;
    uint64_t wrap = (c[8] >> 23) * 19ULL;
    uint64_t s0 = (uint64_t)R.v[0] + wrap;
    R.v[0] = (uint32_t)s0 & FE9_M29;
    uint32_t s1 = R.v[1] + (uint32_t)(s0 >> 29);
    R.v[1] = s1 & FE9_M29;
    R.v[2] += s1 >> 29;
}

static __device__ __forceinline__ void fe9_mul(fe9 &R, const fe9 &A, const fe9 &B) {
    uint64_t c[17];
    #pragma unroll
    for (int i = 0; i < 17; i++) c[i] = 0ULL;
    #pragma unroll
    for (int i = 0; i < 9; i++) {
        #pragma unroll
        for (int j = 0; j < 9; j++) {
            c[i + j] += (uint64_t)A.v[i] * (uint64_t)B.v[j];
        }
    }
    fe9_reduce_cols(R, c);
}

/* Squaring: 36 off-diagonal + 9 diagonal = 45 IMAD.WIDE.
   Requires normalized input (v[i] <= 2^29). */
static __device__ __forceinline__ void fe9_sq(fe9 &R, const fe9 &A) {
    uint64_t c[17];
    #pragma unroll
    for (int i = 0; i < 17; i++) c[i] = 0ULL;
    #pragma unroll
    for (int i = 0; i < 9; i++) {
        c[2 * i] += (uint64_t)A.v[i] * (uint64_t)A.v[i];
        uint32_t a2 = A.v[i] << 1;
        #pragma unroll
        for (int j = i + 1; j < 9; j++) {
            c[i + j] += (uint64_t)a2 * (uint64_t)A.v[j];
        }
    }
    fe9_reduce_cols(R, c);
}

/* Full canonical reduction to [0, p) with v[0..7] < 2^29, v[8] < 2^23. */
static __device__ __noinline__ void fe9_canonical_slow(fe9 &r) {
    /* First ripple any carry (e.g. v[2] == 2^29) so all limbs are in bounds. */
    fe9_reduce_loose(r);
    /* One more ripple in case wrap carried into v[2] again. */
    uint32_t c = r.v[2] >> 29;
    r.v[2] &= FE9_M29;
    #pragma unroll
    for (int i = 3; i < 8; i++) {
        uint32_t s = r.v[i] + c;
        r.v[i] = s & FE9_M29;
        c = s >> 29;
    }
    uint32_t s8 = r.v[8] + c;
    r.v[8] = s8 & FE9_M23;
    if (s8 >> 23) {
        uint32_t s0 = r.v[0] + 19u;
        r.v[0] = s0 & FE9_M29;
        c = s0 >> 29;
        #pragma unroll
        for (int i = 1; i < 8; i++) {
            uint32_t s = r.v[i] + c;
            r.v[i] = s & FE9_M29;
            c = s >> 29;
        }
        r.v[8] += c;
    }

    /* Now value < 2^255. Compute q = (value + 19) >> 255. */
    uint32_t q = (r.v[0] + 19u) >> 29;
    #pragma unroll
    for (int i = 1; i < 8; i++) q = (r.v[i] + q) >> 29;
    q = (r.v[8] + q) >> 23;

    /* If value >= p (q == 1), add 19 and drop bit 255. */
    if (q) {
        uint32_t s0 = r.v[0] + 19u;
        r.v[0] = s0 & FE9_M29;
        uint32_t cc = s0 >> 29;
        #pragma unroll
        for (int i = 1; i < 8; i++) {
            uint32_t s = r.v[i] + cc;
            r.v[i] = s & FE9_M29;
            cc = s >> 29;
        }
        r.v[8] = (r.v[8] + cc) & FE9_M23;
    }
}

static __device__ __noinline__ fe9 fe9_canonical_slow_val(fe9 r) {
    fe9_canonical_slow(r);
    return r;
}

/* Fast-path canonicalization for output of fe9_mul / fe9_sq:
   99.99999% of the time v[2] < 2^29 and v[8] < 2^23 - 1, so the value
   is already strictly in [0, p) with zero work! Passing by value in the
   cold branch prevents nvcc from spilling the caller's fe9 to local memory. */
static __device__ __forceinline__ void fe9_canonical(fe9 &r) {
    if (__builtin_expect((r.v[2] >> 29) | (r.v[8] == FE9_M23), 0)) {
        r = fe9_canonical_slow_val(r);
    }
}

/* Pack canonical fe9 (v[0..7] < 2^29, v[8] < 2^23) into 8 little-endian u32s. */
static __device__ __forceinline__ void fe9_to_u32x8(uint32_t out[8], const fe9 &r) {
    out[0] =  r.v[0]        | (r.v[1] << 29);
    out[1] = (r.v[1] >>  3) | (r.v[2] << 26);
    out[2] = (r.v[2] >>  6) | (r.v[3] << 23);
    out[3] = (r.v[3] >>  9) | (r.v[4] << 20);
    out[4] = (r.v[4] >> 12) | (r.v[5] << 17);
    out[5] = (r.v[5] >> 15) | (r.v[6] << 14);
    out[6] = (r.v[6] >> 18) | (r.v[7] << 11);
    out[7] = (r.v[7] >> 21) | (r.v[8] <<  8);
}

/* Unpack 8 little-endian u32s (< 2^255) into canonical fe9. */
static __device__ __forceinline__ void fe9_from_u32x8(fe9 &r, const uint32_t in[8]) {
    r.v[0] =  in[0] & FE9_M29;
    r.v[1] = ((in[0] >> 29) | (in[1] <<  3)) & FE9_M29;
    r.v[2] = ((in[1] >> 26) | (in[2] <<  6)) & FE9_M29;
    r.v[3] = ((in[2] >> 23) | (in[3] <<  9)) & FE9_M29;
    r.v[4] = ((in[3] >> 20) | (in[4] << 12)) & FE9_M29;
    r.v[5] = ((in[4] >> 17) | (in[5] << 15)) & FE9_M29;
    r.v[6] = ((in[5] >> 14) | (in[6] << 18)) & FE9_M29;
    r.v[7] = ((in[6] >> 11) | (in[7] << 21)) & FE9_M29;
    r.v[8] =  (in[7] >>  8) & FE9_M23;
}

static __device__ __noinline__ void fe9_pow2k(fe9 &r, const fe9 &a, int k) {
    fe9 t;
    fe9_sq(t, a);
    for (int i = 1; i < k; i++) {
        fe9_sq(t, t);
    }
    fe9_copy(r, t);
}

static __device__ __noinline__ void fe9_invert(fe9 &out, const fe9 &z) {
    fe9 t0, t1, t2, t3;
    fe9_sq(t0, z);              // 2
    fe9_sq(t1, t0);             // 4
    fe9_sq(t1, t1);             // 8
    fe9_mul(t1, z, t1);         // 9
    fe9_mul(t0, t0, t1);        // 11
    fe9_sq(t2, t0);             // 22
    fe9_mul(t1, t1, t2);        // 31 = 2^5 - 1
    fe9_pow2k(t2, t1, 5);
    fe9_mul(t1, t2, t1);        // 2^10 - 1
    fe9_pow2k(t2, t1, 10);
    fe9_mul(t2, t2, t1);        // 2^20 - 1
    fe9_pow2k(t3, t2, 20);
    fe9_mul(t2, t3, t2);        // 2^40 - 1
    fe9_pow2k(t2, t2, 10);
    fe9_mul(t1, t2, t1);        // 2^50 - 1
    fe9_pow2k(t2, t1, 50);
    fe9_mul(t2, t2, t1);        // 2^100 - 1
    fe9_pow2k(t3, t2, 100);
    fe9_mul(t2, t3, t2);        // 2^200 - 1
    fe9_pow2k(t2, t2, 50);
    fe9_mul(t1, t2, t1);        // 2^250 - 1
    fe9_pow2k(t1, t1, 5);
    fe9_mul(out, t1, t0);       // 2^255 - 21
}

/* Extended Edwards point in fe9 coordinates (table build + launch init). */
struct ge9_p3 {
    fe9 X, Y, Z, T;
};

static __device__ __forceinline__ void ge9_p3_0(ge9_p3 &p) {
    fe9_zero(p.X);
    fe9_one(p.Y);
    fe9_one(p.Z);
    fe9_zero(p.T);
}

static __device__ __forceinline__ void fe9_edwards_d(fe9 &d) {
    const uint32_t raw[8] = {
        0x135978a3u, 0x75eb4dcau, 0x4141d8abu, 0x00700a4du,
        0x7779e898u, 0x8cc74079u, 0x2b6ffe73u, 0x52036ceeu
    };
    fe9_from_u32x8(d, raw);
}

static __device__ __forceinline__ void ge9_base(ge9_p3 &b) {
    const uint32_t bx[8] = {
        0x8f25d51au, 0xc9562d60u, 0x9525a7b2u, 0x692cc760u,
        0xfdd6dc5cu, 0xc0a4e231u, 0xcd6e53feu, 0x216936d3u
    };
    const uint32_t by[8] = {
        0x66666658u, 0x66666666u, 0x66666666u, 0x66666666u,
        0x66666666u, 0x66666666u, 0x66666666u, 0x66666666u
    };
    fe9_from_u32x8(b.X, bx);
    fe9_from_u32x8(b.Y, by);
    fe9_one(b.Z);
    fe9_mul(b.T, b.X, b.Y);
}

static __device__ __noinline__ void ge9_add(
    ge9_p3 &r, const ge9_p3 &p, const ge9_p3 &q, const fe9 &d2)
{
    fe9 a, b, c, d, e, f, g, h, t0, t1;
    fe9_sub(t0, p.Y, p.X);
    fe9_sub(t1, q.Y, q.X);
    fe9_mul(a, t0, t1);
    fe9_add(t0, p.Y, p.X);
    fe9_add(t1, q.Y, q.X);
    fe9_mul(b, t0, t1);
    fe9_mul(t0, p.T, q.T);
    fe9_mul(c, t0, d2);
    fe9_mul(t0, p.Z, q.Z);
    fe9_add(d, t0, t0);
    fe9_sub(e, b, a);
    fe9_sub(f, d, c);
    fe9_add(g, d, c);
    fe9_add(h, b, a);
    fe9_mul(r.X, e, f);
    fe9_mul(r.Y, g, h);
    fe9_mul(r.T, e, h);
    fe9_mul(r.Z, f, g);
}

static __device__ __noinline__ void ge9_dbl(ge9_p3 &r, const ge9_p3 &p) {
    fe9 a, b, c, d, e, f, g, h, t0;
    fe9_sq(a, p.X);
    fe9_sq(b, p.Y);
    fe9_sq(t0, p.Z);
    fe9_add(c, t0, t0);
    fe9_neg(d, a);
    fe9_add(t0, p.X, p.Y);
    fe9_sq(e, t0);
    fe9_sub(e, e, a);
    fe9_sub(e, e, b);
    fe9_add(g, d, b);
    fe9_sub(f, g, c);
    fe9_sub(h, d, b);
    fe9_mul(r.X, e, f);
    fe9_mul(r.Y, g, h);
    fe9_mul(r.T, e, h);
    fe9_mul(r.Z, f, g);
}

static __device__ __noinline__ void ge9_scalarmult_base(
    ge9_p3 &r, const uint8_t scalar[32])
{
    fe9 d, d2;
    fe9_edwards_d(d);
    fe9_add(d2, d, d);
    ge9_p3 base;
    ge9_base(base);
    ge9_p3_0(r);
    for (int bit = 255; bit >= 0; bit--) {
        ge9_dbl(r, r);
        if ((scalar[bit >> 3] >> (bit & 7)) & 1) {
            ge9_add(r, r, base, d2);
        }
    }
}

#endif
