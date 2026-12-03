#![allow(clippy::missing_safety_doc)]

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
use core::mem::MaybeUninit;

#[cfg(target_arch = "x86_64")]
use crate::fast::field::Fe;

/// Eight field elements, one per 64-bit lane, in the same radix-2^51
/// limbs as [`Fe`].
///
/// IFMA multiplies the low 52 bits of each lane, so limbs must stay
/// below 2^52. Every operation here returns limbs below 2^51 + 2^17:
/// the spare bit is what lets a carry be one parallel pass instead of a
/// ripple.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub struct Fe8 {
    pub l: [__m512i; 5],
}

#[cfg(target_arch = "x86_64")]
const M51: u64 = (1u64 << 51) - 1;

pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512ifma")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512bw")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Fully reduced limbs of `fe`.
#[cfg(target_arch = "x86_64")]
pub fn limbs51(fe: &Fe) -> [u64; 5] {
    Fe::from_bytes(&fe.to_bytes()).0
}

#[cfg(target_arch = "x86_64")]
impl Fe8 {
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn from_limbs(limbs: &[[u64; 8]; 5]) -> Fe8 {
        Fe8 {
            l: [0, 1, 2, 3, 4].map(|i| {
                _mm512_loadu_si512(limbs[i].as_ptr() as *const __m512i)
            }),
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn to_limbs(&self) -> [[u64; 8]; 5] {
        let mut limbs = [[0u64; 8]; 5];
        for i in 0..5 {
            _mm512_storeu_si512(
                limbs[i].as_mut_ptr() as *mut __m512i,
                self.l[i],
            );
        }
        limbs
    }

    /// One element per lane; `fes.len() <= 8`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn from_fes(fes: &[Fe]) -> Fe8 {
        let mut limbs = [[0u64; 8]; 5];
        for (lane, fe) in fes.iter().enumerate() {
            let l = limbs51(fe);
            for i in 0..5 {
                limbs[i][lane] = l[i];
            }
        }
        Fe8::from_limbs(&limbs)
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn to_fes(&self) -> [Fe; 8] {
        let limbs = self.to_limbs();
        core::array::from_fn(|lane| {
            Fe([0, 1, 2, 3, 4].map(|i| limbs[i][lane]))
        })
    }

    #[cfg(test)]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn from_bytes8(inputs: &[[u8; 32]; 8]) -> Fe8 {
        Fe8::from_fes(&inputs.map(|b| Fe::from_bytes(&b)))
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn to_bytes8(&self) -> [[u8; 32]; 8] {
        self.to_fes().map(|fe| fe.to_bytes())
    }

    /// Fully reduce each lane mod p into canonical 51-bit limbs (< 2^51).
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    unsafe fn canonical_limbs(&self) -> [__m512i; 5] {
        let mask = _mm512_set1_epi64(M51 as i64);
        let c19 = _mm512_set1_epi64(19);
        let mut l = self.l;

        // The value is below 2p. q = (value + 19) >> 255 says whether
        // it is at least p ...
        let mut q = _mm512_srli_epi64(_mm512_add_epi64(l[0], c19), 51);
        for i in 1..5 {
            q = _mm512_srli_epi64(_mm512_add_epi64(l[i], q), 51);
        }
        // ... and if so, adding 19 and dropping bit 255 subtracts p.
        let q_mask = _mm512_test_epi64_mask(q, q);
        l[0] = _mm512_mask_add_epi64(l[0], q_mask, l[0], c19);
        for i in 0..4 {
            l[i + 1] =
                _mm512_add_epi64(l[i + 1], _mm512_srli_epi64(l[i], 51));
            l[i] = _mm512_and_si512(l[i], mask);
        }
        l[4] = _mm512_and_si512(l[4], mask);
        l
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn pack_canonical_words(l: [__m512i; 5], out: &mut [[u64; 8]; 4]) {
        // 5·51 = 255 bits of limbs into 4 words.
        let words = [
            _mm512_or_si512(l[0], _mm512_slli_epi64(l[1], 51)),
            _mm512_or_si512(
                _mm512_srli_epi64(l[1], 13),
                _mm512_slli_epi64(l[2], 38),
            ),
            _mm512_or_si512(
                _mm512_srli_epi64(l[2], 26),
                _mm512_slli_epi64(l[3], 25),
            ),
            _mm512_or_si512(
                _mm512_srli_epi64(l[3], 39),
                _mm512_slli_epi64(l[4], 12),
            ),
        ];
        for i in 0..4 {
            _mm512_storeu_si512(
                out[i].as_mut_ptr() as *mut __m512i,
                words[i],
            );
        }
    }

    /// Fully reduce each lane mod p and pack it into four little-endian
    /// 64-bit words: the vector form of `Fe::to_bytes`.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    pub unsafe fn canonical_words(&self, out: &mut [[u64; 8]; 4]) {
        let l = self.canonical_limbs();
        Self::pack_canonical_words(l, out);
    }

    /// Only the low canonical 64-bit word (bytes 0..8 of compressed y),
    /// skipping carries above limb 1.
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    unsafe fn canonical_word0(&self) -> __m512i {
        let mask = _mm512_set1_epi64(M51 as i64);
        let c19 = _mm512_set1_epi64(19);
        let l = self.l;
        let mut q = _mm512_srli_epi64(_mm512_add_epi64(l[0], c19), 51);
        for i in 1..5 {
            q = _mm512_srli_epi64(_mm512_add_epi64(l[i], q), 51);
        }
        let q_mask = _mm512_test_epi64_mask(q, q);
        let l0 = _mm512_mask_add_epi64(l[0], q_mask, l[0], c19);
        let l1 = _mm512_add_epi64(l[1], _mm512_srli_epi64(l0, 51));
        _mm512_or_si512(
            _mm512_and_si512(l0, mask),
            _mm512_slli_epi64(l1, 51),
        )
    }
}

// ─── arithmetic ──────────────────────────────────────────────────────────────

/// One parallel carry pass: limbs below 2^63 in, below 2^51 + 2^17 out.
/// Each limb keeps its low 51 bits and takes the overflow of the limb
/// below; the top limb's overflow wraps to the bottom times 19.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn mul19_alu(w: __m512i) -> __m512i {
    _mm512_add_epi64(
        _mm512_add_epi64(
            _mm512_slli_epi64(w, 4),
            _mm512_slli_epi64(w, 1),
        ),
        w,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn carry(z: [__m512i; 5]) -> Fe8 {
    let mask = _mm512_set1_epi64(M51 as i64);
    let low = |i: usize| _mm512_and_si512(z[i], mask);
    let over = |i: usize| _mm512_srli_epi64(z[i], 51);
    Fe8 {
        l: [
            _mm512_add_epi64(low(0), mul19_alu(over(4))),
            _mm512_add_epi64(low(1), over(0)),
            _mm512_add_epi64(low(2), over(1)),
            _mm512_add_epi64(low(3), over(2)),
            _mm512_add_epi64(low(4), over(3)),
        ],
    }
}

#[cfg(target_arch = "x86_64")]
impl Fe8 {
    #[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
    #[inline]
    pub unsafe fn add(&self, o: &Fe8) -> Fe8 {
        carry(
            [0, 1, 2, 3, 4]
                .map(|i| _mm512_add_epi64(self.l[i], o.l[i])),
        )
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
    #[inline]
    pub unsafe fn sub(&self, o: &Fe8) -> Fe8 {
        // Add 4p (limbwise) before subtracting so no lane underflows.
        let four_p = |i: usize| {
            let limb = if i == 0 { M51 - 18 } else { M51 };
            _mm512_set1_epi64((4 * limb) as i64)
        };
        carry([0, 1, 2, 3, 4].map(|i| {
            _mm512_sub_epi64(
                _mm512_add_epi64(self.l[i], four_p(i)),
                o.l[i],
            )
        }))
    }

    /// Schoolbook product, column-by-column to keep peak ZMM usage low.
    /// IFMA returns each 104-bit `a[i]·b[j]` as its low 52 bits and its
    /// high 52 bits. With 51-bit limbs the low half has weight 2^(51(i+j))
    /// and the high half 2^52 = 2·2^51 times that: it belongs one column
    /// up, doubled. Columns 5 and above wrap around times 19 (2^255 = 19 mod p).
    #[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
    #[inline]
    pub unsafe fn mul(&self, o: &Fe8) -> Fe8 {
        let (a, b) = (&self.l, &o.l);
        let zero = _mm512_setzero_si512();
        let double = |x: __m512i| _mm512_add_epi64(x, x);
        let mul19 = |w: __m512i| mul19_alu(w);

        // Column 0: lo(i+j=0), wrap_lo(i+j=5), wrap_hi(i+j=4)
        let mut wlo = _mm512_madd52lo_epu64(zero, a[1], b[4]);
        wlo = _mm512_madd52lo_epu64(wlo, a[2], b[3]);
        wlo = _mm512_madd52lo_epu64(wlo, a[3], b[2]);
        wlo = _mm512_madd52lo_epu64(wlo, a[4], b[1]);
        let mut whi = _mm512_madd52hi_epu64(zero, a[0], b[4]);
        whi = _mm512_madd52hi_epu64(whi, a[1], b[3]);
        whi = _mm512_madd52hi_epu64(whi, a[2], b[2]);
        whi = _mm512_madd52hi_epu64(whi, a[3], b[1]);
        whi = _mm512_madd52hi_epu64(whi, a[4], b[0]);
        let mut z0 = mul19(_mm512_add_epi64(wlo, double(whi)));
        z0 = _mm512_madd52lo_epu64(z0, a[0], b[0]);

        // Column 1: lo(i+j=1), hi(i+j=0), wrap_lo(i+j=6), wrap_hi(i+j=5)
        wlo = _mm512_madd52lo_epu64(zero, a[2], b[4]);
        wlo = _mm512_madd52lo_epu64(wlo, a[3], b[3]);
        wlo = _mm512_madd52lo_epu64(wlo, a[4], b[2]);
        whi = _mm512_madd52hi_epu64(zero, a[1], b[4]);
        whi = _mm512_madd52hi_epu64(whi, a[2], b[3]);
        whi = _mm512_madd52hi_epu64(whi, a[3], b[2]);
        whi = _mm512_madd52hi_epu64(whi, a[4], b[1]);
        let mut z1 = mul19(_mm512_add_epi64(wlo, double(whi)));
        z1 = _mm512_madd52lo_epu64(z1, a[0], b[1]);
        z1 = _mm512_madd52lo_epu64(z1, a[1], b[0]);
        let hi1 = _mm512_madd52hi_epu64(zero, a[0], b[0]);
        z1 = _mm512_add_epi64(z1, double(hi1));

        // Column 2: lo(i+j=2), hi(i+j=1), wrap_lo(i+j=7), wrap_hi(i+j=6)
        wlo = _mm512_madd52lo_epu64(zero, a[3], b[4]);
        wlo = _mm512_madd52lo_epu64(wlo, a[4], b[3]);
        whi = _mm512_madd52hi_epu64(zero, a[2], b[4]);
        whi = _mm512_madd52hi_epu64(whi, a[3], b[3]);
        whi = _mm512_madd52hi_epu64(whi, a[4], b[2]);
        let mut z2 = mul19(_mm512_add_epi64(wlo, double(whi)));
        z2 = _mm512_madd52lo_epu64(z2, a[0], b[2]);
        z2 = _mm512_madd52lo_epu64(z2, a[1], b[1]);
        z2 = _mm512_madd52lo_epu64(z2, a[2], b[0]);
        let mut hi2 = _mm512_madd52hi_epu64(zero, a[0], b[1]);
        hi2 = _mm512_madd52hi_epu64(hi2, a[1], b[0]);
        z2 = _mm512_add_epi64(z2, double(hi2));

        // Column 3: lo(i+j=3), hi(i+j=2), wrap_lo(i+j=8), wrap_hi(i+j=7)
        wlo = _mm512_madd52lo_epu64(zero, a[4], b[4]);
        whi = _mm512_madd52hi_epu64(zero, a[3], b[4]);
        whi = _mm512_madd52hi_epu64(whi, a[4], b[3]);
        let mut z3 = mul19(_mm512_add_epi64(wlo, double(whi)));
        z3 = _mm512_madd52lo_epu64(z3, a[0], b[3]);
        z3 = _mm512_madd52lo_epu64(z3, a[1], b[2]);
        z3 = _mm512_madd52lo_epu64(z3, a[2], b[1]);
        z3 = _mm512_madd52lo_epu64(z3, a[3], b[0]);
        let mut hi3 = _mm512_madd52hi_epu64(zero, a[0], b[2]);
        hi3 = _mm512_madd52hi_epu64(hi3, a[1], b[1]);
        hi3 = _mm512_madd52hi_epu64(hi3, a[2], b[0]);
        z3 = _mm512_add_epi64(z3, double(hi3));

        // Column 4: lo(i+j=4), hi(i+j=3), wrap_hi(i+j=8)
        whi = _mm512_madd52hi_epu64(zero, a[4], b[4]);
        let mut z4 = mul19(double(whi));
        z4 = _mm512_madd52lo_epu64(z4, a[0], b[4]);
        z4 = _mm512_madd52lo_epu64(z4, a[1], b[3]);
        z4 = _mm512_madd52lo_epu64(z4, a[2], b[2]);
        z4 = _mm512_madd52lo_epu64(z4, a[3], b[1]);
        z4 = _mm512_madd52lo_epu64(z4, a[4], b[0]);
        let mut hi4 = _mm512_madd52hi_epu64(zero, a[0], b[3]);
        hi4 = _mm512_madd52hi_epu64(hi4, a[1], b[2]);
        hi4 = _mm512_madd52hi_epu64(hi4, a[2], b[1]);
        hi4 = _mm512_madd52hi_epu64(hi4, a[3], b[0]);
        z4 = _mm512_add_epi64(z4, double(hi4));

        carry([z0, z1, z2, z3, z4])
    }

    /// Fused `(u + w, u - w)` where `u = m1 - m2` and `w = x_yy - m3`,
    /// saving two full carry passes over doing `sub`, `sub`, `add`, `sub`.
    #[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
    #[inline]
    pub unsafe fn plus_minus(
        m1: &Fe8,
        m2: &Fe8,
        x_yy: &Fe8,
        m3: &Fe8,
    ) -> (Fe8, Fe8) {
        let two_p = |i: usize| {
            let limb = if i == 0 { M51 - 18 } else { M51 };
            _mm512_set1_epi64((2 * limb) as i64)
        };
        let four_p = |i: usize| {
            let limb = if i == 0 { M51 - 18 } else { M51 };
            _mm512_set1_epi64((4 * limb) as i64)
        };
        let mut p = [_mm512_setzero_si512(); 5];
        let mut m = [_mm512_setzero_si512(); 5];
        for i in 0..5 {
            let tp = two_p(i);
            let u = _mm512_sub_epi64(_mm512_add_epi64(m1.l[i], tp), m2.l[i]);
            let w = _mm512_sub_epi64(_mm512_add_epi64(x_yy.l[i], tp), m3.l[i]);
            p[i] = _mm512_add_epi64(u, w);
            m[i] = _mm512_sub_epi64(_mm512_add_epi64(u, four_p(i)), w);
        }
        (carry(p), carry(m))
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
    #[inline]
    pub unsafe fn square(&self) -> Fe8 {
        self.mul(self)
    }
}

// ─── field constants / invert (8-lane) ───────────────────────────────────────

#[cfg(target_arch = "x86_64")]
impl Fe8 {
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub unsafe fn zero8() -> Fe8 {
        Fe8 {
            l: [_mm512_setzero_si512(); 5],
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub unsafe fn one8() -> Fe8 {
        Fe8 {
            l: [
                _mm512_set1_epi64(1),
                _mm512_setzero_si512(),
                _mm512_setzero_si512(),
                _mm512_setzero_si512(),
                _mm512_setzero_si512(),
            ],
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    pub unsafe fn splat_limbs(l: &[u64; 5]) -> Fe8 {
        Fe8 {
            l: [
                _mm512_set1_epi64(l[0] as i64),
                _mm512_set1_epi64(l[1] as i64),
                _mm512_set1_epi64(l[2] as i64),
                _mm512_set1_epi64(l[3] as i64),
                _mm512_set1_epi64(l[4] as i64),
            ],
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
    #[inline]
    unsafe fn pow2k(&self, k: u32) -> Fe8 {
        let mut r = *self;
        for _ in 0..k {
            r = r.square();
        }
        r
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
    pub unsafe fn invert(&self) -> Fe8 {
        let t0 = self.square();
        let t1 = t0.square().square();
        let t2 = self.mul(&t1);
        let t3 = t0.mul(&t2);
        let t4 = t3.square();
        let t5 = t2.mul(&t4);
        let t6 = t5.pow2k(5);
        let t7 = t6.mul(&t5);
        let t8 = t7.pow2k(10);
        let t9 = t8.mul(&t7);
        let t10 = t9.pow2k(20);
        let t11 = t10.mul(&t9);
        let t12 = t11.pow2k(10);
        let t13 = t12.mul(&t7);
        let t14 = t13.pow2k(50);
        let t15 = t14.mul(&t13);
        let t16 = t15.pow2k(100);
        let t17 = t16.mul(&t15);
        let t18 = t17.pow2k(50);
        let t19 = t18.mul(&t13);
        t19.pow2k(5).mul(&t3)
    }
}

// ─── lanes for the curve walk ────────────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
impl crate::fast::walk::Lanes for Fe8 {
    const N: usize = 8;
    const NAME: &'static str = "avx512-ifma (8-lane)";

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn pack(fes: &[Fe]) -> Self {
        Fe8::from_fes(fes)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn unpack(&self, out: &mut [Fe]) {
        out.copy_from_slice(&self.to_fes());
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
    #[inline]
    unsafe fn mul(&self, o: &Self) -> Self {
        Fe8::mul(self, o)
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
    #[inline]
    unsafe fn add(&self, o: &Self) -> Self {
        Fe8::add(self, o)
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
    #[inline]
    unsafe fn sub(&self, o: &Self) -> Self {
        Fe8::sub(self, o)
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    unsafe fn words(&self, out: &mut [[u64; 8]; 4]) {
        self.canonical_words(out)
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn splat(fe: &Fe) -> Self {
        Fe8::splat_limbs(&limbs51(fe))
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
    #[inline]
    unsafe fn plus_minus(
        m1: &Self,
        m2: &Self,
        x_yy: &Self,
        m3: &Self,
    ) -> (Self, Self) {
        Fe8::plus_minus(m1, m2, x_yy, m3)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512bw")]
    #[inline]
    unsafe fn sieve_push(
        &self,
        sieve: &crate::fast::check_match::Sieve,
        base_offset: i64,
        sign: i64,
        hits: &mut Vec<crate::fast::walk::Hit>,
    ) {
        // Fast path 1: literal prefix-only sieve with up to 16 head ranges.
        if !sieve.pass_all
            && sieve.tail.is_none()
            && sieve.class_prefixes.is_empty()
            && sieve.class_tail.is_none()
            && sieve.heads.len() <= 16
        {
            let w0 = self.canonical_word0();
            const HI_BSWAP: i64 = 0x0809_0a0b_0c0d_0e0f;
            const LO_BSWAP: i64 = 0x0001_0203_0405_0607;
            let bswap = _mm512_set_epi64(
                HI_BSWAP, LO_BSWAP, HI_BSWAP, LO_BSWAP,
                HI_BSWAP, LO_BSWAP, HI_BSWAP, LO_BSWAP,
            );
            let head = _mm512_shuffle_epi8(w0, bswap);
            let mut hit_mask: u8 = 0;
            for &(lo, hi) in &sieve.heads {
                let diff = _mm512_sub_epi64(head, _mm512_set1_epi64(lo as i64));
                hit_mask |= _mm512_cmple_epu64_mask(
                    diff,
                    _mm512_set1_epi64((hi - lo) as i64),
                );
            }
            if hit_mask != 0 {
                push_prefix_hits(self, hit_mask, base_offset, sign, hits);
            }
            return;
        }

        // Fast path 2: literal suffix-only sieve — vectorize the 128-bit low_bits check.
        if !sieve.pass_all
            && sieve.heads.is_empty()
            && sieve.class_prefixes.is_empty()
            && sieve.class_tail.is_none()
        {
            if let Some(tail) = &sieve.tail {
                let l = self.canonical_limbs();
                let tb = _mm512_srli_epi64(l[4], 44);
                let bit_idx = _mm512_and_si512(tb, _mm512_set1_epi64(63));
                let is_hi = _mm512_cmpge_epu64_mask(tb, _mm512_set1_epi64(64));
                let half = _mm512_mask_blend_epi64(
                    is_hi,
                    _mm512_set1_epi64(tail.low_bits as u64 as i64),
                    _mm512_set1_epi64((tail.low_bits >> 64) as u64 as i64),
                );
                let shifted = _mm512_srlv_epi64(half, bit_idx);
                let cand_mask =
                    _mm512_test_epi64_mask(shifted, _mm512_set1_epi64(1));
                if cand_mask != 0 {
                    push_suffix_hits(&l, cand_mask, sieve, base_offset, sign, hits);
                }
                return;
            }
        }

        // Fast path 3: class-prefix-only sieve — only unpack word0 (head).
        if !sieve.pass_all
            && sieve.heads.is_empty()
            && sieve.tail.is_none()
            && sieve.class_tail.is_none()
            && !sieve.class_prefixes.is_empty()
        {
            let w0 = self.canonical_word0();
            const HI_BSWAP: i64 = 0x0809_0a0b_0c0d_0e0f;
            const LO_BSWAP: i64 = 0x0001_0203_0405_0607;
            let bswap = _mm512_set_epi64(
                HI_BSWAP, LO_BSWAP, HI_BSWAP, LO_BSWAP,
                HI_BSWAP, LO_BSWAP, HI_BSWAP, LO_BSWAP,
            );
            let head_v = _mm512_shuffle_epi8(w0, bswap);
            let mut heads = [0u64; 8];
            _mm512_storeu_si512(heads.as_mut_ptr() as *mut __m512i, head_v);
            let mut hit_mask: u8 = 0;
            for (lane, &h) in heads.iter().enumerate() {
                for cp in &sieve.class_prefixes {
                    if cp.pass_head(h) {
                        hit_mask |= 1u8 << lane;
                        break;
                    }
                }
            }
            if hit_mask != 0 {
                push_prefix_hits(self, hit_mask, base_offset, sign, hits);
            }
            return;
        }

        push_general_hits(self, sieve, base_offset, sign, hits);
    }
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn push_prefix_hits(
    fe: &Fe8,
    mut hit_mask: u8,
    base_offset: i64,
    sign: i64,
    hits: &mut Vec<crate::fast::walk::Hit>,
) {
    let mut words = [[0u64; 8]; 4];
    fe.canonical_words(&mut words);
    while hit_mask != 0 {
        let lane = hit_mask.trailing_zeros() as usize;
        hit_mask &= hit_mask - 1;
        hits.push(crate::fast::walk::Hit {
            offset: sign * (base_offset + lane as i64),
            y: [0, 1, 2, 3].map(|w| words[w][lane]),
        });
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx512f")]
unsafe fn push_suffix_hits(
    l: &[__m512i; 5],
    mut cand_mask: u8,
    sieve: &crate::fast::check_match::Sieve,
    base_offset: i64,
    sign: i64,
    hits: &mut Vec<crate::fast::walk::Hit>,
) {
    let mut words = [[0u64; 8]; 4];
    Fe8::pack_canonical_words(*l, &mut words);
    while cand_mask != 0 {
        let lane = cand_mask.trailing_zeros() as usize;
        cand_mask &= cand_mask - 1;
        if sieve.tail_residue_matches(&words, lane) {
            hits.push(crate::fast::walk::Hit {
                offset: sign * (base_offset + lane as i64),
                y: [0, 1, 2, 3].map(|w| words[w][lane]),
            });
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn push_general_hits(
    fe: &Fe8,
    sieve: &crate::fast::check_match::Sieve,
    base_offset: i64,
    sign: i64,
    hits: &mut Vec<crate::fast::walk::Hit>,
) {
    let mut words = [[0u64; 8]; 4];
    fe.canonical_words(&mut words);
    for lane in 0..8 {
        if sieve.pass(&words, lane) {
            hits.push(crate::fast::walk::Hit {
                offset: sign * (base_offset + lane as i64),
                y: [0, 1, 2, 3].map(|w| words[w][lane]),
            });
        }
    }
}

// ─── 8-lane Edwards points ───────────────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub struct Point8 {
    pub x: Fe8,
    pub y: Fe8,
    pub z: Fe8,
    pub t: Fe8,
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub struct Niels8 {
    pub y_plus_x: Fe8,
    pub y_minus_x: Fe8,
    pub z: Fe8,
    pub t2d: Fe8,
}

#[cfg(target_arch = "x86_64")]
impl Point8 {
    #[target_feature(enable = "avx512f")]
    pub unsafe fn identity() -> Point8 {
        Point8 {
            x: Fe8::zero8(),
            y: Fe8::one8(),
            z: Fe8::one8(),
            t: Fe8::zero8(),
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
    #[inline]
    unsafe fn add_niels(&self, n: &Niels8) -> Point8 {
        let y_plus_x = self.y.add(&self.x);
        let y_minus_x = self.y.sub(&self.x);
        let pp = y_plus_x.mul(&n.y_plus_x);
        let mm = y_minus_x.mul(&n.y_minus_x);
        let tt2d = self.t.mul(&n.t2d);
        let zz = self.z.mul(&n.z);
        let zz2 = zz.add(&zz);
        let cx = pp.sub(&mm);
        let cy = pp.add(&mm);
        let cz = zz2.add(&tt2d);
        let ct = zz2.sub(&tt2d);
        // completed -> extended
        Point8 {
            x: cx.mul(&ct),
            y: cy.mul(&cz),
            z: cz.mul(&ct),
            t: cx.mul(&cy),
        }
    }
}

#[cfg(target_arch = "x86_64")]
const SIMD_W: usize = 5; // comb radix = 2^SIMD_W
#[cfg(target_arch = "x86_64")]
const SIMD_WINDOWS: usize = 256usize.div_ceil(SIMD_W);
#[cfg(target_arch = "x86_64")]
const SIMD_POS: usize = 1 << (SIMD_W - 1); // positive multiples per window
#[cfg(target_arch = "x86_64")]
const SIMD_ENTRIES: usize = 2 * SIMD_POS + 1; // signed digits -POS..POS
#[cfg(target_arch = "x86_64")]
const SIMD_FIELDS: usize = 4;
#[cfg(target_arch = "x86_64")]
const SIMD_ENTRY_U64: usize = SIMD_FIELDS * 5; // 20
#[cfg(target_arch = "x86_64")]
const SIMD_WINDOW_U64: usize = SIMD_ENTRIES * SIMD_ENTRY_U64; // 660
#[cfg(target_arch = "x86_64")]
pub const SIMD_TABLE_LEN: usize = SIMD_WINDOWS * SIMD_WINDOW_U64;

#[cfg(target_arch = "x86_64")]
pub fn build_simd_table() -> [u64; SIMD_TABLE_LEN] {
    use crate::fast::group::{edwards_d2, Niels};
    use crate::fast::BASE;

    let d2 = edwards_d2();
    let ident = Niels {
        y_plus_x: crate::fast::field::Fe::ONE,
        y_minus_x: crate::fast::field::Fe::ONE,
        z: crate::fast::field::Fe::ONE,
        t2d: crate::fast::field::Fe::ZERO,
    };
    let neg = |n: &Niels| Niels {
        y_plus_x: n.y_minus_x,
        y_minus_x: n.y_plus_x,
        z: n.z,
        t2d: n.t2d.negate(),
    };

    let mut table = [0u64; SIMD_TABLE_LEN];
    let mut off = 0usize;
    let mut cur = BASE; // 32^i * B
    for _ in 0..SIMD_WINDOWS {
        let cur_niels = cur.as_niels(&d2);
        // positive multiples 1..=SIMD_POS of cur
        let mut mult = cur;
        let mut pos = [cur_niels; SIMD_POS];
        pos[0] = cur.as_niels(&d2);
        for k in 1..SIMD_POS {
            mult = mult.add_niels(&cur_niels);
            pos[k] = mult.as_niels(&d2);
        }
        for e in 0..SIMD_ENTRIES {
            let digit = e as i32 - SIMD_POS as i32;
            let niels = if digit == 0 {
                ident
            } else if digit > 0 {
                pos[(digit - 1) as usize]
            } else {
                neg(&pos[(-digit - 1) as usize])
            };
            for f in
                [niels.y_plus_x, niels.y_minus_x, niels.z, niels.t2d]
            {
                let limbs = limbs51(&f);
                table[off..off + 5].copy_from_slice(&limbs);
                off += 5;
            }
        }
        // cur *= 2^SIMD_W
        for _ in 0..SIMD_W {
            cur = cur.double();
        }
    }
    debug_assert_eq!(off, SIMD_TABLE_LEN);
    table
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn to_radix(bytes: &[u8; 32]) -> [i8; SIMD_WINDOWS] {
    let mask = (1u16 << SIMD_W) - 1;
    let mut d = [0i8; SIMD_WINDOWS];
    for (i, di) in d.iter_mut().enumerate() {
        let bit = SIMD_W * i;
        let byte = bit / 8;
        let off = bit % 8;
        let lo = bytes[byte] as u16;
        let hi = if byte + 1 < 32 {
            bytes[byte + 1] as u16
        } else {
            0
        };
        *di = (((lo | (hi << 8)) >> off) & mask) as i8;
    }
    // Signed-convert: fold digits > 2^(W-1) down, carrying up.
    let pos = SIMD_POS as i8;
    let mut carry = 0i8;
    for i in 0..SIMD_WINDOWS - 1 {
        d[i] += carry;
        carry = (d[i] + pos) >> SIMD_W;
        d[i] -= carry << SIMD_W;
    }
    d[SIMD_WINDOWS - 1] += carry;
    d
}

#[cfg(target_arch = "x86_64")]
impl Niels8 {
    #[target_feature(enable = "avx512f")]
    unsafe fn gather(
        table: &[u64],
        i: usize,
        idx: &[usize; 8],
    ) -> Niels8 {
        let wbase = i * SIMD_WINDOW_U64;
        // fields[field][limb][lane] — uninit: every slot is written before read.
        let mut fields =
            MaybeUninit::<[[[u64; 8]; 5]; SIMD_FIELDS]>::uninit();
        let fields = &mut *fields.as_mut_ptr();
        for lane in 0..8 {
            let ebase = wbase + idx[lane] * SIMD_ENTRY_U64;
            for f in 0..SIMD_FIELDS {
                for m in 0..5 {
                    fields[f][m][lane] = table[ebase + f * 5 + m];
                }
            }
        }
        let mk = |f: usize| Fe8 {
            l: [
                _mm512_loadu_si512(
                    fields[f][0].as_ptr() as *const __m512i
                ),
                _mm512_loadu_si512(
                    fields[f][1].as_ptr() as *const __m512i
                ),
                _mm512_loadu_si512(
                    fields[f][2].as_ptr() as *const __m512i
                ),
                _mm512_loadu_si512(
                    fields[f][3].as_ptr() as *const __m512i
                ),
                _mm512_loadu_si512(
                    fields[f][4].as_ptr() as *const __m512i
                ),
            ],
        };
        Niels8 {
            y_plus_x: mk(0),
            y_minus_x: mk(1),
            z: mk(2),
            t2d: mk(3),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn prefetch_entries(
    table: &[u64],
    window: usize,
    idx: &[usize; 8],
) {
    let wbase = window * SIMD_WINDOW_U64;
    for lane in 0..8 {
        let ebase = wbase + idx[lane] * SIMD_ENTRY_U64;
        let ptr = table.as_ptr().add(ebase) as *const i8;
        // Each Niels entry is 160 bytes; two lines covers the scalar gather loads.
        _mm_prefetch(ptr, _MM_HINT_T1);
        _mm_prefetch(ptr.add(64), _MM_HINT_T1);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
pub unsafe fn scalarmult8(
    scalars: &[[u8; 32]; 8],
    table: &[u64],
) -> Point8 {
    let mut digits = [[0i8; SIMD_WINDOWS]; 8];
    for lane in 0..8 {
        digits[lane] = to_radix(&scalars[lane]);
    }
    let mut acc = Point8::identity();
    for i in 0..SIMD_WINDOWS {
        let mut idx = [0usize; 8];
        for lane in 0..8 {
            idx[lane] =
                (digits[lane][i] as i32 + SIMD_POS as i32) as usize;
        }
        if i + 1 < SIMD_WINDOWS {
            let mut next_idx = [0usize; 8];
            for lane in 0..8 {
                next_idx[lane] = (digits[lane][i + 1] as i32
                    + SIMD_POS as i32)
                    as usize;
            }
            prefetch_entries(table, i + 1, &next_idx);
        }
        let n = Niels8::gather(table, i, &idx);
        acc = acc.add_niels(&n);
    }
    acc
}

#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
pub unsafe fn compress8(p: &Point8) -> [[u8; 32]; 8] {
    let recip = p.z.invert();
    write_compressed(p, &recip)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
#[inline]
unsafe fn write_compressed(p: &Point8, zinv: &Fe8) -> [[u8; 32]; 8] {
    let x = p.x.mul(zinv);
    let y = p.y.mul(zinv);
    let ybytes = y.to_bytes8();
    let xbytes = x.to_bytes8();
    let mut out = [[0u8; 32]; 8];
    for lane in 0..8 {
        out[lane] = ybytes[lane];
        out[lane][31] |= (xbytes[lane][0] & 1) << 7;
    }
    out
}

#[cfg(target_arch = "x86_64")]
pub const MAX_GROUPS: usize = 64;

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512ifma,avx512dq")]
pub unsafe fn batch_compress(points: &[Point8], out: &mut [[u8; 32]]) {
    let n = points.len();
    assert!(n <= MAX_GROUPS && out.len() >= n * 8);
    if n == 0 {
        return;
    }
    // Prefix products of Z: tmp[i] = Z[0]*...*Z[i].
    let mut tmp = [Fe8::one8(); MAX_GROUPS];
    tmp[0] = points[0].z;
    for i in 1..n {
        tmp[i] = tmp[i - 1].mul(&points[i].z);
    }
    // One inversion for the whole batch.
    let mut inv = tmp[n - 1].invert();
    // Back-substitute: zinv[i] = inv * tmp[i-1]; peel inv *= Z[i].
    let mut i = n - 1;
    while i > 0 {
        let zinv = inv.mul(&tmp[i - 1]);
        let outs = write_compressed(&points[i], &zinv);
        out[i * 8..i * 8 + 8].copy_from_slice(&outs);
        inv = inv.mul(&points[i].z);
        i -= 1;
    }
    let outs = write_compressed(&points[0], &inv);
    out[0..8].copy_from_slice(&outs);
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::fast::field::Fe;

    // Simple deterministic PRNG for test inputs.
    fn rng_bytes(state: &mut u64) -> [u8; 32] {
        let mut out = [0u8; 32];
        for chunk in out.chunks_mut(8) {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            chunk.copy_from_slice(&state.to_le_bytes());
        }
        out
    }

    fn fill8(state: &mut u64) -> [[u8; 32]; 8] {
        let mut a = [[0u8; 32]; 8];
        for x in a.iter_mut() {
            *x = rng_bytes(state);
        }
        a
    }

    #[test]
    fn roundtrip_bytes() {
        if !available() {
            eprintln!("skip: no IFMA");
            return;
        }
        let mut st = 0x1234_5678_9abc_def1u64;
        for _ in 0..500 {
            let ins = fill8(&mut st);
            // Reduce inputs to canonical form so comparison is well-defined.
            let expect: Vec<[u8; 32]> = ins
                .iter()
                .map(|b| Fe::from_bytes(b).to_bytes())
                .collect();
            let got = unsafe { Fe8::from_bytes8(&ins).to_bytes8() };
            for lane in 0..8 {
                assert_eq!(
                    got[lane],
                    expect[lane].as_slice(),
                    "roundtrip lane {lane}"
                );
            }
        }
    }

    #[test]
    fn canonical_words_match_to_bytes() {
        if !available() {
            return;
        }
        let check = |fe: Fe8| unsafe {
            let mut words = [[0u64; 8]; 4];
            fe.canonical_words(&mut words);
            for (lane, bytes) in fe.to_bytes8().iter().enumerate() {
                for i in 0..4 {
                    assert_eq!(
                        words[i][lane].to_le_bytes(),
                        bytes[8 * i..8 * i + 8],
                        "lane {lane} word {i}"
                    );
                }
            }
        };
        let mut st = 0x2468_ace0_1357_9bdfu64;
        for _ in 0..2000 {
            let (a, b) = (fill8(&mut st), fill8(&mut st));
            unsafe {
                let (a, b) =
                    (Fe8::from_bytes8(&a), Fe8::from_bytes8(&b));
                check(a);
                check(a.mul(&b));
                check(a.sub(&b));
                check(a.add(&b));
            }
        }
        // Around the modulus: p - 1, p, p + 1, 2^255 - 1 and friends,
        // as loose limbs that are not yet reduced.
        const M: u64 = (1 << 51) - 1;
        let edge = [
            [0, 0, 0, 0, 0],
            [M - 19, M, M, M, M],
            [M - 18, M, M, M, M],
            [M - 17, M, M, M, M],
            [M, M, M, M, M],
            [M + 1, M, M, M, M],
            [M - 18, M + 1, M, M, M],
            [M + (1 << 17), M + 5, M + 5, M + 5, M + 5],
        ];
        let mut limbs = [[0u64; 8]; 5];
        for (lane, l) in edge.iter().enumerate() {
            for i in 0..5 {
                limbs[i][lane] = l[i];
            }
        }
        check(unsafe { Fe8::from_limbs(&limbs) });
    }

    fn check_binop(
        scalar: impl Fn(&Fe, &Fe) -> Fe,
        simd: unsafe fn(&Fe8, &Fe8) -> Fe8,
        name: &str,
    ) {
        if !available() {
            eprintln!("skip {name}: no IFMA");
            return;
        }
        let mut st = 0xdead_beef_0000_0001u64;
        for _ in 0..2000 {
            let a = fill8(&mut st);
            let b = fill8(&mut st);
            let mut expect = [[0u8; 32]; 8];
            for lane in 0..8 {
                let fa = Fe::from_bytes(&a[lane]);
                let fb = Fe::from_bytes(&b[lane]);
                expect[lane] = scalar(&fa, &fb).to_bytes();
            }
            let got = unsafe {
                let fa = Fe8::from_bytes8(&a);
                let fb = Fe8::from_bytes8(&b);
                simd(&fa, &fb).to_bytes8()
            };
            for lane in 0..8 {
                assert_eq!(
                    got[lane], expect[lane],
                    "{name} lane {lane}"
                );
            }
        }
    }

    #[test]
    fn mul_matches_scalar() {
        check_binop(|a, b| a.mul(b), |a, b| unsafe { a.mul(b) }, "mul");
    }

    #[test]
    fn add_matches_scalar() {
        check_binop(|a, b| a.add(b), |a, b| unsafe { a.add(b) }, "add");
    }

    // Chained multiply: feeds a mul's output back into another mul, which is
    // where an out-of-range limb (>= 2^52) would surface as truncation.
    #[test]
    fn mul_chained_matches_scalar() {
        use crate::fast::field::Fe;
        if !available() {
            return;
        }
        let mut st = 0x1357_9bdf_2468_ace0u64;
        for _ in 0..1000 {
            let a = fill8(&mut st);
            let b = fill8(&mut st);
            let c = fill8(&mut st);
            let got = unsafe {
                Fe8::from_bytes8(&a)
                    .mul(&Fe8::from_bytes8(&b))
                    .mul(&Fe8::from_bytes8(&c))
                    .to_bytes8()
            };
            for lane in 0..8 {
                let expect = Fe::from_bytes(&a[lane])
                    .mul(&Fe::from_bytes(&b[lane]))
                    .mul(&Fe::from_bytes(&c[lane]))
                    .to_bytes();
                assert_eq!(got[lane], expect, "lane {lane}");
            }
        }
    }

    #[test]
    fn sub_matches_scalar() {
        check_binop(|a, b| a.sub(b), |a, b| unsafe { a.sub(b) }, "sub");
    }

    #[test]
    fn square_matches_scalar() {
        if !available() {
            return;
        }
        let mut st = 0x0f0f_0f0f_1234_5678u64;
        for _ in 0..2000 {
            let a = fill8(&mut st);
            let mut expect = [[0u8; 32]; 8];
            for lane in 0..8 {
                expect[lane] = Fe::from_bytes(&a[lane])
                    .square()
                    .to_bytes();
            }
            let got = unsafe {
                Fe8::from_bytes8(&a)
                    .square()
                    .to_bytes8()
            };
            for lane in 0..8 {
                assert_eq!(
                    got[lane], expect[lane],
                    "square lane {lane}"
                );
            }
        }
    }

    #[test]
    fn invert_matches_scalar() {
        if !available() {
            return;
        }
        let mut st = 0xabcd_1234_5678_9999u64;
        for _ in 0..500 {
            let a = fill8(&mut st);
            let mut expect = [[0u8; 32]; 8];
            for lane in 0..8 {
                expect[lane] = Fe::from_bytes(&a[lane])
                    .invert()
                    .to_bytes();
            }
            let got = unsafe {
                Fe8::from_bytes8(&a)
                    .invert()
                    .to_bytes8()
            };
            for lane in 0..8 {
                assert_eq!(
                    got[lane], expect[lane],
                    "invert lane {lane}"
                );
            }
        }
    }

    #[test]
    fn add_niels8_identity_plus_base() {
        use crate::fast::group::edwards_d2;
        if !available() {
            return;
        }
        let d2 = edwards_d2();
        let n = crate::fast::BASE.as_niels(&d2); // 1*B in Niels form
        let to8 = |f: &Fe| unsafe { Fe8::splat_limbs(&limbs51(f)) };
        let n8 = Niels8 {
            y_plus_x: to8(&n.y_plus_x),
            y_minus_x: to8(&n.y_minus_x),
            z: to8(&n.z),
            t2d: to8(&n.t2d),
        };
        let got = unsafe {
            let acc = Point8::identity().add_niels(&n8);
            compress8(&acc)
        };
        let mut expect = [0x66u8; 32];
        expect[0] = 0x58;
        assert_eq!(got[0], expect, "identity + 1*B");
    }

    #[test]
    fn compress8_of_basepoint() {
        if !available() {
            return;
        }
        // Broadcast the scalar BASE point into all 8 lanes, compress.
        let b = crate::fast::BASE;
        let to8 = |f: &Fe| unsafe { Fe8::splat_limbs(&limbs51(f)) };
        let p = Point8 {
            x: to8(&b.x),
            y: to8(&b.y),
            z: to8(&b.z),
            t: to8(&b.t),
        };
        let got = unsafe { compress8(&p) };
        let mut expect = [0x66u8; 32];
        expect[0] = 0x58;
        assert_eq!(got[0], expect, "compress8 basepoint");
    }

    #[test]
    fn compress8_of_identity() {
        if !available() {
            return;
        }
        let p = unsafe { Point8::identity() };
        let got = unsafe { compress8(&p) };
        let mut expect = [0u8; 32];
        expect[0] = 1;
        assert_eq!(got[0], expect, "compress8 identity");
    }

    #[test]
    fn scalarmult8_matches_scalar_comb() {
        if !available() {
            return;
        }
        let table = build_simd_table();
        // Smallest-first probe: single small scalar in every lane.
        for k in [1u8, 2, 3, 5, 16, 17] {
            let mut sc = [[0u8; 32]; 8];
            for s in sc.iter_mut() {
                s[0] = k;
            }
            let got = unsafe { compress8(&scalarmult8(&sc, &table)) };
            let expect =
                crate::fast::scalarmult_compress_scalar(&sc[0]);
            assert_eq!(got[0], expect, "single-window scalar k={k}");
        }
        let mut st = 0x9999_7777_3333_1111u64;
        for _ in 0..100 {
            let mut scalars = fill8(&mut st);
            // Clamp each so they are valid scalars (matches grind usage).
            for s in scalars.iter_mut() {
                s[0] &= 248;
                s[31] &= 63;
                s[31] |= 64;
            }
            let got =
                unsafe { compress8(&scalarmult8(&scalars, &table)) };
            for lane in 0..8 {
                let expect = crate::fast::scalarmult_compress_scalar(
                    &scalars[lane],
                );
                assert_eq!(got[lane], expect, "lane {lane}");
            }
        }
    }

    #[test]
    fn batch_compress_matches_compress8() {
        if !available() {
            return;
        }
        let table = build_simd_table();
        let mut st = 0x0bad_c0de_1234_5678u64;
        let n = 10usize;
        let mut points = Vec::new();
        let mut per_group = Vec::new();
        for _ in 0..n {
            let mut scalars = fill8(&mut st);
            for s in scalars.iter_mut() {
                s[0] &= 248;
                s[31] &= 63;
                s[31] |= 64;
            }
            let p = unsafe { scalarmult8(&scalars, &table) };
            per_group.extend_from_slice(&unsafe { compress8(&p) });
            points.push(p);
        }
        let mut batched = vec![[0u8; 32]; n * 8];
        unsafe { batch_compress(&points, &mut batched) };
        assert_eq!(batched, per_group);
    }

    #[test]
    fn keygen8_matches_dalek() {
        use ed25519_dalek::SigningKey;
        use sha2::{Digest, Sha512};
        if !available() {
            eprintln!("skip: no IFMA");
            return;
        }
        let table = build_simd_table();
        let mut st = 0x5555_1111_aaaa_2222u64;
        for _ in 0..200 {
            // 8 random seeds.
            let seeds = fill8(&mut st);
            let mut scalars = [[0u8; 32]; 8];
            for lane in 0..8 {
                let h: [u8; 64] = Sha512::digest(seeds[lane]).into();
                let mut s = [0u8; 32];
                s.copy_from_slice(&h[..32]);
                s[0] &= 248;
                s[31] &= 63;
                s[31] |= 64;
                scalars[lane] = s;
            }
            let got = unsafe {
                let p = scalarmult8(&scalars, &table);
                compress8(&p)
            };
            for lane in 0..8 {
                let theirs = SigningKey::from_bytes(&seeds[lane])
                    .verifying_key()
                    .to_bytes();
                assert_eq!(got[lane], theirs, "keygen8 lane {lane}");
            }
        }
    }
}
