//! Grind ed25519 keys by walking the curve instead of hashing seeds.
//!
//! A seed-based grind pays SHA-512 plus a fixed-base scalar
//! multiplication (~50 point additions) for every candidate. But an
//! ed25519 signature never needs the seed: it needs the scalar `a` with
//! `A = a·B`, and a 32-byte nonce prefix that can be any secret random
//! string. So pick one random scalar `c`, compute `C = c·B` once, and
//! from then on visit neighbours: `(c ± i)·B = C ± i·B`. The scalar of
//! every point visited is known by counting.
//!
//! Three observations make a neighbour cost 4 field multiplications.
//!
//! **x is not needed.** A compressed point is y plus the sign of x, and
//! the point with the other sign is the negation, whose scalar is
//! `-(c ± i)`. So each y is two keys, and the sieve (see `check_match`)
//! tests both from y alone. Only a candidate that passes pays for a real
//! scalar multiplication, which settles the sign and re-derives the key
//! independently of everything in this file.
//!
//! **The denominators are free.** With `C = (x1, y1)` and a table point
//! `Q = i·B = (x2, y2)`, the addition law that does not involve the
//! curve constant d reads `y(C + Q) = (x1·y1 - x2·y2)/(x1·y2 - y1·x2)`.
//! Dividing through by `y1·y2`, and negating `x2` for `C - Q`:
//!
//! ```text
//!     y(C + Q) = (x1/y2 - x2/y1) / (x1/y1 - x2/y2)
//!     y(C - Q) = (x1/y2 + x2/y1) / (x1/y1 + x2/y2)
//! ```
//!
//! Put both over the common denominator `D = (x1/y1)² - (x2/y2)²`. The
//! second term of D is a table entry, so D costs one subtraction, and
//! the numerators, expanded and divided by `x1`, become `U ± W` with
//!
//! ```text
//!     U = (x1/y1)·(1/y2) - 1/(x1·y1)·(x2²/y2)
//!     W =         x2/y2² - (1/y1²)·x2
//! ```
//!
//! which is three multiplications of table entries by numbers that are
//! fixed for the sweep. (This law fails only for `C = ±Q`, which a
//! random 252-bit `c` does not hit.)
//!
//! **One inversion serves a whole sweep.** Montgomery's trick inverts
//! every D with a single field inversion and three multiplications
//! each; the stray factor `x1` rides along on the inverse. Two more
//! multiplications turn `U ± W` into the two y. Total: eight for the
//! pair `C ± Q`, and both y are again two keys each.
//!
//! All of it is data-parallel: the table is packed into SIMD lanes
//! (`Lanes`), so the same code runs one field element at a time or
//! eight.
//!
//! The resulting scalar is a uniformly random element of Z/ℓ. It is not
//! "clamped": clamping is a property of scalars derived from a seed and
//! plays no part in signing or verification.

use super::{
    check_match::{Sieve, Words},
    comb_table,
    field::{batch_invert, Fe},
    grind_done,
    group::edwards_d,
    scalarmult_base, MatchTargets, BASE,
};
use crate::{credit_kinds, unfilled_mask, TOTAL_ATTEMPTS};
use curve25519_dalek::{EdwardsPoint, Scalar};
use rand::{rngs::OsRng, RngCore};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::sync::atomic::Ordering;

/// Table points per sweep. A sweep visits `C ± i·B` for `i` in
/// `1..=PAIRS`, then moves the centre `2·PAIRS + 1` steps on. More
/// pairs spread the one inversion thinner; fewer keep the table and
/// the sweep's scratch space (320 bytes per pair) inside L2.
pub const PAIRS: usize = 1024;

/// A pack of field elements processed in lockstep.
///
/// # Safety
/// Implementations may require CPU features. Callers must have checked
/// them, and must reach these methods from a function compiled with the
/// same features so that they inline.
pub trait Lanes: Copy {
    const N: usize;
    const NAME: &'static str;
    /// `fes.len() == N`.
    unsafe fn pack(fes: &[Fe]) -> Self;
    /// `out.len() == N`.
    unsafe fn unpack(&self, out: &mut [Fe]);
    unsafe fn mul(&self, o: &Self) -> Self;
    unsafe fn add(&self, o: &Self) -> Self;
    unsafe fn sub(&self, o: &Self) -> Self;
    /// Canonical little-endian words of each lane.
    unsafe fn words(&self, out: &mut Words);

    #[inline(always)]
    unsafe fn plus_minus(
        m1: &Self,
        m2: &Self,
        x_yy: &Self,
        m3: &Self,
    ) -> (Self, Self) {
        let u = m1.sub(m2);
        let w = x_yy.sub(m3);
        (u.add(&w), u.sub(&w))
    }

    #[inline(always)]
    unsafe fn sieve_push(
        &self,
        sieve: &Sieve,
        base_offset: i64,
        sign: i64,
        hits: &mut Vec<Hit>,
    ) {
        let mut words = [[0u64; 8]; 4];
        self.words(&mut words);
        for lane in 0..Self::N {
            if sieve.pass(&words, lane) {
                hits.push(Hit {
                    offset: sign * (base_offset + lane as i64),
                    y: [0, 1, 2, 3].map(|w| words[w][lane]),
                });
            }
        }
    }

    #[inline(always)]
    unsafe fn splat(fe: &Fe) -> Self {
        Self::pack(&[*fe; 8][..Self::N])
    }
}

impl Lanes for Fe {
    const N: usize = 1;
    const NAME: &'static str = "scalar";

    #[inline(always)]
    unsafe fn pack(fes: &[Fe]) -> Self {
        fes[0]
    }
    #[inline(always)]
    unsafe fn unpack(&self, out: &mut [Fe]) {
        out[0] = *self;
    }
    #[inline(always)]
    unsafe fn mul(&self, o: &Self) -> Self {
        Fe::mul(self, o)
    }
    #[inline(always)]
    unsafe fn add(&self, o: &Self) -> Self {
        Fe::add(self, o)
    }
    #[inline(always)]
    unsafe fn sub(&self, o: &Self) -> Self {
        Fe::sub(self, o)
    }
    #[inline(always)]
    unsafe fn words(&self, out: &mut Words) {
        let bytes = self.to_bytes();
        for (i, word) in bytes
            .as_chunks::<8>()
            .0
            .iter()
            .enumerate()
        {
            out[i][0] = u64::from_le_bytes(*word);
        }
    }
}

/// Affine `(x, y, d·x·y)` of `i·B` for `i` in `1..=n`.
fn small_multiples(n: usize) -> Vec<[Fe; 3]> {
    let d = edwards_d();
    let step = BASE.as_niels(&d.add(&d));
    let mut points = Vec::with_capacity(n);
    let mut p = BASE;
    for _ in 0..n {
        points.push(p);
        p = p.add_niels(&step);
    }
    let mut zinv: Vec<Fe> = points.iter().map(|p| p.z).collect();
    batch_invert(&mut zinv);
    points
        .iter()
        .zip(&zinv)
        .map(|(p, zinv)| {
            let (x, y) = (p.x.mul(zinv), p.y.mul(zinv));
            [x, y, x.mul(&y).mul(&d)]
        })
        .collect()
}

pub fn random_scalar() -> Scalar {
    let mut wide = [0u8; 64];
    OsRng.fill_bytes(&mut wide);
    Scalar::from_bytes_mod_order_wide(&wide)
}

/// Numerator-side precomputed fields for one pack of table points `Q = (x, y)`.
/// Kept separate from `rr` so the forward pass streams only `rr` and `before`.
#[derive(Clone, Copy)]
struct NumEntry<L> {
    /// `1/y`
    yinv: L,
    /// `x²/y`
    xx_y: L,
    /// `x/y²`
    x_yy: L,
    x: L,
}

/// A candidate the sieve let through: `C + offset·B` has this y.
pub struct Hit {
    pub offset: i64,
    pub y: [u64; 4],
}

pub struct Walker<L: Lanes> {
    /// `(x/y)²` for each pack; lane `l` of `rr[v]` is `(v·N + l + 1)·B`.
    rr: Vec<L>,
    /// Numerator fields for each pack (read only in the backward pass).
    num: Vec<NumEntry<L>>,
    /// `(x, y, d·x·y)` of `(2·PAIRS + 1)·B`, the step between centres.
    stride: [Fe; 3],
    /// Running prefix products of `D` (2 interleaved chains: even/odd `v`).
    before: Vec<L>,
    /// The centre `C = centre·B`: affine x, y and their inverses.
    centre: Scalar,
    x: Fe,
    y: Fe,
    xinv: Fe,
    yinv: Fe,
}

impl<L: Lanes> Walker<L> {
    #[inline(always)]
    pub unsafe fn new(centre: Scalar) -> Self {
        assert_eq!(PAIRS % (2 * L::N), 0);
        let multiples = small_multiples(2 * PAIRS + 1);
        let mut yinv: Vec<Fe> = multiples[..PAIRS]
            .iter()
            .map(|p| p[1])
            .collect();
        batch_invert(&mut yinv);
        let entries: Vec<[Fe; 5]> = multiples
            .iter()
            .zip(&yinv)
            .map(|(&[x, _, _], yinv)| {
                let r = x.mul(yinv);
                [*yinv, x.mul(&r), r.mul(yinv), x, r.square()]
            })
            .collect();
        let mut rr = Vec::with_capacity(PAIRS / L::N);
        let mut num = Vec::with_capacity(PAIRS / L::N);
        for pack in entries.chunks_exact(L::N) {
            let field = |f: usize| {
                let fes: Vec<Fe> =
                    pack.iter().map(|e| e[f]).collect();
                L::pack(&fes)
            };
            rr.push(field(4));
            num.push(NumEntry {
                yinv: field(0),
                xx_y: field(1),
                x_yy: field(2),
                x: field(3),
            });
        }
        let one = L::splat(&Fe::ONE);
        let mut walker = Walker {
            before: vec![one; rr.len()],
            rr,
            num,
            stride: multiples[2 * PAIRS],
            centre,
            x: Fe::ZERO,
            y: Fe::ONE,
            xinv: Fe::ZERO,
            yinv: Fe::ONE,
        };
        walker.jump(centre);
        walker
    }

    /// Restart the walk somewhere else.
    pub fn jump(&mut self, centre: Scalar) {
        let point = scalarmult_base(&centre.to_bytes(), comb_table());
        let zinv = point.z.invert();
        (self.x, self.y) = (point.x.mul(&zinv), point.y.mul(&zinv));
        (self.xinv, self.yinv) = (self.x.invert(), self.y.invert());
        self.centre = centre;
    }

    /// Compute y of `C ± i·B` for `i` in `1..=PAIRS`, record the ones
    /// `sieve` lets through, and move `C` on by `(2·PAIRS + 1)·B`.
    /// Returns the scalar of the centre that the hits are relative to.
    #[inline(always)]
    pub unsafe fn sweep(
        &mut self,
        sieve: &Sieve,
        hits: &mut Vec<Hit>,
    ) -> Scalar {
        let (x1, y1) = (self.x, self.y);
        // The centre's side of U, W and D (see the module docs).
        let r1 = x1.mul(&self.yinv);
        let (u_yinv, u_xx_y, w_x, rr1) = (
            L::splat(&r1),
            L::splat(&self.xinv.mul(&self.yinv)),
            L::splat(&self.yinv.square()),
            L::splat(&r1.square()),
        );

        // Forward: two interleaved running products of D to hide mul latency.
        let len = self.rr.len();
        let mut prod0 = L::splat(&Fe::ONE);
        let mut prod1 = prod0;
        let mut v = 0;
        while v < len {
            let d0 = rr1.sub(&self.rr[v]);
            let d1 = rr1.sub(&self.rr[v + 1]);
            self.before[v] = prod0;
            self.before[v + 1] = prod1;
            prod0 = prod0.mul(&d0);
            prod1 = prod1.mul(&d1);
            v += 2;
        }

        // The step to the next centre C' = C + S uses the complete law
        //     x' = (x1·y2 + y1·x2)/(1 + k)     k = d·x1·x2·y1·y2
        //     y' = (y1·y2 + x1·x2)/(1 - k)
        // and wants 1/x' and 1/y' too. Its four divisors join both
        // chains' products in the sweep's single inversion.
        let [sx, sy, sdxy] = self.stride;
        let k = x1.mul(&y1).mul(&sdxy);
        let (kp, km) = (Fe::ONE.add(&k), Fe::ONE.sub(&k));
        let xn = x1.mul(&sy).add(&y1.mul(&sx));
        let yn = y1.mul(&sy).add(&x1.mul(&sx));
        let n = L::N;
        let mut inverses = [Fe::ONE; 20];
        prod0.unpack(&mut inverses[..n]);
        prod1.unpack(&mut inverses[n..2 * n]);
        inverses[2 * n..2 * n + 4].copy_from_slice(&[kp, km, xn, yn]);
        batch_invert(&mut inverses[..2 * n + 4]);
        self.x = xn.mul(&inverses[2 * n]);
        self.y = yn.mul(&inverses[2 * n + 1]);
        self.xinv = kp.mul(&inverses[2 * n + 2]);
        self.yinv = km.mul(&inverses[2 * n + 3]);

        // Backward: peel 1/D off both chains, compute U ± W on the fly,
        // and sieve each y vector directly in SIMD. Dispatch sieve mode
        // outside the loop so the hot body has no mode branches or bloat.
        let x1_splat = L::splat(&x1);
        let mut invs = [
            L::pack(&inverses[..n]).mul(&x1_splat),
            L::pack(&inverses[n..2 * n]).mul(&x1_splat),
        ];
        for idx in (0..len).rev() {
            let chain = idx & 1;
            let q = &self.num[idx];
            let d = rr1.sub(&self.rr[idx]);
            let r_inv = invs[chain].mul(&self.before[idx]);
            invs[chain] = invs[chain].mul(&d);
            let (plus, minus) = L::plus_minus(
                &u_yinv.mul(&q.yinv),
                &u_xx_y.mul(&q.xx_y),
                &q.x_yy,
                &w_x.mul(&q.x),
            );
            let base = (idx * n + 1) as i64;
            plus.mul(&r_inv).sieve_push(sieve, base, 1, hits);
            minus.mul(&r_inv).sieve_push(sieve, base, -1, hits);
        }

        let centre = self.centre;
        self.centre += Scalar::from(2 * PAIRS as u64 + 1);
        centre
    }
}

/// A key the walk found: `pubkey = scalar·B` matches the patterns in
/// `mask`.
pub struct Found {
    pub scalar: Scalar,
    pub pubkey: [u8; 32],
    pub mask: u64,
}

/// Run the exact matcher on both signs of a hit, and for each one that
/// matches work out its scalar. The public key is recomputed from the
/// scalar with curve25519-dalek, so nothing the walk got wrong can
/// produce a key that does not match its secret.
pub fn resolve(
    centre: &Scalar,
    hit: &Hit,
    targets: &MatchTargets,
    active: u64,
) -> Vec<Found> {
    let mut y = [0u8; 32];
    for (bytes, word) in y
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(hit.y)
    {
        *bytes = word.to_le_bytes();
    }
    let with_sign = |sign: u8| {
        let mut pubkey = y;
        pubkey[31] |= sign << 7;
        pubkey
    };
    let masks = [0, 1]
        .map(|s| targets.match_mask_active(&with_sign(s), active));
    if masks == [0, 0] {
        return Vec::new();
    }

    let steps = Scalar::from(hit.offset.unsigned_abs());
    let scalar = if hit.offset < 0 {
        centre - steps
    } else {
        centre + steps
    };
    let point = EdwardsPoint::mul_base(&scalar)
        .compress()
        .to_bytes();
    let sign = point[31] >> 7;
    assert_eq!(point, with_sign(sign), "walk left the curve");

    [sign, sign ^ 1]
        .into_iter()
        .filter(|&s| masks[s as usize] != 0)
        .map(|s| Found {
            scalar: if s == sign { scalar } else { -scalar },
            pubkey: with_sign(s),
            mask: masks[s as usize],
        })
        .collect()
}

/// Resolve a `(centre, offset)` hit reported by a GPU walk kernel by
/// independently deriving `(centre + offset)·B` with `curve25519-dalek`
/// and testing both signs against `targets`.
#[cfg(all(feature = "gpu", not(feature = "opencl"), not(feature = "metal")))]
pub fn resolve_offset(
    centre: &Scalar,
    offset: i64,
    targets: &MatchTargets,
    active: u64,
) -> Vec<Found> {
    let steps = Scalar::from(offset.unsigned_abs());
    let scalar = if offset < 0 {
        centre - steps
    } else {
        centre + steps
    };
    let point = EdwardsPoint::mul_base(&scalar)
        .compress()
        .to_bytes();
    let mut neg_point = point;
    neg_point[31] ^= 0x80;
    let mut out = Vec::new();
    let m_pos = targets.match_mask_active(&point, active);
    if m_pos != 0 {
        out.push(Found {
            scalar,
            pubkey: point,
            mask: m_pos,
        });
    }
    let m_neg = targets.match_mask_active(&neg_point, active);
    if m_neg != 0 {
        out.push(Found {
            scalar: -scalar,
            pubkey: neg_point,
            mask: m_neg,
        });
    }
    out
}

// ─── multi-threaded grind ────────────────────────────────────────────────────

#[inline(always)]
unsafe fn grind<L: Lanes>(
    targets: &MatchTargets,
    min_count: u32,
    max_count: u32,
    on_found: &(dyn Fn(&Found) + Sync),
) {
    let mut walker = Walker::<L>::new(random_scalar());
    let mut hits = Vec::new();
    let mut active = unfilled_mask(max_count);
    let mut sieve = targets.sieve(active);

    while !grind_done(min_count) {
        let now = unfilled_mask(max_count);
        if now != active {
            active = now;
            sieve = targets.sieve(active);
        }
        let centre = walker.sweep(&sieve, &mut hits);
        TOTAL_ATTEMPTS.fetch_add(
            2 * PAIRS as u64 * sieve.keys_per_y,
            Ordering::Relaxed,
        );

        // Keys from one walk are related: P and -P have scalars a and
        // -a, and neighbours differ by a small known multiple of B, so
        // whoever holds one secret could find the others. A walk
        // therefore yields a single key, then starts over elsewhere.
        let found = hits
            .drain(..)
            .flat_map(|hit| resolve(&centre, &hit, targets, active))
            .find(|found| credit_kinds(found.mask, max_count));
        if let Some(found) = found {
            on_found(&found);
            walker.jump(random_scalar());
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512ifma,avx512dq,avx512bw")]
unsafe fn grind_ifma(
    targets: &MatchTargets,
    min_count: u32,
    max_count: u32,
    on_found: &(dyn Fn(&Found) + Sync),
) {
    grind::<super::simd::Fe8>(targets, min_count, max_count, on_found)
}

pub fn backend_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    if super::simd::available() {
        return <super::simd::Fe8 as Lanes>::NAME;
    }
    <Fe as Lanes>::NAME
}

/// Walk on `num_cpus` threads, each from its own random scalar, until
/// every pattern has `min_count` hits or the grind is aborted. Extra
/// hits are kept up to `max_count`.
pub fn run_cpu_workers(
    targets: &MatchTargets,
    num_cpus: u32,
    min_count: u32,
    max_count: u32,
    on_found: &(dyn Fn(&Found) + Sync),
) {
    (0..num_cpus)
        .into_par_iter()
        .for_each(|_| unsafe {
            #[cfg(target_arch = "x86_64")]
            if super::simd::available() {
                return grind_ifma(
                    targets, min_count, max_count, on_found,
                );
            }
            grind::<Fe>(targets, min_count, max_count, on_found)
        });
}

// ─── bench ───────────────────────────────────────────────────────────────────

/// Sweep on one thread for about `seconds`; returns y coordinates per
/// second.
pub fn bench(sieve: &Sieve, seconds: f64) -> f64 {
    #[inline(always)]
    unsafe fn run<L: Lanes>(sieve: &Sieve, seconds: f64) -> f64 {
        let mut walker = Walker::<L>::new(random_scalar());
        let mut hits = Vec::new();
        let start = std::time::Instant::now();
        let mut sweeps = 0u64;
        while start.elapsed().as_secs_f64() < seconds {
            for _ in 0..64 {
                walker.sweep(sieve, &mut hits);
                hits.clear();
            }
            sweeps += 64;
        }
        (sweeps * 2 * PAIRS as u64) as f64
            / start.elapsed().as_secs_f64()
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512ifma,avx512dq,avx512bw")]
    unsafe fn run_ifma(sieve: &Sieve, seconds: f64) -> f64 {
        run::<super::simd::Fe8>(sieve, seconds)
    }
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if super::simd::available() {
            return run_ifma(sieve, seconds);
        }
        run::<Fe>(sieve, seconds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pubkey_of(scalar: &Scalar) -> [u8; 32] {
        EdwardsPoint::mul_base(scalar)
            .compress()
            .to_bytes()
    }

    fn y_bytes(y: &Words, lane: usize) -> [u8; 32] {
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[8 * i..8 * i + 8]
                .copy_from_slice(&y[i][lane].to_le_bytes());
        }
        out
    }

    #[test]
    fn small_multiples_match_dalek() {
        let table = small_multiples(40);
        let d = edwards_d();
        for (i, [x, y, dxy]) in table.iter().enumerate() {
            let mut bytes = y.to_bytes();
            bytes[31] |= (x.is_odd() as u8) << 7;
            let scalar = Scalar::from(i as u64 + 1);
            assert_eq!(bytes, pubkey_of(&scalar), "{}·B", i + 1);
            assert_eq!(dxy.to_bytes(), x.mul(y).mul(&d).to_bytes());
        }
    }

    /// Every y a sweep produces belongs to the scalar it is credited
    /// to, and the centre lands on `(c + n·(2·PAIRS + 1))·B`.
    unsafe fn sweeps_agree_with_dalek<L: Lanes>() {
        let start = random_scalar();
        let mut walker = Walker::<L>::new(start);
        let sieve = Sieve::open();
        let mut hits = Vec::new();
        for sweep in 0..3u64 {
            let centre = walker.sweep(&sieve, &mut hits);
            assert_eq!(
                centre,
                start + Scalar::from(sweep * (2 * PAIRS as u64 + 1))
            );
            assert_eq!(hits.len(), 2 * PAIRS);
            for hit in hits.drain(..).step_by(7) {
                let steps = Scalar::from(hit.offset.unsigned_abs());
                let scalar = if hit.offset < 0 {
                    centre - steps
                } else {
                    centre + steps
                };
                let mut expect = pubkey_of(&scalar);
                expect[31] &= 0x7f;
                let words: Words = [0, 1, 2, 3].map(|w| [hit.y[w]; 8]);
                assert_eq!(
                    y_bytes(&words, 0),
                    expect,
                    "offset {}",
                    hit.offset
                );
            }
        }
        let mut centre = walker.y.to_bytes();
        centre[31] |= (walker.x.is_odd() as u8) << 7;
        assert_eq!(centre, pubkey_of(&walker.centre));
        assert_eq!(
            walker.centre,
            start + Scalar::from(3 * (2 * PAIRS as u64 + 1))
        );
    }

    #[test]
    fn scalar_sweeps_agree_with_dalek() {
        unsafe { sweeps_agree_with_dalek::<Fe>() }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn ifma_sweeps_agree_with_dalek() {
        #[target_feature(enable = "avx512f,avx512ifma,avx512dq,avx512bw")]
        unsafe fn run() {
            sweeps_agree_with_dalek::<crate::fast::simd::Fe8>()
        }
        if !crate::fast::simd::available() {
            eprintln!("skip: no IFMA");
            return;
        }
        unsafe { run() }
    }

    /// End to end on one thread: find keys for easy patterns of every
    /// kind and check each against dalek and the plain base58 string.
    unsafe fn check_found_keys_match<L: Lanes>() {
        for (prefix, suffix, ci) in [
            ("ab", "", false),
            ("", "xy", false),
            ("Z", "q", false),
            ("ab", "", true),
            ("", "xy", true),
        ] {
            let targets = MatchTargets::new(&[(prefix, suffix)], ci);
            let sieve = targets.sieve(0b1);
            let mut walker = Walker::<L>::new(random_scalar());
            let mut hits = Vec::new();
            let found = loop {
                let centre = walker.sweep(&sieve, &mut hits);
                let found = hits
                    .drain(..)
                    .flat_map(|hit| {
                        resolve(&centre, &hit, &targets, 0b1)
                    })
                    .next();
                if let Some(found) = found {
                    break found;
                }
            };
            assert_eq!(found.pubkey, pubkey_of(&found.scalar));
            let address = fd_bs58::encode_32(found.pubkey);
            let address =
                if ci { address.to_lowercase() } else { address };
            assert!(
                address.starts_with(prefix)
                    && address.ends_with(suffix),
                "{address} vs {prefix}...{suffix}"
            );
        }
    }

    #[test]
    fn found_keys_match_their_patterns() {
        unsafe { check_found_keys_match::<Fe>() }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn ifma_found_keys_match_their_patterns() {
        #[target_feature(enable = "avx512f,avx512ifma,avx512dq,avx512bw")]
        unsafe fn run() {
            check_found_keys_match::<crate::fast::simd::Fe8>()
        }
        if !crate::fast::simd::available() {
            eprintln!("skip: no IFMA");
            return;
        }
        unsafe { run() }
    }
}
