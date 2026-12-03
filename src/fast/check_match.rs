use fd_bs58::constants::{
    BINARY_SZ_32, ENC_TABLE_32, INTERMEDIATE_SZ_32, R1_DIV, RAW58_SZ_32,
};
use num_bigint::BigUint;
use num_traits::{One, ToPrimitive, Zero};

pub const MAX_PATTERN_LEN: usize = 44;
pub const MAX_PATTERNS: usize = 64;

/// 58-bit Base58 character class masks (bit `d` = `ALPHABET[d]`).
pub const BS58_ALL: u64 = (1u64 << 58) - 1;
/// `123456789` (indices 0..=8).
pub const BS58_DIGITS: u64 = (1u64 << 9) - 1;
/// `ABCDEFGHJKLMNPQRSTUVWXYZ` (indices 9..=32, 24 chars).
pub const BS58_UPPER: u64 = ((1u64 << 24) - 1) << 9;
/// `abcdefghijkmnopqrstuvwxyz` (indices 33..=57, 25 chars).
pub const BS58_LOWER: u64 = ((1u64 << 25) - 1) << 33;
/// `A-Za-z` (non-digits, 49 chars).
pub const BS58_LETTERS: u64 = BS58_UPPER | BS58_LOWER;

const ALPHABET: &[u8; 58] =
    b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
const ALPHABET_CI: &[u8; 58] =
    b"123456789abcdefghjkLmnpqrstuvwxyzabcdefghijkmnopqrstuvwxyz";

#[cfg(any(test, feature = "gpu"))]
const fn identity_lut() -> [u8; 58] {
    let mut lut = [0u8; 58];
    let mut i = 0;
    while i < 58 {
        lut[i] = i as u8;
        i += 1;
    }
    lut
}

const fn build_match_lut(alphabet: &[u8; 58]) -> [u8; 58] {
    let mut lut = [0u8; 58];
    let mut i = 0;
    while i < 58 {
        lut[i] = i as u8;
        let mut j = 0;
        while j < i {
            if alphabet[j] == alphabet[i] {
                lut[i] = j as u8;
                break;
            }
            j += 1;
        }
        i += 1;
    }
    lut
}

#[cfg(any(test, feature = "gpu"))]
static MATCH_LUT_CS: [u8; 58] = identity_lut();
static MATCH_LUT_CI: [u8; 58] = build_match_lut(ALPHABET_CI);

#[cfg(any(test, feature = "gpu"))]
#[inline]
pub fn match_lut(case_insensitive: bool) -> &'static [u8; 58] {
    if case_insensitive {
        &MATCH_LUT_CI
    } else {
        &MATCH_LUT_CS
    }
}

#[inline]
fn bs58_index(b: u8) -> Option<u8> {
    ALPHABET.iter().position(|&c| c == b).map(|i| i as u8)
}

/// Expand every letter bit in `mask` to also include its case-insensitive
/// Base58 counterpart (matching `ALPHABET_CI`: literal `L` stays `L` only).
fn expand_ci_mask(mask: u64) -> u64 {
    let mut out = mask;
    for d in 0..58u8 {
        if (mask >> d) & 1 != 0 {
            let canon = MATCH_LUT_CI[d as usize];
            for k in 0..58u8 {
                if MATCH_LUT_CI[k as usize] == canon {
                    out |= 1u64 << k;
                }
            }
        }
    }
    out
}

/// Parse a prefix or suffix pattern into per-position 58-bit Base58 masks.
///
/// Supported syntax:
/// - Base58 literals (`1-9`, `A-H`, `J-N`, `P-Z`, `a-k`, `m-z`)
/// - Shorthands: `#` (digits `1-9`), `@` (letters `A-Za-z`),
///   `^` (uppercase `A-Z`), `_` (lowercase `a-z`), `?` (any Base58 char)
/// - Character classes `[...]` and negated `[^...]` with ASCII ranges (`[1-9]`,
///   `[A-Z]`, `[a-z]`, `[1-9A-F]`, `[78]`, `[Solana]`, `[^1-9]`)
/// - Grouping `(...)` and repeat quantifier `{n}` (`1 <= n <= 44`), e.g.
///   `#{16}`, `@{44}`, `(^_){16}`, `Sol[1-9]{10}`
pub fn parse_pattern_masks(
    spec: &str,
    case_insensitive: bool,
) -> Result<Vec<u64>, String> {
    let bytes = spec.as_bytes();
    let mut pos = 0usize;
    let out = parse_seq(bytes, &mut pos, false, case_insensitive)?;
    if pos != bytes.len() {
        return Err(format!(
            "unexpected '{}' at position {} in pattern '{spec}'",
            bytes[pos] as char, pos
        ));
    }
    if out.len() > MAX_PATTERN_LEN {
        return Err(format!(
            "expanded pattern '{spec}' has {} characters (max {MAX_PATTERN_LEN})",
            out.len()
        ));
    }
    Ok(out)
}

/// True if every compiled position in `spec` (without `-i`) matches a single
/// literal Base58 character (including literal repeats like `a{6}`).
#[cfg(test)]
pub fn pattern_is_literal(spec: &str) -> Result<bool, String> {
    let masks = parse_pattern_masks(spec, false)?;
    Ok(masks.iter().all(|&m| m.count_ones() == 1))
}

/// Expand a literal-only pattern (possibly containing `{n}`) into its plain
/// Base58 string. Returns `None` if any position matches > 1 character.
pub fn expand_literal_pattern(spec: &str) -> Result<Option<String>, String> {
    let masks = parse_pattern_masks(spec, false)?;
    let mut s = String::with_capacity(masks.len());
    for m in masks {
        if m.count_ones() != 1 {
            return Ok(None);
        }
        s.push(ALPHABET[m.trailing_zeros() as usize] as char);
    }
    Ok(Some(s))
}

fn parse_seq(
    bytes: &[u8],
    pos: &mut usize,
    stop_at_rparen: bool,
    case_insensitive: bool,
) -> Result<Vec<u64>, String> {
    let mut out = Vec::new();
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if stop_at_rparen && b == b')' {
            break;
        }
        let atom: Vec<u64> = match b {
            b')' => {
                return Err(format!("unmatched ')' at position {}", *pos));
            }
            b']' => {
                return Err(format!("unmatched ']' at position {}", *pos));
            }
            b'{' | b'}' => {
                return Err(format!(
                    "unexpected '{}' without preceding atom at position {}",
                    b as char, *pos
                ));
            }
            b'(' => {
                *pos += 1;
                let inner = parse_seq(bytes, pos, true, case_insensitive)?;
                if *pos >= bytes.len() || bytes[*pos] != b')' {
                    return Err("unclosed '(' in pattern".into());
                }
                *pos += 1;
                if inner.is_empty() {
                    return Err("empty group '()' in pattern".into());
                }
                inner
            }
            b'[' => {
                let mask = parse_bracket_class(bytes, pos, case_insensitive)?;
                vec![mask]
            }
            b'#' => {
                *pos += 1;
                vec![BS58_DIGITS]
            }
            b'@' => {
                *pos += 1;
                vec![BS58_LETTERS]
            }
            b'^' => {
                *pos += 1;
                vec![BS58_UPPER]
            }
            b'_' => {
                *pos += 1;
                vec![BS58_LOWER]
            }
            b'?' => {
                *pos += 1;
                vec![BS58_ALL]
            }
            _ => {
                let Some(idx) = bs58_index(b) else {
                    return Err(format!(
                        "invalid character '{}' in pattern (not Base58 or class token; Base58 excludes 0, O, I, l)",
                        b as char
                    ));
                };
                *pos += 1;
                let mut m = 1u64 << idx;
                if case_insensitive {
                    m = expand_ci_mask(m);
                }
                vec![m]
            }
        };

        let repeat = if *pos < bytes.len() && bytes[*pos] == b'{' {
            parse_repeat(bytes, pos)?
        } else {
            1usize
        };

        if out.len().saturating_add(atom.len().saturating_mul(repeat))
            > MAX_PATTERN_LEN
        {
            return Err(format!(
                "expanded pattern exceeds maximum length of {MAX_PATTERN_LEN} characters"
            ));
        }
        for _ in 0..repeat {
            out.extend_from_slice(&atom);
        }
    }
    Ok(out)
}

fn parse_bracket_class(
    bytes: &[u8],
    pos: &mut usize,
    case_insensitive: bool,
) -> Result<u64, String> {
    debug_assert_eq!(bytes[*pos], b'[');
    *pos += 1;
    if *pos >= bytes.len() {
        return Err("unclosed '[' in pattern".into());
    }
    let negate = if bytes[*pos] == b'^' {
        *pos += 1;
        true
    } else {
        false
    };
    let mut mask = 0u64;
    let start = *pos;
    while *pos < bytes.len() && bytes[*pos] != b']' {
        if *pos + 2 < bytes.len()
            && bytes[*pos + 1] == b'-'
            && bytes[*pos + 2] != b']'
        {
            let lo = bytes[*pos];
            let hi = bytes[*pos + 2];
            if !lo.is_ascii_alphanumeric() || !hi.is_ascii_alphanumeric() || lo > hi {
                return Err(format!(
                    "invalid range '{}-{}' in character class",
                    lo as char, hi as char
                ));
            }
            let mut range_mask = 0u64;
            for c in lo..=hi {
                if let Some(idx) = bs58_index(c) {
                    range_mask |= 1u64 << idx;
                }
            }
            if range_mask == 0 {
                return Err(format!(
                    "range '{}-{}' contains no Base58 characters",
                    lo as char, hi as char
                ));
            }
            mask |= range_mask;
            *pos += 3;
        } else {
            let c = bytes[*pos];
            let Some(idx) = bs58_index(c) else {
                return Err(format!(
                    "invalid character '{}' in character class (Base58 excludes 0, O, I, l)",
                    c as char
                ));
            };
            mask |= 1u64 << idx;
            *pos += 1;
        }
    }
    if *pos >= bytes.len() || bytes[*pos] != b']' {
        return Err("unclosed '[' in pattern".into());
    }
    if *pos == start {
        return Err("empty character class '[]' in pattern".into());
    }
    *pos += 1; // consume ']'
    if case_insensitive {
        mask = expand_ci_mask(mask);
    }
    if negate {
        mask = BS58_ALL & !mask;
    }
    if mask == 0 {
        return Err("character class matches no Base58 characters".into());
    }
    Ok(mask)
}

fn parse_repeat(bytes: &[u8], pos: &mut usize) -> Result<usize, String> {
    debug_assert_eq!(bytes[*pos], b'{');
    *pos += 1;
    let start = *pos;
    while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
        *pos += 1;
    }
    if *pos == start || *pos >= bytes.len() || bytes[*pos] != b'}' {
        return Err("invalid repeat quantifier; expected '{N}' with positive integer N".into());
    }
    let s = std::str::from_utf8(&bytes[start..*pos]).unwrap();
    let n: usize = s
        .parse()
        .map_err(|_| format!("repeat count '{s}' is too large"))?;
    *pos += 1; // consume '}'
    if n == 0 || n > MAX_PATTERN_LEN {
        return Err(format!(
            "repeat count {{{n}}} must be between 1 and {MAX_PATTERN_LEN}"
        ));
    }
    Ok(n)
}

/// Exact probability that a uniformly random 32-byte public key matches
/// per-position Base58 `prefix` and `suffix` masks.
pub fn bs58_masks_probability(prefix: &[u64], suffix: &[u64]) -> f64 {
    if prefix.is_empty() && suffix.is_empty() {
        return 1.0;
    }
    if prefix.len() > MAX_PATTERN_LEN || suffix.len() > MAX_PATTERN_LEN {
        return 0.0;
    }

    let b58 = BigUint::from(58u32);
    let mut total = BigUint::zero();

    for z in 0..=32usize {
        if prefix.iter().take(z).any(|&m| (m & 1) == 0) {
            break;
        }
        if z == 32 {
            if prefix.len() <= 32
                && suffix.len() <= 32
                && prefix.iter().all(|&m| (m & 1) != 0)
                && suffix.iter().all(|&m| (m & 1) != 0)
            {
                total += BigUint::one();
            }
            continue;
        }

        let rem_bytes = 32 - z;
        let l_min = BigUint::one() << (8 * (rem_bytes - 1));
        let l_max = BigUint::one() << (8 * rem_bytes);

        // Find all Base58 digit lengths ell >= 1 whose [58^(ell-1), 58^ell)
        // overlaps [l_min, l_max).
        let mut pow_lo = BigUint::one();
        let mut ell = 1usize;
        loop {
            let pow_hi = &pow_lo * &b58;
            if pow_hi > l_min {
                let enc_len = z + ell;
                if prefix.len() <= enc_len && suffix.len() <= enc_len {
                    let mut masks = vec![BS58_ALL; ell];
                    let mut possible = true;

                    for (i, &pm) in prefix.iter().enumerate().skip(z) {
                        masks[i - z] &= pm;
                    }
                    let suf_start = enc_len - suffix.len();
                    for (j, &sm) in suffix.iter().enumerate() {
                        let pos = suf_start + j;
                        if pos < z {
                            if (sm & 1) == 0 {
                                possible = false;
                                break;
                            }
                        } else {
                            masks[pos - z] &= sm;
                        }
                    }
                    masks[0] &= !1u64; // leading base-58 digit of R is >= 1
                    if possible && masks.iter().all(|&m| m != 0) {
                        let a = if pow_lo > l_min {
                            pow_lo.clone()
                        } else {
                            l_min.clone()
                        };
                        let b = if pow_hi < l_max {
                            pow_hi.clone()
                        } else {
                            l_max.clone()
                        };
                        if a < b {
                            let cb = count_masked_below(&b, &pow_hi, &masks);
                            let ca = count_masked_below(&a, &pow_hi, &masks);
                            total += cb - ca;
                        }
                    }
                }
            }
            if pow_hi >= l_max {
                break;
            }
            pow_lo = pow_hi;
            ell += 1;
        }
    }

    total.to_f64().unwrap_or(0.0) / 2.0f64.powi(256)
}

/// Exact count of integers `x` in `[0, limit)` whose `masks.len()`-digit
/// base-58 representation satisfies `masks[i]` at every digit `i`.
fn count_masked_below(
    limit: &BigUint,
    pow_hi: &BigUint,
    masks: &[u64],
) -> BigUint {
    if limit.is_zero() {
        return BigUint::zero();
    }
    if limit >= pow_hi {
        let mut prod = BigUint::one();
        for &m in masks {
            prod *= m.count_ones();
        }
        return prod;
    }
    let ell = masks.len();
    let mut digits = vec![0u8; ell];
    let mut tmp = limit.clone();
    let b58 = BigUint::from(58u32);
    for i in (0..ell).rev() {
        let rem = (&tmp % &b58).to_u8().unwrap();
        digits[i] = rem;
        tmp /= &b58;
    }

    let mut tight = BigUint::one();
    let mut loose = BigUint::zero();
    for i in 0..ell {
        let m = masks[i];
        let d = digits[i];
        let cnt_all = m.count_ones();
        let cnt_below = (m & ((1u64 << d) - 1)).count_ones();
        loose = loose * cnt_all + &tight * cnt_below;
        if (m >> d) & 1 == 0 {
            tight = BigUint::zero();
        }
    }
    loose
}

struct PatternIdx {
    prefix_ranges: Option<Vec<ByteRange>>,
    #[cfg(any(test, feature = "gpu"))]
    prefix_idx: [u8; MAX_PATTERN_LEN],
    prefix_masks: [u64; MAX_PATTERN_LEN],
    prefix_len: u8,
    #[cfg(any(test, feature = "gpu"))]
    suffix_idx: [u8; MAX_PATTERN_LEN],
    suffix_masks: [u64; MAX_PATTERN_LEN],
    suffix_len: u8,
}

/// One or more prefix/suffix pairs. A pubkey matches if it matches any pair.
///
/// GPU blob layout (little-endian), shared with CUDA / OpenCL:
/// ```text
/// u32 n
/// u8  max_prefix_len
/// u8  max_suffix_len
/// n times: u8 plen, plen bytes, u8 slen, slen bytes
/// ```
/// Bytes are canonical raw_base58 indices, not ASCII.
pub struct MatchTargets {
    patterns: Vec<PatternIdx>,
}

impl MatchTargets {
    pub fn new(
        patterns: &[(&str, &str)],
        case_insensitive: bool,
    ) -> Self {
        assert!(
            patterns.len() <= MAX_PATTERNS,
            "at most {MAX_PATTERNS} patterns"
        );
        #[cfg(any(test, feature = "gpu"))]
        let alphabet = if case_insensitive {
            ALPHABET_CI
        } else {
            ALPHABET
        };
        #[cfg(any(test, feature = "gpu"))]
        let lut = match_lut(case_insensitive);

        let mut out = Vec::with_capacity(patterns.len());
        for &(prefix, suffix) in patterns {
            let p_masks = parse_pattern_masks(prefix, case_insensitive)
                .unwrap_or_else(|e| panic!("invalid prefix '{prefix}': {e}"));
            let s_masks = parse_pattern_masks(suffix, case_insensitive)
                .unwrap_or_else(|e| panic!("invalid suffix '{suffix}': {e}"));
            #[cfg(any(test, feature = "gpu"))]
            let mut prefix_idx = [0u8; MAX_PATTERN_LEN];
            let mut prefix_masks = [0u64; MAX_PATTERN_LEN];
            for (i, &m) in p_masks.iter().enumerate() {
                prefix_masks[i] = m;
                #[cfg(any(test, feature = "gpu"))]
                {
                    let first = m.trailing_zeros() as usize;
                    prefix_idx[i] = char_to_canonical(ALPHABET[first], alphabet, lut);
                }
            }
            #[cfg(any(test, feature = "gpu"))]
            let mut suffix_idx = [0u8; MAX_PATTERN_LEN];
            let mut suffix_masks = [0u64; MAX_PATTERN_LEN];
            for (i, &m) in s_masks.iter().enumerate() {
                suffix_masks[i] = m;
                #[cfg(any(test, feature = "gpu"))]
                {
                    let first = m.trailing_zeros() as usize;
                    suffix_idx[i] = char_to_canonical(ALPHABET[first], alphabet, lut);
                }
            }
            let ranges = if !p_masks.is_empty()
                && p_masks.iter().all(|&m| m.count_ones() == 1)
            {
                let digits: Vec<u8> = p_masks
                    .iter()
                    .map(|&m| m.trailing_zeros() as u8)
                    .collect();
                Some(digit_prefix_ranges(&digits))
            } else {
                None
            };
            out.push(PatternIdx {
                prefix_ranges: ranges,
                #[cfg(any(test, feature = "gpu"))]
                prefix_idx,
                prefix_masks,
                prefix_len: p_masks.len() as u8,
                #[cfg(any(test, feature = "gpu"))]
                suffix_idx,
                suffix_masks,
                suffix_len: s_masks.len() as u8,
            });
        }

        Self { patterns: out }
    }

    /// Bit `i` is set when pattern `i` matches. Empty set → no match.
    #[cfg(test)]
    pub fn match_mask(&self, bytes: &[u8; 32]) -> u64 {
        self.match_mask_active(bytes, u64::MAX)
    }

    /// Bit `i` is set when pattern `i` matches and that kind is in `active`.
    #[inline]
    pub fn match_mask_active(
        &self,
        bytes: &[u8; 32],
        active: u64,
    ) -> u64 {
        let mut mask = 0u64;
        let mut encode_active = 0u64;
        for (pi, p) in self.patterns.iter().enumerate() {
            if active & (1u64 << pi) == 0 {
                continue;
            }
            if let Some(ranges) = &p.prefix_ranges {
                if !ranges
                    .iter()
                    .any(|(lo, hi)| bytes >= lo && bytes <= hi)
                {
                    continue;
                }
                if p.suffix_len == 0 {
                    mask |= 1u64 << pi;
                    continue;
                }
            }
            encode_active |= 1u64 << pi;
        }
        if encode_active != 0 {
            mask |= check_match_32(
                bytes,
                &self.patterns,
                encode_active,
            );
        }
        mask
    }

    /// Canonical-index blob consumed by `gpu_grind_init` / `gpu_keypair_init`.
    #[cfg(any(test, feature = "gpu"))]
    pub fn gpu_blob(&self) -> Vec<u8> {
        let max_prefix_len = self
            .patterns
            .iter()
            .map(|p| p.prefix_len)
            .max()
            .unwrap_or(0);
        let max_suffix_len = self
            .patterns
            .iter()
            .map(|p| p.suffix_len)
            .max()
            .unwrap_or(0);
        let mut v = Vec::with_capacity(
            6 + self
                .patterns
                .iter()
                .map(|p| {
                    2 + p.prefix_len as usize + p.suffix_len as usize
                })
                .sum::<usize>(),
        );
        v.extend_from_slice(
            &(self.patterns.len() as u32).to_le_bytes(),
        );
        v.push(max_prefix_len);
        v.push(max_suffix_len);
        for p in &self.patterns {
            v.push(p.prefix_len);
            v.extend_from_slice(&p.prefix_idx[..p.prefix_len as usize]);
            v.push(p.suffix_len);
            v.extend_from_slice(&p.suffix_idx[..p.suffix_len as usize]);
        }
        v
    }

    /// Per-position 58-bit mask blob consumed by `gpu_expanded_init`.
    /// Layout (little-endian):
    /// `u32 n_patterns`, `u32 0`, then for each pattern:
    /// `u8 plen`, `u8 slen`, `u16 0`, `u32 0`,
    /// `u64 prefix_masks[plen]`, `u64 suffix_masks[slen]`.
    #[cfg(all(feature = "gpu", not(feature = "opencl"), not(feature = "metal")))]
    pub fn gpu_expanded_blob(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(
            8 + self
                .patterns
                .iter()
                .map(|p| {
                    8 + (p.prefix_len as usize + p.suffix_len as usize) * 8
                })
                .sum::<usize>(),
        );
        v.extend_from_slice(&(self.patterns.len() as u32).to_le_bytes());
        v.extend_from_slice(&0u32.to_le_bytes());
        for p in &self.patterns {
            v.push(p.prefix_len);
            v.push(p.suffix_len);
            v.extend_from_slice(&0u16.to_le_bytes());
            v.extend_from_slice(&0u32.to_le_bytes());
            for &m in &p.prefix_masks[..p.prefix_len as usize] {
                v.extend_from_slice(&m.to_le_bytes());
            }
            for &m in &p.suffix_masks[..p.suffix_len as usize] {
                v.extend_from_slice(&m.to_le_bytes());
            }
        }
        v
    }
}

#[cfg(any(test, feature = "gpu"))]
#[inline]
fn char_to_canonical(
    c: u8,
    alphabet: &[u8; 58],
    match_lut: &[u8; 58],
) -> u8 {
    for (k, &ch) in alphabet.iter().enumerate() {
        if ch == c {
            return match_lut[k];
        }
    }
    255
}

type ByteRange = ([u8; 32], [u8; 32]);

// Exact prefixes can be checked as byte ranges without base58
// conversion. Keep the encode matcher for case-insensitive searches,
// where one pattern is the union of many exact prefixes.
#[cfg(test)]
fn prefix_ranges(prefix: &str, ci: bool) -> Option<Vec<ByteRange>> {
    if ci || prefix.is_empty() {
        return None;
    }
    let digits: Option<Vec<u8>> = prefix
        .bytes()
        .map(|b| Some(ALPHABET.iter().position(|&c| c == b)? as u8))
        .collect();
    Some(digit_prefix_ranges(&digits?))
}

/// Every inclusive range of 32-byte big-endian integers whose base58
/// encoding starts with exactly `digits`.
///
/// Base58 writes one `1` (digit 0) per leading zero *byte* and then the
/// digits of the remaining number. So `z` leading zero digits pin the
/// first `z` bytes to zero and byte `z` to non-zero, and the other
/// digits, read as a number `v`, select `[v·58^j, (v+1)·58^j)` for
/// every count `j` of digits that may follow.
fn digit_prefix_ranges(digits: &[u8]) -> Vec<ByteRange> {
    let to_bytes = |n: &BigUint| {
        let v = n.to_bytes_be();
        let mut out = [0u8; 32];
        out[32 - v.len()..].copy_from_slice(&v);
        out
    };
    let zeros = digits
        .iter()
        .take_while(|&&d| d == 0)
        .count();
    let rest = &digits[zeros..];
    if zeros > 32 || (zeros == 32 && !rest.is_empty()) {
        return Vec::new();
    }
    let maximum = (BigUint::one() << (8 * (32 - zeros))) - 1u8;
    if rest.is_empty() {
        return vec![(
            to_bytes(&BigUint::from(0u8)),
            to_bytes(&maximum),
        )];
    }
    let minimum = BigUint::one() << (8 * (31 - zeros));
    let mut value = BigUint::from(0u8);
    for &d in rest {
        value = value * 58u8 + d;
    }
    let mut ranges = Vec::new();
    let mut scale = BigUint::one();
    while &value * &scale <= maximum {
        let lo = (&value * &scale).max(minimum.clone());
        let hi = ((&value + 1u8) * &scale - 1u8).min(maximum.clone());
        if lo <= hi {
            ranges.push((to_bytes(&lo), to_bytes(&hi)));
        }
        scale *= 58u8;
    }
    ranges
}

// ─── sieve ───────────────────────────────────────────────────────────────────
//
// `walk` produces candidates far faster than base58 can encode them, and
// it knows each point's y but not the sign of its x. The sieve is the
// cheap necessary condition that decides which candidates deserve the
// exact matcher above; it never rejects a key the matcher would accept.
//
// A compressed point is y as 32 little-endian bytes with the sign of x
// in the top bit of the last byte. An address is those 32 bytes read as
// one big-endian number N. Two consequences:
//
// - The first characters of the address are the high digits of N, so a
//   prefix is a range of N, and the first eight bytes (the low word of
//   y, byte-swapped) are enough to test it. The sign bit sits 248 bits
//   further down and does not matter.
//
// - The last k characters are N mod 58^k. The sign bit is worth 128 in
//   N, so a y is worth two candidates: N and N + 128. Because
//   58^k = 2^k · 29^k, the low k bits of N are a free first test.

/// Canonical y coordinates, structure-of-arrays: `words[i][lane]` is
/// the i-th little-endian 64-bit word of that lane's y. Bit 255 (where
/// the sign of x goes) is clear.
pub type Words = [[u64; 8]; 4];

/// Longest suffix tail the sieve looks at: 58^5 < 2^30 keeps the
/// modular arithmetic inside a u64.
const TAIL_DIGITS: usize = 5;
/// Longest suffix tail checked by the class-suffix sieve: 58^4 = 11,316,496.
const CLASS_TAIL_DIGITS: usize = 4;
/// A case-insensitive or class pattern is expanded into exact ranges/residues
/// when its total spelling count is at most this threshold; otherwise it uses
/// the dedicated per-position digit-mask sieve (`ClassPrefix` / `ClassTail`).
const MAX_SPELLINGS: usize = 64;

/// Fixed-point Base58 prefix constants (proven interval bounds):
/// - `HEAD_LO_44 = floor(58^43 / 2^192)`: boundary between 43-char and 44-char.
/// - `K44 = floor(2^315 / 58^43)`, shift 59, max error 51 ulp (2^-64).
/// - `K43 = floor(2^310 / 58^42)`, shift 54, max error 1060 ulp (2^-64).
/// - `HEAD_LO_Z1_43 = floor(58^42 / 2^192)`, `HEAD_LO_Z1_42 = floor(58^41 / 2^192)`.
/// - `K42 = floor(2^304 / 58^41)`, shift 48, max error 58027 ulp (2^-64).
const HEAD_LO_44: u64 = 0x0edb_afda_67ca_3718;
const HEAD_LO_Z1_43: u64 = 0x0041_94af_e74e_855d;
const HEAD_LO_Z1_42: u64 = 0x0001_2175_ca9b_d629;
const K44: u64 = 0x89d6_37ef_ced1_3ad5;
const ERR44: u64 = 51;
const K43: u64 = 0xf9d4_4562_a6db_3aa2;
const ERR43: u64 = 1060;
const ERR43_Z1: u64 = 1005;
const K42: u64 = 0xe268_5ee1_6736_ad23;
const ERR42_Z1: u64 = 58_027;
/// Bits 1..=17 (the only possible first Base58 digits for a 44-char address).
const D0_44_MASK: u64 = 0x3_FFFE;

#[derive(Clone, Copy)]
pub(crate) struct ClassPrefix {
    /// Full prefix length in characters (`1..=44`).
    pub(crate) full_len: u8,
    /// Number of leading masks checked in the sieve (`1..=8`).
    pub(crate) check_len: u8,
    pub(crate) masks: [u64; 8],
}

#[derive(Clone, Copy)]
pub(crate) struct ClassSuffix {
    /// Number of trailing masks checked (`1..=4`), stored LSB-first:
    /// `masks[0]` is the last character of the address.
    pub(crate) len: u8,
    pub(crate) masks: [u64; 4],
}

pub(crate) struct ClassTail {
    pub(crate) low_bits: u128,
    pub(crate) modulus: u64,
    pub(crate) pow: [u64; 4],
    pub(crate) entries: Vec<ClassSuffix>,
}

pub struct Sieve {
    /// Sorted, disjoint ranges of the address's first eight bytes.
    pub(crate) heads: Vec<(u64, u64)>,
    pub(crate) tail: Option<Tail>,
    /// Per-position digit-mask prefix sieves (for character classes / long `-i`).
    pub(crate) class_prefixes: Vec<ClassPrefix>,
    /// Per-position digit-mask suffix sieve (for suffix-only character classes).
    pub(crate) class_tail: Option<ClassTail>,
    /// An active pattern has no cheap test; everything passes.
    pub(crate) pass_all: bool,
    /// Independent addresses tested per y: 2 once a suffix (or 43+ char prefix)
    /// is involved (both signs of x count), otherwise 1.
    pub keys_per_y: u64,
}

pub(crate) struct Tail {
    /// Bit `v` is set when a wanted residue has low bits `v`.
    pub(crate) low_bits: u128,
    pub(crate) modulus: u64,
    /// 2^32, 2^64, 2^128, 2^192 mod `modulus`.
    pub(crate) pow: [u64; 4],
    /// Sorted residues of N mod `modulus` that match with either sign.
    pub(crate) residues: Vec<u32>,
}

impl ClassPrefix {
    #[inline(always)]
    fn step_digits(
        d0: u32,
        mut frac: u64,
        mut err: u64,
        masks: &[u64; 8],
        start: usize,
        end: usize,
    ) -> bool {
        if frac > u64::MAX - err {
            return true;
        }
        if (masks[start] >> d0) & 1 == 0 {
            return false;
        }
        for i in (start + 1)..end {
            let prod = (frac as u128) * 58u128;
            let di = (prod >> 64) as u32;
            frac = prod as u64;
            err = err.saturating_mul(58);
            if err >= (1u64 << 63) || frac > u64::MAX - err {
                return true;
            }
            if (masks[i] >> di) & 1 == 0 {
                return false;
            }
        }
        true
    }

    /// Sound (zero false-negative) prefix-class test on the top 64 bits of N.
    #[inline(always)]
    pub(crate) fn pass_head(&self, head: u64) -> bool {
        let check = self.check_len as usize;
        if head > HEAD_LO_44 {
            // 44-char address (93.6% of keys).
            if (self.masks[0] & D0_44_MASK) == 0 {
                return false;
            }
            let prod = (head as u128) * (K44 as u128);
            let d0 = (prod >> 123) as u32;
            let frac = (prod >> 59) as u64;
            return Self::step_digits(d0, frac, ERR44, &self.masks, 0, check);
        }
        if head >= (1u64 << 56) {
            // 43-char address (6.0% of keys), or exact 58^43 boundary.
            if head == HEAD_LO_44 {
                return true;
            }
            if self.full_len >= 44 {
                return false;
            }
            let prod = (head as u128) * (K43 as u128);
            let d0 = (prod >> 118) as u32;
            let frac = (prod >> 54) as u64;
            return Self::step_digits(
                d0,
                frac,
                ERR43,
                &self.masks,
                0,
                check.min(7),
            );
        }
        // Leading zero byte(s): address starts with '1' (digit 0).
        if (self.masks[0] & 1) == 0 {
            return false;
        }
        if head < (1u64 << 48) {
            // 2+ leading zero bytes (0.0015% of keys): max length is 43 (2 + 41).
            if self.full_len >= 44 {
                return false;
            }
            if check >= 2 && (self.masks[1] & 1) == 0 {
                return false;
            }
            return true;
        }
        // Exactly 1 leading zero byte (0.39% of keys): char 0 is '1'.
        // R >= 58^42 gives 1 + 43 = 44 chars; 58^41 <= R < 58^42 gives 43 chars;
        // R < 58^41 gives 42 chars.
        if head > HEAD_LO_Z1_43 {
            if check <= 1 {
                return true;
            }
            let prod = (head as u128) * (K43 as u128);
            let d0 = (prod >> 118) as u32;
            let frac = (prod >> 54) as u64;
            return Self::step_digits(
                d0,
                frac,
                ERR43_Z1,
                &self.masks,
                1,
                check.min(8),
            );
        }
        if head == HEAD_LO_Z1_43 {
            return true;
        }
        if self.full_len >= 44 {
            return false;
        }
        if check <= 1 {
            return true;
        }
        if head > HEAD_LO_Z1_42 {
            let prod = (head as u128) * (K42 as u128);
            let d0 = (prod >> 112) as u32;
            let frac = (prod >> 48) as u64;
            return Self::step_digits(
                d0,
                frac,
                ERR42_Z1,
                &self.masks,
                1,
                check.min(7),
            );
        }
        if head == HEAD_LO_Z1_42 {
            return true;
        }
        self.full_len < 43
    }
}

impl ClassTail {
    #[inline(always)]
    fn residue(&self, y: &Words, lane: usize) -> u32 {
        let [p32, p64, p128, p192] = self.pow;
        let word = |i: usize| y[i][lane].swap_bytes() as u128;
        let sum = word(0) * p192 as u128
            + word(1) * p128 as u128
            + word(2) * p64 as u128
            + word(3);
        let (hi, lo) = ((sum >> 64) as u64, sum as u64);
        let folded = hi * p64 + (lo >> 32) * p32 + (lo & 0xffff_ffff);
        (folded % self.modulus) as u32
    }

    #[inline(always)]
    fn matches_res(&self, mut r: u32) -> bool {
        let d0 = r % 58;
        r /= 58;
        let d1 = r % 58;
        r /= 58;
        let d2 = r % 58;
        let d3 = r / 58;
        for e in &self.entries {
            let ok = ((e.masks[0] >> d0) & 1 != 0)
                && (e.len < 2 || ((e.masks[1] >> d1) & 1 != 0))
                && (e.len < 3 || ((e.masks[2] >> d2) & 1 != 0))
                && (e.len < 4 || ((e.masks[3] >> d3) & 1 != 0));
            if ok {
                return true;
            }
        }
        false
    }

    #[inline(always)]
    fn pass(&self, y: &Words, lane: usize) -> bool {
        let low = (y[3][lane] >> 56) & 127;
        if (self.low_bits >> low) & 1 == 0 {
            return false;
        }
        let r0 = self.residue(y, lane);
        if self.matches_res(r0) {
            return true;
        }
        let mut r1 = r0 + 128;
        let m = self.modulus as u32;
        if r1 >= m {
            r1 %= m;
        }
        self.matches_res(r1)
    }
}

impl Sieve {
    /// Lets every candidate through.
    #[cfg(test)]
    pub fn open() -> Sieve {
        Sieve {
            heads: Vec::new(),
            tail: None,
            class_prefixes: Vec::new(),
            class_tail: None,
            pass_all: true,
            keys_per_y: 2,
        }
    }

    #[inline(always)]
    pub fn pass(&self, y: &Words, lane: usize) -> bool {
        if self.pass_all {
            return true;
        }
        if !self.heads.is_empty() || !self.class_prefixes.is_empty() {
            let head = y[0][lane].swap_bytes();
            if !self.heads.is_empty() {
                let in_heads = if self.heads.len() <= 4 {
                    self.heads
                        .iter()
                        .any(|&(lo, hi)| head.wrapping_sub(lo) <= hi - lo)
                } else {
                    let i = self
                        .heads
                        .partition_point(|&(_, hi)| hi < head);
                    i < self.heads.len() && self.heads[i].0 <= head
                };
                if in_heads {
                    return true;
                }
            }
            for cp in &self.class_prefixes {
                if cp.pass_head(head) {
                    return true;
                }
            }
        }
        if let Some(t) = &self.tail {
            if t.pass(y, lane) {
                return true;
            }
        }
        if let Some(ct) = &self.class_tail {
            if ct.pass(y, lane) {
                return true;
            }
        }
        false
    }

    #[inline(always)]
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn tail_residue_matches(&self, y: &Words, lane: usize) -> bool {
        self.tail
            .as_ref()
            .is_some_and(|t| t.residues.binary_search(&t.residue(y, lane)).is_ok())
    }

    /// Serialize this sieve into the little-endian blob expected by
    /// `gpu_expanded_set_sieve`.
    #[cfg(all(feature = "gpu", not(feature = "opencl"), not(feature = "metal")))]
    pub fn gpu_blob(&self) -> Vec<u8> {
        let (has_tail, low_lo, low_hi, modulus, pow, residues) =
            match &self.tail {
                Some(t) => (
                    1u32,
                    t.low_bits as u64,
                    (t.low_bits >> 64) as u64,
                    t.modulus,
                    t.pow,
                    t.residues.as_slice(),
                ),
                None => (0u32, 0u64, 0u64, 1u64, [0u64; 4], &[][..]),
            };
        let (ct_low_lo, ct_low_hi, ct_modulus, ct_pow, ct_entries) =
            match &self.class_tail {
                Some(ct) => (
                    ct.low_bits as u64,
                    (ct.low_bits >> 64) as u64,
                    ct.modulus,
                    ct.pow,
                    ct.entries.as_slice(),
                ),
                None => (0u64, 0u64, 1u64, [0u64; 4], &[][..]),
            };
        let mut out = Vec::with_capacity(
            144 + self.heads.len() * 16
                + residues.len() * 4
                + self.class_prefixes.len() * 72
                + ct_entries.len() * 40,
        );
        out.extend_from_slice(&(self.pass_all as u32).to_le_bytes());
        out.extend_from_slice(&has_tail.to_le_bytes());
        out.extend_from_slice(&(self.heads.len() as u32).to_le_bytes());
        out.extend_from_slice(&(residues.len() as u32).to_le_bytes());
        out.extend_from_slice(
            &(self.class_prefixes.len() as u32).to_le_bytes(),
        );
        out.extend_from_slice(&(ct_entries.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.keys_per_y.to_le_bytes());
        out.extend_from_slice(&low_lo.to_le_bytes());
        out.extend_from_slice(&low_hi.to_le_bytes());
        out.extend_from_slice(&modulus.to_le_bytes());
        for p in pow {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out.extend_from_slice(&ct_low_lo.to_le_bytes());
        out.extend_from_slice(&ct_low_hi.to_le_bytes());
        out.extend_from_slice(&ct_modulus.to_le_bytes());
        for p in ct_pow {
            out.extend_from_slice(&p.to_le_bytes());
        }
        for &(lo, hi) in &self.heads {
            out.extend_from_slice(&lo.to_le_bytes());
            out.extend_from_slice(&hi.to_le_bytes());
        }
        for &r in residues {
            out.extend_from_slice(&r.to_le_bytes());
        }
        for cp in &self.class_prefixes {
            out.push(cp.full_len);
            out.push(cp.check_len);
            out.extend_from_slice(&[0u8; 6]);
            for m in cp.masks {
                out.extend_from_slice(&m.to_le_bytes());
            }
        }
        for cs in ct_entries {
            out.push(cs.len);
            out.extend_from_slice(&[0u8; 7]);
            for m in cs.masks {
                out.extend_from_slice(&m.to_le_bytes());
            }
        }
        out
    }
}

impl Tail {
    #[inline(always)]
    fn pass(&self, y: &Words, lane: usize) -> bool {
        // The last address byte is the top byte of y.
        let low = (y[3][lane] >> 56) & 127;
        (self.low_bits >> low) & 1 == 1
            && self
                .residues
                .binary_search(&self.residue(y, lane))
                .is_ok()
    }

    /// N mod `modulus`, with N the address bytes (sign bit clear) as a
    /// big-endian number.
    #[inline(always)]
    fn residue(&self, y: &Words, lane: usize) -> u32 {
        let [p32, p64, p128, p192] = self.pow;
        let word = |i: usize| y[i][lane].swap_bytes() as u128;
        // Powers are < 2^30, so the sum is < 2^96 ...
        let sum = word(0) * p192 as u128
            + word(1) * p128 as u128
            + word(2) * p64 as u128
            + word(3);
        // ... and folding it once more lands below 2^63.
        let (hi, lo) = ((sum >> 64) as u64, sum as u64);
        let folded = hi * p64 + (lo >> 32) * p32 + (lo & 0xffff_ffff);
        (folded % self.modulus) as u32
    }
}

impl MatchTargets {
    /// The cheapest necessary condition for matching any pattern in
    /// `active`. Rebuild it when the active set shrinks.
    pub fn sieve(&self, active: u64) -> Sieve {
        let mut heads = Vec::new();
        let mut suffixes: Vec<&[u64]> = Vec::new();
        let mut class_prefixes = Vec::new();
        let mut class_suffixes = Vec::new();
        let mut pass_all = false;
        let mut keys_per_y = 1;
        for (pi, p) in self.patterns.iter().enumerate() {
            if active & (1u64 << pi) == 0 {
                continue;
            }
            let p_masks = &p.prefix_masks[..p.prefix_len as usize];
            let s_masks = &p.suffix_masks[..p.suffix_len as usize];
            if !s_masks.is_empty() || p_masks.len() >= 43 {
                keys_per_y = 2;
            }
            if !p_masks.is_empty() {
                // Prefer exact head ranges when the prefix expands cleanly
                // to a small set of spellings (e.g. exact literals or short -i).
                // Otherwise use the per-position fixed-point ClassPrefix sieve.
                if let Some(spellings) = mask_spellings(p_masks, MAX_SPELLINGS) {
                    for digits in spellings {
                        for (lo, hi) in digit_prefix_ranges(&digits) {
                            let head = |b: [u8; 32]| {
                                u64::from_be_bytes(array_head(&b))
                            };
                            heads.push((head(lo), head(hi)));
                        }
                    }
                } else {
                    let check_len = p_masks.len().min(8);
                    let mut masks = [BS58_ALL; 8];
                    masks[..check_len].copy_from_slice(&p_masks[..check_len]);
                    class_prefixes.push(ClassPrefix {
                        full_len: p_masks.len() as u8,
                        check_len: check_len as u8,
                        masks,
                    });
                }
            } else if !s_masks.is_empty() {
                let k = s_masks.len().min(TAIL_DIGITS);
                let tail_slice = &s_masks[s_masks.len() - k..];
                if mask_spellings(tail_slice, MAX_SPELLINGS).is_some() {
                    suffixes.push(s_masks);
                } else {
                    let ck = s_masks.len().min(CLASS_TAIL_DIGITS);
                    let mut masks = [BS58_ALL; 4];
                    for j in 0..ck {
                        masks[j] = s_masks[s_masks.len() - 1 - j];
                    }
                    class_suffixes.push(ClassSuffix {
                        len: ck as u8,
                        masks,
                    });
                }
            } else {
                pass_all = true;
            }
        }
        Sieve {
            heads: merge_ranges(heads),
            tail: build_tail(&suffixes),
            class_prefixes,
            class_tail: build_class_tail(class_suffixes),
            pass_all,
            keys_per_y,
        }
    }
}

/// Every digit string matching `masks`, if the cartesian product has at most
/// `limit` elements.
fn mask_spellings(masks: &[u64], limit: usize) -> Option<Vec<Vec<u8>>> {
    let mut total = 1usize;
    for &m in masks {
        let c = m.count_ones() as usize;
        total = total.checked_mul(c)?;
        if total > limit {
            return None;
        }
    }
    let mut out = vec![Vec::with_capacity(masks.len())];
    for &m in masks {
        let mut digits = Vec::with_capacity(m.count_ones() as usize);
        let mut bits = m;
        while bits != 0 {
            let d = bits.trailing_zeros() as u8;
            bits &= bits - 1;
            digits.push(d);
        }
        out = out
            .iter()
            .flat_map(|head| {
                digits.iter().map(move |&d| {
                    let mut s = head.clone();
                    s.push(d);
                    s
                })
            })
            .collect();
    }
    Some(out)
}

fn build_tail(suffixes: &[&[u64]]) -> Option<Tail> {
    // One modulus for all: the shortest suffix sets the pace anyway.
    let k = suffixes
        .iter()
        .map(|s| s.len().min(TAIL_DIGITS))
        .min()?;
    let modulus = 58u64.pow(k as u32);
    let mut residues = Vec::new();
    for suffix in suffixes {
        let last = &suffix[suffix.len() - k..];
        let spellings = mask_spellings(last, MAX_SPELLINGS)
            .expect("suffix already checked against MAX_SPELLINGS");
        for digits in spellings {
            let n = digits
                .iter()
                .fold(0u64, |n, &d| n * 58 + d as u64);
            // Sign clear: N = n. Sign set: N + 128 = n.
            residues.push(n as u32);
            residues.push(
                ((n + modulus - 128 % modulus) % modulus) as u32,
            );
        }
    }
    residues.sort_unstable();
    residues.dedup();
    // 58^k is a multiple of 2^k, and so is 128 for k <= 7: both
    // signs share the low k bits of N.
    let mut low_bits = 0u128;
    for &r in &residues {
        for v in 0..128u32 {
            if (v ^ r) & ((1 << k) - 1) == 0 {
                low_bits |= 1 << v;
            }
        }
    }
    let p32 = (1u64 << 32) % modulus;
    let p64 = p32 * p32 % modulus;
    let p128 = p64 * p64 % modulus;
    let p192 = p128 * p64 % modulus;
    Some(Tail {
        low_bits,
        modulus,
        pow: [p32, p64, p128, p192],
        residues,
    })
}

fn build_class_tail(entries: Vec<ClassSuffix>) -> Option<ClassTail> {
    if entries.is_empty() {
        return None;
    }
    let max_k = entries.iter().map(|e| e.len as usize).max().unwrap();
    let modulus = 58u64.pow(max_k as u32);
    let mut low_bits = 0u128;
    for e in &entries {
        let k = e.len as usize;
        let mod2k = 1usize << k;
        let mut reach = 1u16; // residue 0 mod 2^k
        let mut step = 1usize; // 58^j mod 2^k
        for j in 0..k {
            let mut next = 0u16;
            let mut bits = e.masks[j];
            while bits != 0 {
                let d = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let add = (d * step) & (mod2k - 1);
                for r in 0..mod2k {
                    if (reach >> r) & 1 != 0 {
                        next |= 1u16 << ((r + add) & (mod2k - 1));
                    }
                }
            }
            reach = next;
            step = (step * 58) & (mod2k - 1);
        }
        for v in 0..128usize {
            if (reach >> (v & (mod2k - 1))) & 1 != 0 {
                low_bits |= 1u128 << v;
            }
        }
    }
    let p32 = (1u64 << 32) % modulus;
    let p64 = p32 * p32 % modulus;
    let p128 = p64 * p64 % modulus;
    let p192 = p128 * p64 % modulus;
    Some(ClassTail {
        low_bits,
        modulus,
        pow: [p32, p64, p128, p192],
        entries,
    })
}

fn array_head(b: &[u8; 32]) -> [u8; 8] {
    let mut head = [0u8; 8];
    head.copy_from_slice(&b[..8]);
    head
}

fn merge_ranges(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (lo, hi) in ranges {
        match merged.last_mut() {
            Some(last) if lo <= last.1.saturating_add(1) => {
                last.1 = last.1.max(hi)
            }
            _ => merged.push((lo, hi)),
        }
    }
    merged
}

#[inline]
fn emit_limb(
    intermediate: &[u64; INTERMEDIATE_SZ_32],
    raw_base58: &mut [u8; RAW58_SZ_32],
    limb: usize,
) {
    let v = intermediate[limb] as u32;
    raw_base58[5 * limb + 4] = (v % 58) as u8;
    raw_base58[5 * limb + 3] = ((v / 58) % 58) as u8;
    raw_base58[5 * limb + 2] = ((v / 3364) % 58) as u8;
    raw_base58[5 * limb + 1] = ((v / 195_112) % 58) as u8;
    raw_base58[5 * limb] = (v / 11_316_496) as u8;
}

#[inline]
fn ensure_limb(
    intermediate: &[u64; INTERMEDIATE_SZ_32],
    raw_base58: &mut [u8; RAW58_SZ_32],
    limbs_done: &mut usize,
    need: usize,
) {
    while *limbs_done <= need {
        emit_limb(intermediate, raw_base58, *limbs_done);
        *limbs_done += 1;
    }
}

#[inline]
fn check_match_32(
    bytes: &[u8; 32],
    patterns: &[PatternIdx],
    active: u64,
) -> u64 {
    let mut in_leading_0s = 0usize;
    while in_leading_0s < 32 && bytes[in_leading_0s] == 0 {
        in_leading_0s += 1;
    }

    let mut binary = [0u32; BINARY_SZ_32];
    for i in 0..BINARY_SZ_32 {
        let o = i * 4;
        binary[i] = u32::from_be_bytes([
            bytes[o],
            bytes[o + 1],
            bytes[o + 2],
            bytes[o + 3],
        ]);
    }

    let mut intermediate = [0u64; INTERMEDIATE_SZ_32];
    for i in 0..BINARY_SZ_32 {
        for j in 0..INTERMEDIATE_SZ_32 - 1 {
            intermediate[j + 1] +=
                u64::from(binary[i]) * ENC_TABLE_32[i][j];
        }
    }

    for i in (1..INTERMEDIATE_SZ_32).rev() {
        intermediate[i - 1] += intermediate[i] / R1_DIV;
        intermediate[i] %= R1_DIV;
    }

    let mut raw_base58 = [0u8; RAW58_SZ_32];
    let mut limbs_done = 0usize;

    ensure_limb(&intermediate, &mut raw_base58, &mut limbs_done, 0);

    let mut raw_leading_0s = 0usize;
    while raw_leading_0s < RAW58_SZ_32 {
        ensure_limb(
            &intermediate,
            &mut raw_base58,
            &mut limbs_done,
            raw_leading_0s / 5,
        );
        if raw_base58[raw_leading_0s] != 0 {
            break;
        }
        raw_leading_0s += 1;
    }

    let skip = raw_leading_0s - in_leading_0s;
    let encoded_length = RAW58_SZ_32 - skip;

    if patterns.is_empty() {
        return 1;
    }

    // Same per-char early-reject walk as the original single-pattern
    // matcher; extra patterns re-use already-emitted limbs.
    let mut mask = 0u64;
    for (pi, p) in patterns.iter().enumerate() {
        if active & (1u64 << pi) == 0 {
            continue;
        }
        if p.prefix_len as usize > encoded_length
            || p.suffix_len as usize > encoded_length
        {
            continue;
        }
        let mut ok = true;
        for i in 0..p.prefix_len as usize {
            let rb_idx = skip + i;
            ensure_limb(
                &intermediate,
                &mut raw_base58,
                &mut limbs_done,
                rb_idx / 5,
            );
            if (p.prefix_masks[i] >> raw_base58[rb_idx]) & 1 == 0 {
                ok = false;
                break;
            }
        }
        if ok && p.suffix_len > 0 {
            let suffix_len = p.suffix_len as usize;
            let tail_start = skip + encoded_length - suffix_len;
            let last_limb = (skip + encoded_length - 1) / 5;
            ensure_limb(
                &intermediate,
                &mut raw_base58,
                &mut limbs_done,
                last_limb,
            );
            for i in 0..suffix_len {
                if (p.suffix_masks[i] >> raw_base58[tail_start + i]) & 1 == 0 {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            mask |= 1u64 << pi;
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fast::pubkey_of_seed;
    use sha2::{Digest, Sha512};

    fn encode_matches(
        bytes: &[u8; 32],
        prefix: &str,
        suffix: &str,
        ci: bool,
    ) -> bool {
        let s = fd_bs58::encode_32(*bytes);
        if ci {
            let lc: String =
                s.chars()
                    .map(|c| {
                        if c == 'L' {
                            c
                        } else {
                            c.to_ascii_lowercase()
                        }
                    })
                    .collect();
            (prefix.is_empty() || lc.starts_with(prefix))
                && (suffix.is_empty() || lc.ends_with(suffix))
        } else {
            (prefix.is_empty() || s.starts_with(prefix))
                && (suffix.is_empty() || s.ends_with(suffix))
        }
    }

    #[test]
    fn agrees_with_full_encode_random() {
        let target = MatchTargets::new(&[("zz", "LM")], false);
        for i in 0u32..5000 {
            let h: [u8; 64] = Sha512::digest(i.to_le_bytes()).into();
            let seed: [u8; 32] = h[..32].try_into().unwrap();
            let bytes = pubkey_of_seed(&seed);
            assert_eq!(
                target.match_mask(&bytes) != 0,
                encode_matches(&bytes, "zz", "LM", false),
                "seed {i}"
            );
        }
    }

    #[test]
    fn agrees_with_full_encode_ci() {
        let target = MatchTargets::new(&[("mithriL", "")], true);
        for i in 0u32..2000 {
            let h: [u8; 64] =
                Sha512::digest((i ^ 0xdeadbeef).to_le_bytes()).into();
            let seed: [u8; 32] = h[..32].try_into().unwrap();
            let bytes = pubkey_of_seed(&seed);
            assert_eq!(
                target.match_mask(&bytes) != 0,
                encode_matches(&bytes, "mithriL", "", true),
                "seed {i}"
            );
        }
    }

    #[test]
    fn agrees_on_known_keys() {
        let keys = [
            "XkCriyrNwS3G4rzAXtG5B1nnvb5Ka1JtCku93VqeKAr",
            "11111111111111111111111111111111",
            "1zfbgASTPZHoQ5DhqS5f2bnJk88rxMi137DmZowDztN",
        ];
        for key in keys {
            let bytes = fd_bs58::decode_32(key).unwrap();
            let prefix = &key[..key.len().min(3)];
            let suffix = &key[key.len().saturating_sub(2)..];
            let target = MatchTargets::new(&[(prefix, suffix)], false);
            assert!(target.match_mask(&bytes) != 0, "{key}");
        }
    }

    #[test]
    fn or_of_two_patterns() {
        let key = "XkCriyrNwS3G4rzAXtG5B1nnvb5Ka1JtCku93VqeKAr";
        let bytes = fd_bs58::decode_32(key).unwrap();
        let miss =
            MatchTargets::new(&[("zzz", ""), ("aaa", "qq")], false);
        assert_eq!(miss.match_mask(&bytes), 0);
        let hit =
            MatchTargets::new(&[("zzz", ""), ("XkC", "KAr")], false);
        assert_eq!(hit.match_mask(&bytes), 0b10);
        let pref_only =
            MatchTargets::new(&[("nope", "nope"), ("XkC", "")], false);
        assert_eq!(pref_only.match_mask(&bytes), 0b10);
    }

    #[test]
    fn prefix_ranges_skip_empty_and_ci() {
        assert!(prefix_ranges("Harmonic", false).is_some());
        assert!(prefix_ranges("1abc", false).is_some());
        assert!(prefix_ranges("Harmonic", true).is_none());
        assert!(prefix_ranges("", false).is_none());
    }

    #[test]
    fn prefix_only_range_agrees_with_encode() {
        let key = "XkCriyrNwS3G4rzAXtG5B1nnvb5Ka1JtCku93VqeKAr";
        let bytes = fd_bs58::decode_32(key).unwrap();
        let hit = MatchTargets::new(&[("XkC", "")], false);
        assert_eq!(hit.match_mask(&bytes), 0b1);
        let miss = MatchTargets::new(&[("XkD", "")], false);
        assert_eq!(miss.match_mask(&bytes), 0);
    }

    /// Pseudo-random 32 bytes; every 4th sample starts with zero bytes
    /// so that addresses with leading `1`s are exercised.
    fn sample(i: u32) -> [u8; 32] {
        let h: [u8; 64] = Sha512::digest(i.to_le_bytes()).into();
        let mut bytes: [u8; 32] = h[..32].try_into().unwrap();
        if i.is_multiple_of(4) {
            bytes[..(1 + i as usize / 4 % 3)].fill(0);
        }
        bytes
    }

    fn words_of(bytes: &[u8; 32]) -> Words {
        let mut y = *bytes;
        y[31] &= 0x7f;
        core::array::from_fn(|i| {
            let word = y[8 * i..8 * i + 8].try_into().unwrap();
            [u64::from_le_bytes(word); 8]
        })
    }

    fn matches_either_sign(t: &MatchTargets, bytes: &[u8; 32]) -> bool {
        let mut other = *bytes;
        other[31] ^= 0x80;
        t.match_mask(bytes) != 0 || t.match_mask(&other) != 0
    }

    #[test]
    fn leading_ones_prefix_agrees_with_encode() {
        for i in 0u32..4000 {
            let bytes = sample(i);
            let address = fd_bs58::encode_32(bytes);
            for other in [sample(i + 1), sample(i + 4)] {
                let prefix = &fd_bs58::encode_32(other)[..3];
                let target = MatchTargets::new(&[(prefix, "")], false);
                assert_eq!(
                    target.match_mask(&bytes) != 0,
                    address.starts_with(prefix),
                    "{address} vs {prefix}"
                );
            }
            let own = MatchTargets::new(&[(&address[..4], "")], false);
            assert!(own.match_mask(&bytes) != 0, "{address}");
        }
        let ones = MatchTargets::new(&[("11", "")], false);
        assert!(ones.match_mask(&[0u8; 32]) != 0);
        let mut one = [0u8; 32];
        one[1] = 1;
        assert!(ones.match_mask(&one) == 0);
    }

    /// The sieve must pass every y that the matcher accepts with either
    /// sign of x, whatever the pattern.
    #[test]
    fn sieve_never_rejects_a_match() {
        for i in 0u32..600 {
            let bytes = sample(i);
            let address = fd_bs58::encode_32(bytes);
            let ci = i % 2 == 1;
            let fold = |s: &str| -> String {
                if !ci {
                    return s.to_string();
                }
                s.chars()
                    .map(|c| match c {
                        'L' => c,
                        _ => c.to_ascii_lowercase(),
                    })
                    .collect()
            };
            let n = address.len();
            let (p, s) = (1 + i as usize % 5, 1 + i as usize % 7);
            let patterns = [
                (fold(&address[..p]), String::new()),
                (String::new(), fold(&address[n - s..])),
                (fold(&address[..p]), fold(&address[n - s..])),
            ];
            for (prefix, suffix) in &patterns {
                // Alone, and next to patterns that match nothing here.
                for decoys in
                    [vec![], vec![("zzzz", ""), ("", "z1z1z")]]
                {
                    let mut all = decoys;
                    all.push((prefix, suffix));
                    let target = MatchTargets::new(&all, ci);
                    assert!(target.match_mask(&bytes) != 0);
                    let sieve = target.sieve(u64::MAX);
                    assert!(
                        sieve.pass(&words_of(&bytes), 3),
                        "{address}: {prefix}...{suffix} ci={ci}"
                    );
                }
            }
        }
    }

    /// For patterns the sieve can decide on its own (a short prefix, or
    /// a suffix of at most `TAIL_DIGITS`), it passes nothing else.
    #[test]
    fn sieve_is_exact_for_short_patterns() {
        for (pattern, ci) in [
            (("7", ""), false),
            (("ab", ""), false),
            (("1", ""), false),
            (("ab", ""), true),
            (("", "z"), false),
            (("", "Qr"), false),
            (("", "qr"), true),
        ] {
            let target = MatchTargets::new(&[pattern], ci);
            let sieve = target.sieve(1);
            let mut passed = 0;
            for i in 0u32..60_000 {
                let bytes = sample(i);
                let pass = sieve.pass(&words_of(&bytes), 0);
                assert_eq!(
                    pass,
                    matches_either_sign(&target, &bytes),
                    "{pattern:?} ci={ci} {}",
                    fd_bs58::encode_32(bytes)
                );
                passed += pass as u32;
            }
            assert!(passed > 0, "{pattern:?} never matched");
        }
    }

    #[test]
    fn sieve_follows_the_active_set() {
        let target =
            MatchTargets::new(&[("ab", ""), ("", "xy")], false);
        assert_eq!(target.sieve(0b01).keys_per_y, 1);
        assert_eq!(target.sieve(0b10).keys_per_y, 2);
        let none = target.sieve(0);
        for i in 0u32..1000 {
            assert!(!none.pass(&words_of(&sample(i)), 0));
        }
    }

    #[test]
    fn gpu_blob_roundtrip_header() {
        let t = MatchTargets::new(&[("ab", "xy"), ("Z", "")], false);
        let blob = t.gpu_blob();
        assert_eq!(&blob[..4], &2u32.to_le_bytes());
        assert_eq!(blob[4], 2); // max prefix
        assert_eq!(blob[5], 2); // max suffix
        assert_eq!(blob[6], 2); // plen of first
    }

    #[test]
    fn parse_pattern_classes_and_repeats() {
        assert_eq!(parse_pattern_masks("#{3}", false).unwrap(), vec![BS58_DIGITS; 3]);
        assert_eq!(parse_pattern_masks("[1-9]{3}", false).unwrap(), vec![BS58_DIGITS; 3]);
        assert_eq!(parse_pattern_masks("[0-9]{2}", false).unwrap(), vec![BS58_DIGITS; 2]);
        assert_eq!(parse_pattern_masks("@{4}", false).unwrap(), vec![BS58_LETTERS; 4]);
        assert_eq!(parse_pattern_masks("[^1-9]{4}", false).unwrap(), vec![BS58_LETTERS; 4]);
        assert_eq!(parse_pattern_masks("^{2}", false).unwrap(), vec![BS58_UPPER; 2]);
        assert_eq!(parse_pattern_masks("[A-Z]{2}", false).unwrap(), vec![BS58_UPPER; 2]);
        assert_eq!(parse_pattern_masks("_{2}", false).unwrap(), vec![BS58_LOWER; 2]);
        assert_eq!(parse_pattern_masks("[a-z]{2}", false).unwrap(), vec![BS58_LOWER; 2]);
        assert_eq!(parse_pattern_masks("?", false).unwrap(), vec![BS58_ALL]);
        assert_eq!(
            parse_pattern_masks("(^_){2}", false).unwrap(),
            vec![BS58_UPPER, BS58_LOWER, BS58_UPPER, BS58_LOWER]
        );
        assert_eq!(expand_literal_pattern("a{4}").unwrap(), Some("aaaa".into()));
        assert_eq!(expand_literal_pattern("#{4}").unwrap(), None);
        assert!(pattern_is_literal("SoL{2}").unwrap());
        assert!(!pattern_is_literal("SoL#{2}").unwrap());

        for bad in ["[0]", "[O]", "[]", "()", "#{0}", "#{45}", "[1-9", "(a", "a}", "0abc"] {
            assert!(parse_pattern_masks(bad, false).is_err(), "expected error for {bad}");
        }
    }

    fn string_matches_masks(addr: &str, pref: &[u64], suf: &[u64]) -> bool {
        let b = addr.as_bytes();
        if b.len() < pref.len() || b.len() < suf.len() {
            return false;
        }
        for (i, &m) in pref.iter().enumerate() {
            let idx = bs58_index(b[i]).unwrap();
            if (m >> idx) & 1 == 0 {
                return false;
            }
        }
        let start = b.len() - suf.len();
        for (i, &m) in suf.iter().enumerate() {
            let idx = bs58_index(b[start + i]).unwrap();
            if (m >> idx) & 1 == 0 {
                return false;
            }
        }
        true
    }

    #[test]
    fn class_matcher_and_sieve_soundness() {
        let cases = [
            ("#{2}", "", false),
            ("#{3}", "", false),
            ("@{4}", "", false),
            ("^{2}", "", false),
            ("_{2}", "", false),
            ("[1-9A-F]{2}", "", false),
            ("[78]{2}", "", false),
            ("(^_){2}", "", false),
            ("?{44}", "", false),
            ("@{44}", "", false),
            ("1#{2}", "", false),
            ("", "#{2}", false),
            ("", "^{2}", false),
            ("", "_{2}", false),
            ("", "[2468]{2}", false),
            ("#{2}", "#{2}", false),
            ("HarmonicSoLana", "", true),
        ];

        for &(pref, suf, ci) in &cases {
            let p_masks = parse_pattern_masks(pref, ci).unwrap();
            let s_masks = parse_pattern_masks(suf, ci).unwrap();
            let target = MatchTargets::new(&[(pref, suf)], ci);
            let sieve = target.sieve(1);

            for i in 0u32..5_000 {
                let bytes = sample(i);
                let addr = fd_bs58::encode_32(bytes);
                let expected = string_matches_masks(&addr, &p_masks, &s_masks);
                let actual = target.match_mask(&bytes) != 0;
                assert_eq!(actual, expected, "{pref}...{suf} ci={ci} on {addr}");
                if matches_either_sign(&target, &bytes) {
                    assert!(
                        sieve.pass(&words_of(&bytes), 5),
                        "sieve rejected valid match {addr} for {pref}...{suf} ci={ci}"
                    );
                }
            }
        }
    }

    #[test]
    fn mask_probability_matches_empirical_rates() {
        // Test against 40,000 uniform 32-byte samples.
        let cases = [
            ("#{2}", ""),
            ("@{6}", ""),
            ("^{2}", ""),
            ("_{2}", ""),
            ("", "#{2}"),
            ("?{44}", ""),
        ];
        let n = 40_000u32;
        for &(pref, suf) in &cases {
            let p_masks = parse_pattern_masks(pref, false).unwrap();
            let s_masks = parse_pattern_masks(suf, false).unwrap();
            let prob = bs58_masks_probability(&p_masks, &s_masks);
            let target = MatchTargets::new(&[(pref, suf)], false);
            let mut hits = 0u32;
            for i in 0..n {
                let h: [u8; 64] = Sha512::digest((i + 1_000_000).to_le_bytes()).into();
                let bytes: [u8; 32] = h[..32].try_into().unwrap();
                if target.match_mask(&bytes) != 0 {
                    hits += 1;
                }
            }
            let expected = prob * n as f64;
            let std_dev = (expected * (1.0 - prob)).sqrt().max(1.0);
            assert!(
                (hits as f64 - expected).abs() < 4.5 * std_dev,
                "{pref}...{suf}: got {hits}, expected {expected:.1} (prob={prob:.6e})"
            );
        }
    }
}
