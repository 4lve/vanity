//! Expanded ed25519 secret keys: a scalar and a nonce prefix, no seed.
//!
//! RFC 8032 derives both halves of a signing key from a 32-byte seed:
//! `SHA-512(seed)` is split into a scalar `a` (after clamping) and a
//! nonce prefix. Signing only ever uses those two halves, so a key can
//! exist without a seed, which is what `grind-expanded` produces. Such
//! a key signs like any other and its signatures verify everywhere, but
//! it cannot be written as a Solana `keypair.json` (seed ‖ pubkey): no
//! seed hashes to it. Hence a file format of its own, with named fields
//! so that nothing mistakes it for one.

use curve25519_dalek::{EdwardsPoint, Scalar};
use ed25519_dalek::{
    hazmat::{raw_sign, ExpandedSecretKey},
    Signature, VerifyingKey,
};
use rand::{rngs::OsRng, RngCore};
use serde_json::{json, Value};
use sha2::Sha512;

const KIND: &str = "ed25519-expanded-secret-key";

pub struct ExpandedKey {
    /// The secret `a`, reduced mod ℓ. Not clamped: do not hand it to a
    /// loader that clamps (e.g. `ExpandedSecretKey::from_bytes`).
    pub scalar: Scalar,
    /// Secret bytes hashed into every signature's nonce. RFC 8032 takes
    /// them from the seed's hash; any secret random bytes do.
    pub nonce_prefix: [u8; 32],
    /// `scalar·B`, compressed.
    pub pubkey: [u8; 32],
}

fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn unhex(text: &str) -> Option<[u8; 32]> {
    let mut out = [0u8; 32];
    if text.len() != 64 || !text.is_ascii() {
        return None;
    }
    for (byte, pair) in out
        .iter_mut()
        .zip(text.as_bytes().chunks(2))
    {
        let pair = std::str::from_utf8(pair).ok()?;
        *byte = u8::from_str_radix(pair, 16).ok()?;
    }
    Some(out)
}

impl ExpandedKey {
    /// Pair `scalar` with a fresh nonce prefix from the OS.
    pub fn new(scalar: Scalar) -> Self {
        let mut nonce_prefix = [0u8; 32];
        OsRng.fill_bytes(&mut nonce_prefix);
        ExpandedKey {
            scalar,
            nonce_prefix,
            pubkey: EdwardsPoint::mul_base(&scalar)
                .compress()
                .to_bytes(),
        }
    }

    pub fn address(&self) -> String {
        fd_bs58::encode_32(self.pubkey)
    }

    pub fn to_json(&self) -> String {
        let value = json!({
            "kind": KIND,
            "public_key": self.address(),
            "scalar_hex": hex(&self.scalar.to_bytes()),
            "nonce_prefix_hex": hex(&self.nonce_prefix),
        });
        serde_json::to_string_pretty(&value).unwrap()
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let value: Value = serde_json::from_str(text)
            .map_err(|e| format!("not JSON: {e}"))?;
        let field = |name: &str| {
            value
                .get(name)
                .and_then(Value::as_str)
                .ok_or(format!("missing string field `{name}`"))
        };
        if field("kind")? != KIND {
            return Err(format!("`kind` is not \"{KIND}\""));
        }
        let scalar = unhex(field("scalar_hex")?)
            .and_then(|b| Scalar::from_canonical_bytes(b).into_option())
            .ok_or(
                "`scalar_hex` is not 32 bytes below the group order",
            )?;
        let nonce_prefix = unhex(field("nonce_prefix_hex")?)
            .ok_or("`nonce_prefix_hex` is not 32 bytes of hex")?;
        let key = ExpandedKey {
            scalar,
            nonce_prefix,
            pubkey: EdwardsPoint::mul_base(&scalar)
                .compress()
                .to_bytes(),
        };
        // Signing with a public key that is not scalar·B leaks the
        // scalar, so never trust the stored one.
        if field("public_key")? != key.address() {
            return Err(format!(
                "`public_key` does not belong to this scalar (expected {})",
                key.address()
            ));
        }
        Ok(key)
    }

    /// Standard ed25519 signature: `r = H(prefix ‖ M)`, `R = r·B`,
    /// `S = r + H(R ‖ A ‖ M)·a`.
    pub fn sign(&self, message: &[u8]) -> [u8; 64] {
        let secret = ExpandedSecretKey {
            scalar: self.scalar,
            hash_prefix: self.nonce_prefix,
        };
        let public = VerifyingKey::from_bytes(&self.pubkey)
            .expect("scalar·B is a valid point");
        raw_sign::<Sha512>(&secret, message, &public).to_bytes()
    }
}

/// Strict verification, as Solana does it: canonical `S`, and neither
/// the key nor `R` of small order.
pub fn verify(
    pubkey: &[u8; 32],
    message: &[u8],
    sig: &[u8; 64],
) -> bool {
    VerifyingKey::from_bytes(pubkey).is_ok_and(|key| {
        key.verify_strict(message, &Signature::from_bytes(sig))
            .is_ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fast::walk::random_scalar;

    #[test]
    fn signs_and_roundtrips() {
        for _ in 0..50 {
            let key = ExpandedKey::new(random_scalar());
            let reloaded =
                ExpandedKey::from_json(&key.to_json()).unwrap();
            assert_eq!(reloaded.scalar, key.scalar);
            assert_eq!(reloaded.nonce_prefix, key.nonce_prefix);
            let sig = reloaded.sign(b"hello");
            assert!(verify(&key.pubkey, b"hello", &sig));
            assert!(!verify(&key.pubkey, b"hellp", &sig));
        }
    }

    #[test]
    fn agrees_with_a_seed_derived_key() {
        use ed25519_dalek::{Signer, SigningKey};
        let signing = SigningKey::from_bytes(&[7u8; 32]);
        let seeded = ExpandedSecretKey::from(&[7u8; 32]);
        let key = ExpandedKey {
            scalar: seeded.scalar,
            nonce_prefix: seeded.hash_prefix,
            pubkey: signing.verifying_key().to_bytes(),
        };
        assert_eq!(key.sign(b"msg"), signing.sign(b"msg").to_bytes());
    }

    #[test]
    fn rejects_a_mismatched_public_key() {
        let key = ExpandedKey::new(random_scalar());
        let other = ExpandedKey::new(random_scalar());
        let forged = key
            .to_json()
            .replace(&key.address(), &other.address());
        assert!(ExpandedKey::from_json(&forged).is_err());
        assert!(ExpandedKey::from_json("[1, 2, 3]").is_err());
    }
}
