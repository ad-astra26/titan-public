//! authkey — HKDF-SHA256 derivation of the bus authkey from Titan's identity.

use hkdf::Hkdf;
use sha2::Sha256;

pub use crate::constants::{AUTHKEY_BYTES, AUTHKEY_HKDF_INFO, AUTHKEY_HKDF_SALT};

/// Errors during authkey derivation.
#[derive(Debug, thiserror::Error)]
pub enum AuthkeyError {
    /// `identity_secret_bytes` was empty.
    #[error("identity_secret_bytes is empty — cannot derive authkey")]
    EmptyIdentity,
    /// Internal HKDF expand error (only fires for output > 255*32 bytes; not reachable with our 32-byte output).
    #[error("HKDF-Expand error: {0}")]
    HkdfExpand(String),
}

/// Derive the bus HMAC authkey from Titan's identity secret via HKDF-SHA256.
pub fn derive_bus_authkey(
    identity_secret_bytes: &[u8],
) -> Result<[u8; AUTHKEY_BYTES as usize], AuthkeyError> {
    if identity_secret_bytes.is_empty() {
        return Err(AuthkeyError::EmptyIdentity);
    }

    let hk = Hkdf::<Sha256>::new(Some(AUTHKEY_HKDF_SALT), identity_secret_bytes);
    let mut okm = [0u8; AUTHKEY_BYTES as usize];
    hk.expand(AUTHKEY_HKDF_INFO, &mut okm)
        .map_err(|e| AuthkeyError::HkdfExpand(format!("{e:?}")))?;
    Ok(okm)
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Constants ─────────────────────────────────────────────────────────

    #[test]
    fn constants_match_spec_v1() {
        assert_eq!(AUTHKEY_BYTES, 32);
        assert_eq!(AUTHKEY_HKDF_SALT, b"titan-bus-v1");
        assert_eq!(AUTHKEY_HKDF_INFO, b"titan-bus");
    }

    // ── Determinism ───────────────────────────────────────────────────────

    #[test]
    fn deterministic_same_inputs() {
        let secret = b"identity-secret-32-bytes-exactly";
        let a = derive_bus_authkey(secret).unwrap();
        let b = derive_bus_authkey(secret).unwrap();
        assert_eq!(a, b);
    }

    // ── Output length ─────────────────────────────────────────────────────

    #[test]
    fn output_always_32_bytes() {
        for secret_len in [1, 16, 32, 64, 128, 1024] {
            let secret = vec![0x42u8; secret_len];
            let key = derive_bus_authkey(&secret).unwrap();
            assert_eq!(key.len(), AUTHKEY_BYTES as usize);
        }
    }

    // ── Per-Titan isolation via identity secrets ──────────────────────────

    #[test]
    fn identity_secret_isolation() {
        // Different identity → different authkeys (the per-Titan isolation path).
        let k1 = derive_bus_authkey(b"identity-secret-AAAAAAAAAAAAAAAAAA").unwrap();
        let k2 = derive_bus_authkey(b"identity-secret-BBBBBBBBBBBBBBBBBB").unwrap();
        assert_ne!(k1, k2);
    }

    // ── Input validation ──────────────────────────────────────────────────

    #[test]
    fn empty_secret_rejected() {
        let result = derive_bus_authkey(b"");
        assert!(matches!(result, Err(AuthkeyError::EmptyIdentity)));
    }
}
