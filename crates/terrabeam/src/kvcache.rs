//! KV cache types: llama.cpp's cache type names, or `K:V` for a different type per half (`tbq1_0:tbq2_0`).
//! TurboQuant caches (tbq4_0, tbq3_0, tbq2_0, tbq1_0: 4.125 to 1.125 bits per value, read directly by the attention
//! kernel) need a llama.cpp build that has them; their memory per token comes from the manifest when it lists them, else
//! from the bits per value. Grouped TurboQuant (tbqg1_0, tbqg2_0: 1.0625 / 2.0625 bits, head size 256) also needs the
//! model's calibrated K/V bases (manifest `kv_basis`).

use std::collections::BTreeMap;

/// bits per cached value
pub fn bits(t: &str) -> Option<f64> {
    Some(match t {
        "f32" => 32.0,
        "f16" | "bf16" => 16.0,
        "q8_0" => 8.5,
        "q5_1" => 6.0,
        "q5_0" => 5.5,
        "q4_1" => 5.0,
        "q4_0" | "iq4_nl" => 4.5,
        "tbq4_0" => 4.125,
        "tbq3_0" => 3.125,
        "tbq2_0" => 2.125,
        "tbq1_0" => 1.125,
        "tbqg2_0" => 2.0625,
        "tbqg1_0" => 1.0625,
        _ => return None,
    })
}

/// the K and V halves of a cache name ("q8_0" = both halves)
pub fn halves(kv: &str) -> (&str, &str) {
    kv.split_once(':').unwrap_or((kv, kv))
}

/// a TurboQuant cache on either half
pub fn is_turbo(kv: &str) -> bool {
    let (k, v) = halves(kv);
    k.starts_with("tbq") || v.starts_with("tbq")
}

/// a grouped TurboQuant cache on either half (needs the model's K/V bases)
pub fn is_grouped(kv: &str) -> bool {
    let (k, v) = halves(kv);
    k.starts_with("tbqg") || v.starts_with("tbqg")
}

/// a quantized cache on either half (not f16 / bf16 / f32)
pub fn is_quantized(kv: &str) -> bool {
    let (k, v) = halves(kv);
    [k, v].iter().any(|t| !matches!(*t, "f16" | "bf16" | "f32"))
}

/// clap value parser for --kv: a known type, or K:V of two known types (written as one type when both halves agree)
pub fn parse(s: &str) -> Result<String, String> {
    let (k, v) = halves(s);
    for t in [k, v] {
        if bits(t).is_none() {
            return Err(format!("unknown cache type {t}: use f16, q8_0, q4_0, tbq4_0, tbq3_0, tbq2_0, tbq1_0, tbqg2_0, tbqg1_0, or K:V such as tbqg1_0:tbq1_0"));
        }
    }
    Ok(if k == v { k.to_string() } else { s.to_string() })
}

/// llama-server arguments for cache `kv`
pub fn server_args(kv: &str) -> Vec<String> {
    let (k, v) = halves(kv);
    vec!["-ctk".into(), k.into(), "-ctv".into(), v.into()]
}

/// memory per token of context for cache `kv`: the manifest's own figure, else the nearest one it gives (q4_0, q8_0, f16)
/// scaled by bits per value. A TurboQuant cache gets 10% on top: llama.cpp keeps the indexer keys of sparse-attention
/// models at q4_0 next to it, which a figure scaled from a plain cache does not count. At 1-2 bits that indexer is a large
/// share of the cache (MB3: 720 B/token next to 1440 B for tbq1 K+V), so such models list their TurboQuant figures.
pub fn bytes_per_token(table: &BTreeMap<String, u64>, kv: &str) -> Option<u64> {
    if let Some(b) = table.get(kv) {
        return Some(*b);
    }
    let (k, v) = halves(kv);
    let want = (bits(k)? + bits(v)?) / 2.0;
    let (base, b) = ["q4_0", "q8_0", "f16"].iter().find_map(|n| table.get(*n).map(|b| (*n, *b)))?;
    let scaled = b as f64 * want / bits(base)?;
    Some((scaled * if is_turbo(kv) { 1.1 } else { 1.0 }).ceil() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_names_and_pairs() {
        assert_eq!(parse("q8_0").unwrap(), "q8_0");
        assert_eq!(parse("tbq1_0:tbq2_0").unwrap(), "tbq1_0:tbq2_0");
        assert_eq!(parse("tbq3_0:tbq3_0").unwrap(), "tbq3_0");
        assert!(parse("q3_0").is_err() && parse("tbq1_0:x").is_err());
        assert_eq!(server_args("tbq1_0:tbq2_0"), ["-ctk", "tbq1_0", "-ctv", "tbq2_0"]);
        assert!(is_turbo("q8_0:tbq4_0") && !is_turbo("q4_0"));
        assert!(is_quantized("q8_0") && is_quantized("f16:tbq2_0") && !is_quantized("f16") && !is_quantized("bf16:f16"));
        assert_eq!(parse("tbqg1_0:tbq1_0").unwrap(), "tbqg1_0:tbq1_0");
        assert!(is_turbo("tbqg1_0:tbq1_0") && is_grouped("tbqg1_0:tbq1_0") && !is_grouped("tbq1_0:tbq2_0"));
    }

    #[test]
    fn bytes_from_manifest_or_bits() {
        let t: BTreeMap<String, u64> = [("f16".to_string(), 30720), ("q4_0".to_string(), 5760), ("tbq2_0".to_string(), 4080)].into();
        assert_eq!(bytes_per_token(&t, "f16"), Some(30720));
        assert_eq!(bytes_per_token(&t, "tbq2_0"), Some(4080));
        // 5760 * (1.125 + 2.125) / 2 / 4.5 * 1.1
        assert_eq!(bytes_per_token(&t, "tbq1_0:tbq2_0"), Some(2288));
        let f: BTreeMap<String, u64> = [("f16".to_string(), 16000)].into();
        assert_eq!(bytes_per_token(&f, "q8_0"), Some(8500));
        assert_eq!(bytes_per_token(&BTreeMap::new(), "q8_0"), None);
    }
}
