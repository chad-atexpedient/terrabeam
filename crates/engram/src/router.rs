//! Hierarchical centroid table router for Tablinum-Loop (`domain_router.bin`).
//!
//! Binary format `TBLR` v1:
//!   - magic: `[u8; 4]` = `b"TBLR"`
//!   - version: `u32` LE (`1`)
//!   - n_tables: `u32` LE
//!   - k_per_table: `u32` LE
//!   - dim: `u32` LE
//!   - names_json_len: `u32` LE
//!   - names_json: UTF-8 JSON array of `n_tables` table names
//!   - centroids: `n_tables * k_per_table * dim` `f32` LE L2-normalized floats

use anyhow::{ensure, Context, Result};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"TBLR";
const VERSION: u32 = 1;

fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[derive(Clone, Debug)]
pub struct TableRouter {
    pub tables: Vec<String>,
    pub k_per_table: usize,
    pub dim: usize,
    /// Flattened `[n_tables, k_per_table, dim]` normalized centroids.
    pub centroids: Vec<f32>,
}

impl TableRouter {
    /// Construct a `TableRouter` from table names and flattened `[n_tables * k_per_table * dim]` centroids.
    pub fn from_parts(tables: Vec<String>, k_per_table: usize, dim: usize, mut centroids: Vec<f32>) -> Result<Self> {
        ensure!(!tables.is_empty(), "router requires at least one table");
        ensure!(k_per_table > 0 && dim > 0, "k_per_table and dim must be positive");
        let expected = tables.len() * k_per_table * dim;
        ensure!(
            centroids.len() == expected,
            "centroid length mismatch: expected {expected}, got {}",
            centroids.len()
        );
        for chunk in centroids.chunks_exact_mut(dim) {
            l2_normalize(chunk);
        }
        Ok(Self { tables, k_per_table, dim, centroids })
    }

    /// Load a `TBLR` v1 binary table router file.
    pub fn open(path: &Path) -> Result<Self> {
        let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        ensure!(buf.len() >= 24, "router file too short: {}", buf.len());
        ensure!(&buf[0..4] == MAGIC, "invalid TBLR magic");

        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
        };
        let ver = u32_at(4);
        ensure!(ver == VERSION, "unsupported TBLR version {ver}");
        let n_tables = u32_at(8) as usize;
        let k_per_table = u32_at(12) as usize;
        let dim = u32_at(16) as usize;
        let names_len = u32_at(20) as usize;

        let names_end = 24 + names_len;
        ensure!(buf.len() >= names_end, "truncated table names header");
        let tables: Vec<String> = serde_json::from_slice(&buf[24..names_end]).context("parse router table names")?;
        ensure!(tables.len() == n_tables, "table name count {} != header {n_tables}", tables.len());

        let float_bytes = n_tables * k_per_table * dim * 4;
        ensure!(
            buf.len() == names_end + float_bytes,
            "centroid payload size mismatch: expected {}, got {}",
            float_bytes,
            buf.len() - names_end
        );
        let centroids: Vec<f32> = buf[names_end..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        Ok(Self { tables, k_per_table, dim, centroids })
    }

    /// Persist the router in `TBLR` v1 binary format.
    pub fn save(&self, path: &Path) -> Result<()> {
        let names_bytes = serde_json::to_vec(&self.tables)?;
        let mut f = File::create(path).with_context(|| format!("create {}", path.display()))?;
        f.write_all(MAGIC)?;
        f.write_all(&VERSION.to_le_bytes())?;
        f.write_all(&(self.tables.len() as u32).to_le_bytes())?;
        f.write_all(&(self.k_per_table as u32).to_le_bytes())?;
        f.write_all(&(self.dim as u32).to_le_bytes())?;
        f.write_all(&(names_bytes.len() as u32).to_le_bytes())?;
        f.write_all(&names_bytes)?;
        for v in &self.centroids {
            f.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    /// Score all tables by maximum inner product across their centroids and return the top `top_m`.
    pub fn route(&self, qv: &[f32], top_m: usize) -> Vec<(String, f32)> {
        if qv.len() != self.dim || self.tables.is_empty() || top_m == 0 {
            return Vec::new();
        }
        let mut qn = qv.to_vec();
        l2_normalize(&mut qn);

        let stride = self.k_per_table * self.dim;
        let mut scored: Vec<(usize, f32)> = self
            .tables
            .iter()
            .enumerate()
            .map(|(ti, _)| {
                let table_slice = &self.centroids[ti * stride..(ti + 1) * stride];
                let mut best = f32::NEG_INFINITY;
                for c in table_slice.chunks_exact(self.dim) {
                    let dot = c.iter().zip(qn.iter()).map(|(a, b)| a * b).sum::<f32>();
                    if dot > best {
                        best = dot;
                    }
                }
                (ti, best)
            })
            .collect();

        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(top_m.min(self.tables.len()));
        scored.into_iter().map(|(ti, sc)| (self.tables[ti].clone(), sc)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_100_table_routing() {
        let n_tables = 100usize;
        let k = 8usize;
        let dim = 16usize;
        let mut tables = Vec::with_capacity(n_tables);
        let mut centroids = vec![0.0f32; n_tables * k * dim];

        // Distinct orthogonal/angular directions per table bucket
        for ti in 0..n_tables {
            tables.push(format!("domain_{ti:03}"));
            let a = (ti as f32) * 0.6180339;
            for c_idx in 0..k {
                let base = (ti * k + c_idx) * dim;
                for d in 0..dim {
                    centroids[base + d] = ((a + (d as f32) * 0.37) * ((ti % 7 + 1) as f32) + (c_idx as f32) * 0.02).sin();
                }
            }
        }
        let router = TableRouter::from_parts(tables.clone(), k, dim, centroids).unwrap();

        let tmp = std::env::temp_dir().join("terrabeam_test_router.bin");
        router.save(&tmp).unwrap();
        let loaded = TableRouter::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.tables.len(), n_tables);
        assert_eq!(loaded.k_per_table, k);
        assert_eq!(loaded.dim, dim);

        // Query built from domain_042 centroid 0 must rank domain_042 in top-5 (specifically #1)
        let q = loaded.centroids[42 * k * dim..(42 * k + 1) * dim].to_vec();
        let hits = loaded.route(&q, 5);
        assert_eq!(hits.len(), 5);
        assert_eq!(hits[0].0, "domain_042");
    }
}
