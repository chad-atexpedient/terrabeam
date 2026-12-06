//! `tablinum.json` - the one file at the top of every Beam model repo that tells terrabeam how the model is meant to run.
//! Kept small and explicit so an agent reading the repo can follow it too (AGENTS.md points at it).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Manifest {
    pub schema: u32,
    pub name: String,
    #[serde(default)]
    pub stage: Option<String>,
    #[serde(default)]
    pub mission: Option<String>,
    /// pinned llama.cpp release tag (upstream builds run the model + MTP)
    #[serde(default)]
    pub llama_cpp: String,
    /// GitHub repo the llama.cpp release comes from (default ggml-org/llama.cpp). A looped model (`loop` set) needs a build
    /// with the loop runtime, e.g. `chadstthomas-svg/llama.cpp`; same asset names as upstream releases.
    #[serde(default)]
    pub llama_repo: Option<String>,
    /// GGUF files, best quality first; terrabeam takes the best one that fits the hardware
    #[serde(default)]
    pub quants: Vec<Quant>,
    #[serde(default)]
    pub mtp: Option<Mtp>,
    #[serde(default = "default_ctx")]
    pub context: u32,
    /// the longest context the model supports (`--ctx max`); default: `context`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_context: Option<u32>,
    /// device memory per token of context by KV cache type ("f16", "q8_0"): the KV cache plus the attention buffers that grow
    /// with the context (mask, dequantized cache). With it terrabeam fits the quant, the cache type and the longest context
    /// to the machine it runs on
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ctx_bytes_per_token: BTreeMap<String, u64>,
    /// the part of `ctx_bytes_per_token` that every GPU allocates for itself (attention work buffers that grow with the
    /// context; llama.cpp's layer split gives each GPU its own). On N GPUs it is counted N times (terrabeam 0.7)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctx_bytes_per_token_per_gpu: Option<u64>,
    /// RoPE stretch past the native window, applied only when the context asked for is longer than `stretch.native`
    /// (terrabeam 0.7), e.g. {"method": "yarn", "factor": 3, "native": 1048576} takes a 1M model to 3M
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stretch: Option<Stretch>,
    /// llama-server defaults for requests that do not set them (Ling: T 1.0 / top_p .95 / top_k 20; greedy loops when thinking)
    #[serde(default)]
    pub sampling: BTreeMap<String, f64>,
    #[serde(rename = "loop", default)]
    pub loop_cfg: Option<LoopSpec>,
    #[serde(default)]
    pub formats: BTreeMap<String, serde_json::Value>,
    /// Hugging Face weights for vLLM / SGLang, by engine name ("vllm", "sglang") or "hf" for both (terrabeam 0.6)
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub engines: BTreeMap<String, EngineSpec>,
    #[serde(default)]
    pub engram: Option<EngramSpec>,
    /// the serving setup the model was trained in (terrabeam warns when it runs the model differently)
    #[serde(default)]
    pub harness: Option<HarnessSpec>,
    /// LoRA adapters for this model, e.g. one per agent app (`terrabeam run <repo> --adapter opencode`)
    #[serde(default)]
    pub adapters: Vec<Adapter>,
    /// tensor-name patterns llama-server keeps in system RAM on a GPU machine (`-ot <pattern>=CPU`), e.g. Qwen4's
    /// 20B-parameter n-gram table (`per_layer_token_embd`): a lookup table read a few rows per token, so keeping it in RAM
    /// costs little speed and frees most of a GPU. Each quant's `host_bytes` says how much of its file this is.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub host_tensors: Vec<String>,
    /// vision projector for image input (`--mmproj`); `--no-vision` leaves it out
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj: Option<FileSpec>,
    /// per-layer K/V means for a quantized KV cache: a llama.cpp build with the mean hook (env LLAMA_KV_MEANS) subtracts them
    /// before the cache and adds the V mean back to the attention output. Exact for attention, and the cache quantizes a
    /// smaller signal (TurboQuant 2-3 bit caches: KLD -25..30%). Not used with an f16 cache; builds without the hook ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_means: Option<KvMeans>,
    /// per-layer K/V bases for grouped TurboQuant caches (tbqg1_0, tbqg2_0): the cache stores each head vector in its
    /// calibrated basis (env LLAMA_KV_BASIS of the mb3-lowkv llama.cpp). One file holds the records of every type and half.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_basis: Option<FileSpec>,
    /// KV cache types the planner may choose when none is given, best first (default f16, q8_0). A model whose llama.cpp has
    /// TurboQuant caches lists the low-bit ones it stays accurate with, so a longer context fits without --kv.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kv_auto: Vec<String>,
    /// the KV cache in system RAM, read in place by the GPU: for models whose attention reads a few thousand cells per query
    /// (MB3's QSA). When a context does not fit next to the model in VRAM, fitting may put the cache there; each token then
    /// costs `ctx_bytes_per_token` in RAM and `kv_host.gpu_bytes_per_token` on the GPU (terrabeam 0.7.1)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_host: Option<KvHost>,
}

/// `kv_host` in tablinum.json
#[derive(Clone, Debug, Deserialize, Serialize, Default, PartialEq)]
pub struct KvHost {
    /// what a token of context still takes on the GPU with the cache in RAM (MB3: the indexer's pooled-key mirror), bytes
    pub gpu_bytes_per_token: u64,
    /// the llama-server environment that moves the cache (MB3: LLAMA_KV_HOST=1, LLAMA_QSA_IDX_HOST=1)
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

/// `kv_means` in tablinum.json: the means file and the cache halves to center, "v" (default), "k" or "kv"
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct KvMeans {
    pub file: String,
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub which: Option<String>,
}

/// A file in the model repo with its size and, when known, its SHA-256.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FileSpec {
    pub file: String,
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct LoopSpec {
    #[serde(default)]
    pub band: [usize; 2],
    #[serde(default = "default_passes")]
    pub passes: usize,
    #[serde(default)]
    pub reenter: bool,
    #[serde(default = "default_reenter_dim")]
    pub reenter_dim: usize,
    #[serde(default)]
    pub per_pass_cache: bool,
    #[serde(default)]
    pub train_routers: bool,
    #[serde(default)]
    pub adaptive_exit: Option<AdaptiveExitSpec>,
}

fn default_passes() -> usize {
    1
}
fn default_reenter_dim() -> usize {
    256
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct AdaptiveExitSpec {
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub pass1_confidence_threshold: f32,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct RoutingSpec {
    #[serde(default)]
    pub strategy: String,
    #[serde(default = "default_top_tables")]
    pub top_tables: usize,
    #[serde(default = "default_centroids_per_table")]
    pub centroids_per_table: usize,
    #[serde(default = "default_embed_dim")]
    pub embed_dim: usize,
}

fn default_top_tables() -> usize {
    5
}
fn default_centroids_per_table() -> usize {
    8
}
fn default_embed_dim() -> usize {
    256
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct HarnessSpec {
    /// e.g. "tb1;inject=tablinum;k=3;tool=none;reasoning=keep" (proxy::harness_id)
    #[serde(default)]
    pub id: Option<String>,
    /// offer the library as a tool the model calls itself (models trained with it)
    #[serde(default)]
    pub library_tool: bool,
    /// give earlier reasoning back to the model when clients drop it (default on)
    #[serde(default = "yes")]
    pub keep_reasoning: bool,
    /// the session ledger this model is served with (flags override each field)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ledger: Option<LedgerSpec>,
    /// terrabeam's tools offered to the model: library, memory, conversation, calc (exact arithmetic for low-bit quants)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<String>>,
    /// memory notes recalled per request
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_k: Option<usize>,
}

/// Weights a Python engine (vLLM, SGLang) serves: a Hugging Face repo with safetensors, e.g.
/// {"repo": "expedient-ai/CTRL-35B-A3B", "bytes": 70000000000, "args": ["--trust-remote-code"]}.
#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct EngineSpec {
    pub repo: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// size of the weights (for the VRAM fit); when absent, the BF16 GGUF's size is used
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    /// extra server arguments for this engine
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
}

/// A context stretch (`stretch` in tablinum.json): position scaling the model was not trained with, used only past its native
/// window, so shorter contexts run exactly as trained.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Stretch {
    /// "yarn" (the one method llama.cpp, vLLM and SGLang all take)
    #[serde(default = "yarn")]
    pub method: String,
    /// how many times the native window, e.g. 3
    pub factor: f64,
    /// the window the model was trained for (YaRN's original context)
    pub native: u32,
}

fn yarn() -> String {
    "yarn".into()
}

impl Stretch {
    /// the longest context the stretch reaches
    pub fn reach(&self) -> u32 {
        (self.native as f64 * self.factor).min(u32::MAX as f64) as u32
    }
}

impl Manifest {
    /// the longest context terrabeam may run: `max_context` (default `context`), or further when a stretch reaches further
    pub fn longest(&self) -> u32 {
        let m = self.max_context.unwrap_or(self.context);
        self.stretch.as_ref().map(|s| s.reach().max(m)).unwrap_or(m)
    }
    /// the longest context without a stretch: fitting picks no more than this unless a longer one is asked for
    pub fn unstretched(&self) -> u32 {
        let m = self.max_context.unwrap_or(self.context);
        self.stretch.as_ref().map(|s| s.native.min(m)).unwrap_or(m)
    }
    /// the stretch to apply at `ctx` tokens (None at or below the native window), with the least whole factor that reaches
    /// `ctx` (at most the manifest's): a 2M context on a 1M model with a x10 stretch runs at x2, interpolating no more than needed
    pub fn stretch_at(&self, ctx: u64) -> Option<Stretch> {
        self.stretch.as_ref().filter(|s| ctx > s.native as u64).map(|s| {
            let need = (ctx as f64 / s.native as f64).ceil();
            Stretch { factor: s.factor.min(need), ..s.clone() }
        })
    }
}

/// `harness.ledger` in tablinum.json, e.g. {"mode": "auto", "k": 6, "k_doc": 12, "hops": 2}.
#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct LedgerSpec {
    pub mode: crate::ledger::Mode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_doc: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hops: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_chars: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supersede: Option<crate::ledger::Supersede>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail: Option<crate::ledger::Tail>,
    /// the evidence ledger ahead of the excerpts (default on)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Adapter {
    pub name: String,
    /// GGUF LoRA file in the repo
    pub file: String,
    pub bytes: u64,
    #[serde(default)]
    pub sha256: Option<String>,
    /// harness id the adapter was trained in, when it differs from the model's
    #[serde(default)]
    pub harness: Option<String>,
    #[serde(default = "one")]
    pub scale: f32,
    /// what the adapter is for (shown by --dry-run)
    #[serde(default)]
    pub description: String,
}

fn one() -> f32 {
    1.0
}

impl Default for EngramSpec {
    fn default() -> Self {
        EngramSpec {
            default_pack: default_pack(),
            packs: BTreeMap::new(),
            format: "sources".into(),
            k: 3,
            ncand: default_ncand(),
            nprobe: default_nprobe(),
            routing: None,
            granularity: None,
            loop_policy: None,
        }
    }
}

fn default_ctx() -> u32 {
    32768
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Quant {
    pub name: String,
    pub file: String,
    pub bytes: u64,
    #[serde(default)]
    pub sha256: Option<String>,
    /// false = only on request (--quant), e.g. BF16 when Q8_0 has the same KLD at half the size
    #[serde(default = "yes")]
    pub auto: bool,
    /// bytes of this file in the manifest's `host_tensors` (kept in system RAM on a GPU machine, so not counted against VRAM)
    #[serde(default, skip_serializing_if = "is_zero")]
    pub host_bytes: u64,
}

impl Quant {
    /// bytes that go to the GPU(s) when the manifest's host tensors stay in RAM
    pub fn gpu_bytes(&self) -> u64 {
        self.bytes.saturating_sub(self.host_bytes)
    }
}

fn yes() -> bool {
    true
}

fn is_zero(x: &u64) -> bool {
    *x == 0
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Mtp {
    pub file: String,
    pub bytes: u64,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default = "default_nmax")]
    pub n_max: u32,
}

fn default_nmax() -> u32 {
    2
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EngramSpec {
    /// pack from the terrabeam registry (lite / standard / full ...)
    #[serde(default = "default_pack")]
    pub default_pack: String,
    /// optional: this model's own table list per pack name (overrides the registry's list for that name)
    #[serde(default)]
    pub packs: BTreeMap<String, Pack>,
    /// injection layout the model was trained on ("tablinum") or generic source blocks ("sources")
    #[serde(default = "default_format")]
    pub format: String,
    #[serde(default = "default_k")]
    pub k: usize,
    #[serde(default = "default_ncand")]
    pub ncand: usize,
    #[serde(default = "default_nprobe")]
    pub nprobe: usize,
    #[serde(default)]
    pub routing: Option<RoutingSpec>,
    #[serde(default)]
    pub granularity: Option<String>,
    #[serde(default)]
    pub loop_policy: Option<String>,
}

fn default_pack() -> String {
    "lite".into()
}
fn default_format() -> String {
    "tablinum".into()
}
fn default_k() -> usize {
    3
}
fn default_ncand() -> usize {
    48
}
fn default_nprobe() -> usize {
    128
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Pack {
    pub tables: Vec<String>,
    #[serde(default)]
    pub bytes: u64,
}

impl Manifest {
    pub fn quant(&self, name: &str) -> Option<&Quant> {
        self.quants.iter().find(|q| q.name.eq_ignore_ascii_case(name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_schema_1_and_2() {
        let s1 = r#"{"schema":1,"name":"Moon-Beam-8B-A1B","llama_cpp":"b12078","quants":[{"name":"Q4_K_M","file":"a.gguf","bytes":123}]}"#;
        let m1: Manifest = serde_json::from_str(s1).unwrap();
        assert_eq!(m1.schema, 1);
        assert!(m1.loop_cfg.is_none() && m1.kv_means.is_none() && m1.kv_basis.is_none());

        let km: Manifest = serde_json::from_str(r#"{"schema":2,"name":"x","kv_means":{"file":"kv_means.bin","bytes":82080}}"#).unwrap();
        let km = km.kv_means.unwrap();
        assert_eq!((km.file.as_str(), km.bytes, km.which), ("kv_means.bin", 82080, None));
        let kb: Manifest = serde_json::from_str(r#"{"schema":2,"name":"x","kv_basis":{"file":"kv_basis.bin","bytes":2113600}}"#).unwrap();
        assert_eq!(kb.kv_basis.unwrap().file, "kv_basis.bin");
        let ka: Manifest = serde_json::from_str(r#"{"schema":2,"name":"x","kv_auto":["f16","tbq4_0","tbqg1_0:tbq1_0"]}"#).unwrap();
        assert_eq!(ka.kv_auto, ["f16", "tbq4_0", "tbqg1_0:tbq1_0"]);

        let s2 = r#"{
          "schema": 2,
          "name": "Moon-Beam-2-8B-A1B-Research-Preview",
          "stage": "research-preview",
          "loop": {"band":[12,20],"passes":2,"reenter":true,"reenter_dim":256,"per_pass_cache":true,"adaptive_exit":{"mode":"two_stage_engram","pass1_confidence_threshold":0.85}},
          "formats": {"gguf": {"repo":"tablinum/Moon-Beam-2-8B-A1B-GGUF-Research-Preview"}},
          "engram": {"default_pack":"lite","format":"tablinum_v2","routing":{"strategy":"hierarchical_centroid","top_tables":5,"centroids_per_table":8,"embed_dim":256},"granularity":"atom_then_expand","loop_policy":"pass1_draft_pass2_verify"}
        }"#;
        let m2: Manifest = serde_json::from_str(s2).unwrap();
        assert_eq!(m2.schema, 2);
        assert_eq!(m2.stage.as_deref(), Some("research-preview"));
        let lp = m2.loop_cfg.unwrap();
        assert_eq!(lp.band, [12, 20]);
        assert_eq!(lp.passes, 2);
        assert!(lp.reenter);
        assert_eq!(lp.adaptive_exit.unwrap().pass1_confidence_threshold, 0.85);
        let eg = m2.engram.unwrap();
        assert_eq!(eg.routing.unwrap().top_tables, 5);
        assert_eq!(eg.granularity.as_deref(), Some("atom_then_expand"));
    }
}
