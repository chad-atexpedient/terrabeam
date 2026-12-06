//! Hardware detection: which llama.cpp build to fetch and how much memory a quant may use.

use std::process::Command;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Accel {
    /// NVIDIA with the highest CUDA version the driver supports (nvidia-smi header), e.g. (13, 0)
    Cuda { cuda: (u32, u32) },
    Metal,
    Vulkan,
    /// Qualcomm Adreno through llama.cpp's OpenCL backend (Snapdragon: Windows on ARM, Android, Linux with the KGSL driver)
    Adreno,
    Cpu,
}

#[derive(Clone, Debug)]
pub struct Hw {
    pub os: &'static str,
    pub arch: &'static str,
    pub accel: Accel,
    pub gpus: Vec<(String, u64)>, // (name, total VRAM MiB)
    pub ram_mib: u64,
    /// free VRAM per GPU in MiB when the driver reports it (other programs' use excluded); empty = unknown
    pub gpu_free_mib: Vec<u64>,
    /// RAM available to new programs (MemAvailable), MiB; 0 = unknown
    pub ram_avail_mib: u64,
}

impl Hw {
    pub fn vram_mib(&self) -> u64 {
        self.gpus.iter().map(|g| g.1).sum()
    }
    /// VRAM free now (falls back to the total when the driver does not say)
    pub fn vram_free_mib(&self) -> u64 {
        if self.gpu_free_mib.len() == self.gpus.len() && !self.gpus.is_empty() {
            self.gpu_free_mib.iter().sum()
        } else {
            self.vram_mib()
        }
    }
    /// the GPU shares system memory (Apple Silicon, DGX Spark GB10, Jetson, Snapdragon): the model, its host tensors and the
    /// KV cache all come out of one pool, so there is no separate RAM tier to move the cache to
    pub fn unified(&self) -> bool {
        self.gpus.iter().any(|g| g.0.ends_with("(unified)"))
    }
    pub fn describe(&self) -> String {
        let g: Vec<String> = self.gpus.iter().map(|(n, v)| format!("{n} {:.1} GB", *v as f64 / 1024.0)).collect();
        format!("{}-{} {:?}, {} RAM {:.0} GB", self.os, self.arch, self.accel, if g.is_empty() { "no GPU".into() } else { g.join(" + ") },
            self.ram_mib as f64 / 1024.0)
    }
}

fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let o = Command::new(cmd).args(args).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).into_owned())
}

pub fn detect() -> Hw {
    let os = std::env::consts::OS;
    let mut arch = std::env::consts::ARCH;
    let ram_mib = ram_mib();
    // Windows on ARM runs an x64 terrabeam under emulation: ask the machine, not the binary, so native arm64 builds are used
    let win = if os == "windows" { windows_info() } else { None };
    if let Some((true, _)) = win {
        arch = "aarch64";
    }
    if os == "macos" {
        // Apple Silicon: unified memory, Metal build; treat ~70% of RAM as usable by the GPU
        let accel = if arch == "aarch64" { Accel::Metal } else { Accel::Cpu };
        let gpus = if arch == "aarch64" { vec![("Apple GPU (unified)".into(), ram_mib * 7 / 10)] } else { vec![] };
        return Hw { os, arch, accel, gpus, ram_mib, gpu_free_mib: vec![], ram_avail_mib: 0 };
    }
    let ram_avail = ram_avail_mib();
    if let Some(q) = run("nvidia-smi", &["--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"]) {
        let rows: Vec<(String, u64, u64)> = parse_smi(&q, ram_mib, ram_avail);
        // only the GPUs llama.cpp will see (CUDA_VISIBLE_DEVICES as indices; nvidia-smi lists every GPU)
        let rows: Vec<(String, u64, u64)> = match visible_gpus() {
            Some(ix) => rows.into_iter().enumerate().filter(|(i, _)| ix.contains(i)).map(|(_, r)| r).collect(),
            None => rows,
        };
        let gpus: Vec<(String, u64)> = rows.iter().map(|r| (r.0.clone(), r.1)).collect();
        let gpu_free_mib: Vec<u64> = rows.iter().map(|r| r.2).collect();
        let cuda = run("nvidia-smi", &[])
            .and_then(|h| {
                let i = h.find("CUDA Version:")?;
                let v = h[i + 13..].split_whitespace().next()?.to_string();
                let (a, b) = v.split_once('.')?;
                Some((a.parse().ok()?, b.parse().ok()?))
            })
            .unwrap_or((12, 0));
        if !gpus.is_empty() {
            return Hw { os, arch, accel: Accel::Cuda { cuda }, gpus, ram_mib, gpu_free_mib, ram_avail_mib: ram_avail };
        }
    }
    // Jetson without nvidia-smi (JetPack 5 and older): the Tegra release file, the CUDA version from the toolkit
    if os == "linux" && std::path::Path::new("/etc/nv_tegra_release").exists() {
        let model = std::fs::read_to_string("/proc/device-tree/model").map(|s| s.trim_end_matches('\0').trim().to_string()).unwrap_or_else(|_| "NVIDIA Jetson".into());
        let cuda = std::fs::read_to_string("/usr/local/cuda/version.json").ok().and_then(|s| cuda_from_version_json(&s)).unwrap_or((12, 0));
        let (g, f) = unified_budget(ram_mib, ram_avail);
        return Hw { os, arch, accel: Accel::Cuda { cuda }, gpus: vec![(format!("{model} (unified)"), g)], ram_mib, gpu_free_mib: vec![f], ram_avail_mib: ram_avail };
    }
    // Snapdragon: Qualcomm's OpenCL driver for Adreno (Windows on ARM; Android; Linux with KGSL). Linux on the upstream msm
    // driver has no Qualcomm OpenCL: it takes the Vulkan path below (turnip)
    if arch == "aarch64" {
        let adreno = match os {
            "windows" => win.as_ref().and_then(|w| w.1.iter().find(|n| n.contains("Adreno")).cloned()),
            "android" => run("getprop", &["ro.soc.manufacturer"]).filter(|s| s.contains("QTI") || s.contains("Qualcomm")).map(|_| "Qualcomm Adreno".to_string()),
            "linux" => std::path::Path::new("/dev/kgsl-3d0").exists().then(|| "Qualcomm Adreno".to_string()),
            _ => None,
        };
        if let Some(n) = adreno {
            let (g, f) = unified_budget(ram_mib, ram_avail);
            return Hw { os, arch, accel: Accel::Adreno, gpus: vec![(format!("{n} (unified)"), g)], ram_mib, gpu_free_mib: vec![f], ram_avail_mib: ram_avail };
        }
    }
    // AMD / Intel GPU: the Vulkan build (needs a Vulkan loader; vulkaninfo tells whether one is present)
    if let Some(v) = run("vulkaninfo", &["--summary"]) {
        let names: Vec<String> = v
            .lines()
            .filter(|l| l.trim_start().starts_with("deviceName"))
            .filter_map(|l| l.split('=').nth(1).map(|s| s.trim().to_string()))
            .filter(|n| !n.to_lowercase().contains("llvmpipe"))
            .collect();
        if !names.is_empty() {
            // VRAM is not in the summary; llama.cpp fits layers itself, so the quant choice uses RAM only
            return Hw { os, arch, accel: Accel::Vulkan, gpus: names.into_iter().map(|n| (n, 0)).collect(), ram_mib, gpu_free_mib: vec![], ram_avail_mib: ram_avail };
        }
    }
    Hw { os, arch, accel: Accel::Cpu, gpus: vec![], ram_mib, gpu_free_mib: vec![], ram_avail_mib: ram_avail }
}

/// nvidia-smi `name, memory.total, memory.free` rows. Unified-memory GPUs (DGX Spark GB10, Jetson Thor / Orin) print `[N/A]`
/// for memory: they get a share of system memory, named "... (unified)".
fn parse_smi(q: &str, ram_mib: u64, ram_avail: u64) -> Vec<(String, u64, u64)> {
    q.lines()
        .filter_map(|l| {
            let (rest, f) = l.rsplit_once(',')?;
            let (n, m) = rest.rsplit_once(',')?;
            let n = n.trim().to_string();
            if n.is_empty() {
                return None;
            }
            match (m.trim().parse::<u64>(), f.trim().parse::<u64>()) {
                (Ok(m), Ok(f)) if m > 0 => Some((n, m, f)),
                _ => {
                    let (g, f) = unified_budget(ram_mib, ram_avail);
                    Some((format!("{n} (unified)"), g, f))
                }
            }
        })
        .collect()
}

/// What a GPU that shares system memory may use, MiB (total, free now): 85% of RAM, of the RAM available when known
fn unified_budget(ram_mib: u64, ram_avail: u64) -> (u64, u64) {
    (ram_mib * 85 / 100, if ram_avail > 0 { ram_avail * 85 / 100 } else { ram_mib * 85 / 100 })
}

/// `{"cuda": {"version": "12.6.68"}}` -> (12, 6)
fn cuda_from_version_json(s: &str) -> Option<(u32, u32)> {
    let v: serde_json::Value = serde_json::from_str(s).ok()?;
    let mut p = v["cuda"]["version"].as_str()?.split('.');
    Some((p.next()?.parse().ok()?, p.next()?.parse().ok()?))
}

/// Windows: (the processor is ARM64, the display adapters' names), one PowerShell call. Win32_Processor.Architecture is the
/// machine's (12 = ARM64), not the emulated process's.
fn windows_info() -> Option<(bool, Vec<String>)> {
    let o = run("powershell", &["-NoProfile", "-Command",
        "(Get-CimInstance Win32_Processor | Select-Object -First 1).Architecture; (Get-CimInstance Win32_VideoController).Name"])?;
    let mut l = o.lines().map(|x| x.trim()).filter(|x| !x.is_empty());
    let arm = l.next()? == "12";
    Some((arm, l.map(String::from).collect()))
}

/// CUDA_VISIBLE_DEVICES as GPU indices (None when unset or not plain indices, e.g. UUIDs)
pub(crate) fn visible_gpus() -> Option<Vec<usize>> {
    parse_visible(&std::env::var("CUDA_VISIBLE_DEVICES").ok()?)
}

fn parse_visible(v: &str) -> Option<Vec<usize>> {
    let v = v.trim();
    if v.is_empty() {
        return Some(vec![]);
    }
    v.split(',').map(|x| x.trim().parse::<usize>().ok()).collect()
}

/// MemAvailable on Linux (0 elsewhere: the total is used then)
fn ram_avail_mib() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()))
        .map(|k| k / 1024)
        .unwrap_or(0)
}

fn ram_mib() -> u64 {
    if let Ok(m) = std::fs::read_to_string("/proc/meminfo") {
        if let Some(l) = m.lines().find(|l| l.starts_with("MemTotal:")) {
            return l.split_whitespace().nth(1).and_then(|k| k.parse::<u64>().ok()).unwrap_or(0) / 1024;
        }
    }
    if let Some(b) = run("sysctl", &["-n", "hw.memsize"]) {
        return b.trim().parse::<u64>().unwrap_or(0) / (1024 * 1024);
    }
    if let Some(w) = run("powershell", &["-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"]) {
        return w.trim().parse::<u64>().unwrap_or(0) / (1024 * 1024);
    }
    16 * 1024
}

/// llama.cpp release asset sets for this machine, best first: the downloader takes the first set the release carries (each set
/// is the main archive, then a CUDA runtime bundle when one is needed). Names as of b13002.
pub fn llama_asset_prefs(hw: &Hw, tag: &str) -> Vec<Vec<String>> {
    let one = |n: String| vec![n];
    let cuda_linux = |v: &str, a: &str| vec![format!("llama-{tag}-bin-ubuntu-cuda-{v}-{a}.tar.gz"), format!("cudart-llama-{tag}-bin-ubuntu-cuda-{v}-{a}.tar.gz")];
    let cuda_win = |v: &str, a: &str| vec![format!("llama-{tag}-bin-win-cuda-{v}-{a}.zip"), format!("cudart-llama-bin-win-cuda-{v}-{a}.zip")];
    match (hw.os, hw.arch, &hw.accel) {
        // a 13.4+ driver: the 13.4 build, else 13.5 (newer releases ship 13.5 instead; a 13.x driver runs either by minor-version
        // compatibility), else 12.8; an older driver: 12.8 first
        ("linux", "x86_64", Accel::Cuda { cuda }) => {
            let cpu = one(format!("llama-{tag}-bin-ubuntu-x64.tar.gz"));
            match *cuda {
                c if c >= (13, 4) => vec![cuda_linux("13.4", "x64"), cuda_linux("13.5", "x64"), cuda_linux("12.8", "x64"), cpu],
                c if c >= (13, 0) => vec![cuda_linux("12.8", "x64"), cuda_linux("13.5", "x64"), cpu],
                _ => vec![cuda_linux("12.8", "x64"), cpu],
            }
        }
        // Linux ARM + NVIDIA (DGX Spark / Grace, Jetson Thor): CUDA 13 arm64 builds; Jetson Orin (CUDA 12) has no prebuilt
        // CUDA build: Vulkan, then the CPU
        ("linux", "aarch64", Accel::Cuda { cuda }) => {
            let mut v = vec![];
            if *cuda >= (13, 0) {
                v.push(cuda_linux("13.5", "arm64"));
                v.push(cuda_linux("13.4", "arm64"));
            }
            v.push(one(format!("llama-{tag}-bin-ubuntu-vulkan-arm64.tar.gz")));
            v.push(one(format!("llama-{tag}-bin-ubuntu-arm64.tar.gz")));
            v
        }
        ("linux", "aarch64", Accel::Adreno) => vec![one(format!("llama-{tag}-bin-linux-arm64-snapdragon.tar.gz")), one(format!("llama-{tag}-bin-ubuntu-arm64.tar.gz"))],
        ("linux", "x86_64", Accel::Vulkan) => vec![one(format!("llama-{tag}-bin-ubuntu-vulkan-x64.tar.gz")), one(format!("llama-{tag}-bin-ubuntu-x64.tar.gz"))],
        ("linux", "aarch64", Accel::Vulkan) => vec![one(format!("llama-{tag}-bin-ubuntu-vulkan-arm64.tar.gz")), one(format!("llama-{tag}-bin-ubuntu-arm64.tar.gz"))],
        ("linux", "aarch64", _) => vec![one(format!("llama-{tag}-bin-ubuntu-arm64.tar.gz"))],
        ("linux", _, _) => vec![one(format!("llama-{tag}-bin-ubuntu-x64.tar.gz"))],
        ("android", _, Accel::Adreno) => vec![one(format!("llama-{tag}-bin-android-arm64-snapdragon.tar.gz")), one(format!("llama-{tag}-bin-android-arm64.tar.gz"))],
        ("android", _, _) => vec![one(format!("llama-{tag}-bin-android-arm64.tar.gz"))],
        ("macos", "aarch64", _) => vec![one(format!("llama-{tag}-bin-macos-arm64.tar.gz"))],
        ("macos", _, _) => vec![one(format!("llama-{tag}-bin-macos-x64.tar.gz"))],
        ("windows", "x86_64", Accel::Cuda { cuda }) => {
            let v = if *cuda >= (13, 4) { "13.4" } else { "12.4" };
            let mut s = vec![cuda_win(v, "x64")];
            if *cuda >= (13, 0) {
                s.push(cuda_win("13.5", "x64"));
            }
            s.push(one(format!("llama-{tag}-bin-win-cpu-x64.zip")));
            s
        }
        ("windows", "x86_64", Accel::Vulkan) => vec![one(format!("llama-{tag}-bin-win-vulkan-x64.zip")), one(format!("llama-{tag}-bin-win-cpu-x64.zip"))],
        ("windows", "x86_64", _) => vec![one(format!("llama-{tag}-bin-win-cpu-x64.zip"))],
        // Windows on ARM: Snapdragon's Adreno (OpenCL), Vulkan or an NVIDIA GPU when present, else the arm64 CPU build; the x64
        // CPU build (emulated) only for releases without arm64 builds
        ("windows", _, accel) => {
            let mut s = match accel {
                Accel::Adreno => vec![one(format!("llama-{tag}-bin-win-opencl-adreno-arm64.zip"))],
                Accel::Vulkan => vec![one(format!("llama-{tag}-bin-win-vulkan-arm64.zip"))],
                Accel::Cuda { .. } => vec![cuda_win("13.5", "arm64"), one(format!("llama-{tag}-bin-win-vulkan-arm64.zip"))],
                _ => vec![],
            };
            s.push(one(format!("llama-{tag}-bin-win-cpu-arm64.zip")));
            s.push(one(format!("llama-{tag}-bin-win-cpu-x64.zip")));
            s
        }
        _ => vec![one(format!("llama-{tag}-bin-ubuntu-x64.tar.gz"))],
    }
}

/// The first preference: this machine's build (see [`llama_asset_prefs`]).
pub fn llama_assets(hw: &Hw, tag: &str) -> Vec<String> {
    llama_asset_prefs(hw, tag).swap_remove(0)
}

/// The other preferences, in order, for releases that do not carry this machine's exact build (e.g. a fork with fewer
/// targets): other CUDA versions, the Vulkan build, then the plain CPU build.
pub fn llama_asset_fallbacks(hw: &Hw, tag: &str) -> Vec<Vec<String>> {
    llama_asset_prefs(hw, tag).into_iter().skip(1).collect()
}

/// The kind of disk a file is on: how fast weights stream from it when a model is larger than RAM (`--ssd`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Disk {
    /// persistent memory (Optane DIMMs): near-RAM reads
    Pmem,
    Nvme,
    Ssd,
    /// a spinning disk: far too slow to stream weights from
    Hdd,
    Unknown,
}

impl Disk {
    pub fn name(&self) -> &'static str {
        match self {
            Disk::Pmem => "persistent memory",
            Disk::Nvme => "NVMe SSD",
            Disk::Ssd => "SSD",
            Disk::Hdd => "hard disk",
            Disk::Unknown => "disk",
        }
    }
}

/// The disk under `path` and its device name. Linux: the mount's source device, through device-mapper / RAID layers to the
/// drives (the slowest one counts); macOS: the internal SSD; elsewhere unknown.
pub fn disk_of(path: &std::path::Path) -> (Disk, String) {
    if cfg!(target_os = "macos") {
        return (Disk::Ssd, String::new());
    }
    let p = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mi = std::fs::read_to_string("/proc/self/mountinfo").unwrap_or_default();
    let Some(src) = mount_source(&mi, &p) else { return (Disk::Unknown, String::new()) };
    let dev = std::fs::canonicalize(&src).unwrap_or_else(|_| std::path::PathBuf::from(&src));
    let name = dev.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    (classify_block(std::path::Path::new("/sys/class/block"), &name, 0), src)
}

/// The source device of the longest mount point that holds `p` (/proc/self/mountinfo: field 5 is the mount point, the
/// source follows the " - fstype" separator; spaces are written \040).
fn mount_source(mountinfo: &str, p: &std::path::Path) -> Option<String> {
    let mut best: Option<(usize, String)> = None;
    for l in mountinfo.lines() {
        let f: Vec<&str> = l.split(' ').collect();
        let (Some(mp), Some(sep)) = (f.get(4), f.iter().position(|x| *x == "-")) else { continue };
        let Some(src) = f.get(sep + 2) else { continue };
        let mp = mp.replace("\\040", " ");
        if p.starts_with(&mp) && best.as_ref().is_none_or(|b| mp.len() >= b.0) {
            best = Some((mp.len(), src.to_string()));
        }
    }
    best.map(|b| b.1).filter(|s| s.starts_with("/dev/"))
}

/// A block device's kind from sysfs (`root` = /sys/class/block): a partition counts as its disk; a device-mapper or RAID
/// device as the slowest of the devices under it.
fn classify_block(root: &std::path::Path, name: &str, depth: u32) -> Disk {
    let sys = root.join(name);
    let slaves: Vec<String> = std::fs::read_dir(sys.join("slaves")).into_iter().flatten().flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect();
    if !slaves.is_empty() && depth < 6 {
        let rank = |d: Disk| match d { Disk::Hdd => 0, Disk::Unknown => 1, Disk::Ssd => 2, Disk::Nvme => 3, Disk::Pmem => 4 };
        return slaves.iter().map(|s| classify_block(root, s, depth + 1)).min_by_key(|d| rank(*d)).unwrap_or(Disk::Unknown);
    }
    if name.starts_with("pmem") {
        return Disk::Pmem;
    }
    if name.starts_with("nvme") {
        return Disk::Nvme;
    }
    // a partition's queue is its disk's: sysfs puts the partition directory inside the disk's
    let queue = if sys.join("partition").exists() {
        std::fs::canonicalize(&sys).ok().and_then(|p| p.parent().map(|x| x.join("queue")))
    } else {
        Some(sys.join("queue"))
    };
    match queue.and_then(|q| std::fs::read_to_string(q.join("rotational")).ok()).as_deref().map(str::trim) {
        Some("1") => Disk::Hdd,
        Some("0") => Disk::Ssd,
        _ => Disk::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hw(os: &'static str, arch: &'static str, accel: Accel) -> Hw {
        Hw { os, arch, accel, gpus: vec![], ram_mib: 65536, gpu_free_mib: vec![], ram_avail_mib: 0 }
    }

    #[test]
    fn cuda_fallbacks_try_13_5_then_12_8() {
        let h = Hw { os: "linux", arch: "x86_64", accel: Accel::Cuda { cuda: (13, 4) }, gpus: vec![], ram_mib: 0, gpu_free_mib: vec![], ram_avail_mib: 0 };
        let fb = llama_asset_fallbacks(&h, "b13002");
        assert_eq!(fb[0][0], "llama-b13002-bin-ubuntu-cuda-13.5-x64.tar.gz");
        assert_eq!(fb[1][0], "llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz");
        let old = Hw { accel: Accel::Cuda { cuda: (12, 8) }, ..h };
        assert_eq!(llama_assets(&old, "b13002")[0], "llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz");
        assert_eq!(llama_asset_fallbacks(&old, "b13002"), vec![vec!["llama-b13002-bin-ubuntu-x64.tar.gz".to_string()]], "no repeat of the primary");
    }

    /// llama.cpp b13002's release assets (s390x, HIP, SYCL, the UI and the xcframework left out)
    const B13002: &str = "cudart-llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz cudart-llama-b13002-bin-ubuntu-cuda-13.5-arm64.tar.gz \
        cudart-llama-b13002-bin-ubuntu-cuda-13.5-x64.tar.gz cudart-llama-bin-win-cuda-12.4-x64.zip cudart-llama-bin-win-cuda-13.5-arm64.zip \
        cudart-llama-bin-win-cuda-13.5-x64.zip llama-b13002-bin-android-arm64-snapdragon.tar.gz llama-b13002-bin-android-arm64.tar.gz \
        llama-b13002-bin-linux-arm64-snapdragon.tar.gz llama-b13002-bin-macos-arm64.tar.gz llama-b13002-bin-macos-x64.tar.gz \
        llama-b13002-bin-ubuntu-arm64.tar.gz llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz llama-b13002-bin-ubuntu-cuda-13.5-arm64.tar.gz \
        llama-b13002-bin-ubuntu-cuda-13.5-x64.tar.gz llama-b13002-bin-ubuntu-vulkan-arm64.tar.gz llama-b13002-bin-ubuntu-vulkan-x64.tar.gz \
        llama-b13002-bin-ubuntu-x64.tar.gz llama-b13002-bin-win-cpu-arm64.zip llama-b13002-bin-win-cpu-x64.zip llama-b13002-bin-win-cuda-12.4-x64.zip \
        llama-b13002-bin-win-cuda-13.5-arm64.zip llama-b13002-bin-win-cuda-13.5-x64.zip llama-b13002-bin-win-opencl-adreno-arm64.zip \
        llama-b13002-bin-win-vulkan-arm64.zip llama-b13002-bin-win-vulkan-x64.zip";

    /// what the downloader takes from b13002: the first preference whose files are all in the release
    fn taken(h: &Hw) -> Vec<String> {
        let have: Vec<&str> = B13002.split_whitespace().collect();
        llama_asset_prefs(h, "b13002").into_iter().find(|s| s.iter().all(|a| have.contains(&a.as_str()))).expect("no build in b13002")
    }

    #[test]
    fn every_machine_class_gets_a_native_build_from_b13002() {
        let c = |os, arch, accel| taken(&hw(os, arch, accel))[0].trim_start_matches("llama-b13002-bin-").to_string();
        let cuda = |v| Accel::Cuda { cuda: v };
        let cases = [
            // x64
            (c("linux", "x86_64", cuda((13, 0))), "ubuntu-cuda-12.8-x64.tar.gz"),
            (c("linux", "x86_64", cuda((13, 5))), "ubuntu-cuda-13.5-x64.tar.gz"),
            (c("windows", "x86_64", cuda((13, 5))), "win-cuda-13.5-x64.zip"),
            (c("windows", "x86_64", cuda((12, 6))), "win-cuda-12.4-x64.zip"),
            // Linux ARM: DGX Spark / Grace / Thor (CUDA 13), Jetson Orin (CUDA 12: Vulkan), Snapdragon with KGSL, other GPUs, CPU
            (c("linux", "aarch64", cuda((13, 0))), "ubuntu-cuda-13.5-arm64.tar.gz"),
            (c("linux", "aarch64", cuda((12, 6))), "ubuntu-vulkan-arm64.tar.gz"),
            (c("linux", "aarch64", Accel::Adreno), "linux-arm64-snapdragon.tar.gz"),
            (c("linux", "aarch64", Accel::Vulkan), "ubuntu-vulkan-arm64.tar.gz"),
            (c("linux", "aarch64", Accel::Cpu), "ubuntu-arm64.tar.gz"),
            // Android (Termux)
            (c("android", "aarch64", Accel::Adreno), "android-arm64-snapdragon.tar.gz"),
            (c("android", "aarch64", Accel::Cpu), "android-arm64.tar.gz"),
            // Windows on ARM
            (c("windows", "aarch64", Accel::Adreno), "win-opencl-adreno-arm64.zip"),
            (c("windows", "aarch64", Accel::Vulkan), "win-vulkan-arm64.zip"),
            (c("windows", "aarch64", cuda((13, 5))), "win-cuda-13.5-arm64.zip"),
            (c("windows", "aarch64", Accel::Cpu), "win-cpu-arm64.zip"),
            // Apple
            (c("macos", "aarch64", Accel::Metal), "macos-arm64.tar.gz"),
            (c("macos", "x86_64", Accel::Cpu), "macos-x64.tar.gz"),
        ];
        for (got, want) in cases {
            assert_eq!(got, want);
        }
        // CUDA builds bring their runtime
        assert_eq!(taken(&hw("windows", "aarch64", cuda((13, 5))))[1], "cudart-llama-bin-win-cuda-13.5-arm64.zip");
        assert_eq!(taken(&hw("linux", "aarch64", cuda((13, 0))))[1], "cudart-llama-b13002-bin-ubuntu-cuda-13.5-arm64.tar.gz");
    }

    #[test]
    fn finds_the_disk_under_a_path() {
        let mi = "22 1 0:21 / / rw - btrfs /dev/nvme0n1p2 rw\n\
                  40 22 253:0 / /mnt/optane rw - xfs /dev/mapper/optane rw\n\
                  41 22 8:2 /@offload /mnt/hdd rw - btrfs /dev/sda2 rw\n\
                  42 22 0:50 / /mnt/my\\040disk rw - ext4 /dev/sdb1 rw\n\
                  43 22 0:51 / /tmp rw - tmpfs tmpfs rw\n";
        let src = |p: &str| mount_source(mi, std::path::Path::new(p));
        assert_eq!(src("/mnt/optane/moonbeam3/gguf/x.gguf").as_deref(), Some("/dev/mapper/optane"));
        assert_eq!(src("/mnt/hdd/x").as_deref(), Some("/dev/sda2"));
        assert_eq!(src("/home/chad/x").as_deref(), Some("/dev/nvme0n1p2"));
        assert_eq!(src("/mnt/my disk/m.gguf").as_deref(), Some("/dev/sdb1"));
        assert_eq!(src("/tmp/x"), None, "not a block device");
        // sysfs: dm-0 over three pmem devices, sda (rotational) with a partition, an SSD, a dm over an SSD and an HDD
        let r = std::env::temp_dir().join(format!("tb-sysfs-{}", std::process::id()));
        let mk = |p: &str, rot: Option<&str>| {
            std::fs::create_dir_all(r.join(p)).unwrap();
            if let Some(x) = rot {
                std::fs::create_dir_all(r.join(p).join("queue")).unwrap();
                std::fs::write(r.join(p).join("queue/rotational"), x).unwrap();
            }
        };
        for d in ["dm-0/slaves/pmem0", "dm-0/slaves/pmem1", "dm-1/slaves/sdc", "dm-1/slaves/sda"] {
            std::fs::create_dir_all(r.join(d)).unwrap();
        }
        mk("pmem0", None);
        mk("sda", Some("1\n"));
        mk("sda/sda2", None);
        std::fs::write(r.join("sda/sda2/partition"), "2").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(r.join("sda/sda2"), r.join("sda2")).unwrap();
        mk("sdc", Some("0\n"));
        assert_eq!(classify_block(&r, "dm-0", 0), Disk::Pmem);
        assert_eq!(classify_block(&r, "nvme0n1p2", 0), Disk::Nvme);
        #[cfg(unix)]
        assert_eq!(classify_block(&r, "sda2", 0), Disk::Hdd);
        assert_eq!(classify_block(&r, "sdc", 0), Disk::Ssd);
        assert_eq!(classify_block(&r, "dm-1", 0), Disk::Hdd, "the slowest drive counts");
        assert_eq!(classify_block(&r, "zz", 0), Disk::Unknown);
        std::fs::remove_dir_all(&r).ok();
    }

    /// this machine's disks (cargo test -- --ignored --nocapture disks_here)
    #[test]
    #[ignore]
    fn disks_here() {
        for p in ["/", "/home", "/mnt/optane", "/mnt/hdd", "/tmp"] {
            eprintln!("{p}: {:?}", disk_of(std::path::Path::new(p)));
        }
    }

    #[test]
    fn unified_memory_gpus_are_seen() {
        // DGX Spark: nvidia-smi prints [N/A] for memory; a discrete card next to it keeps its own numbers
        let rows = parse_smi("NVIDIA GB10, [N/A], [N/A]\nNVIDIA RTX A2000 12GB, 12282, 11900\n", 131072, 120000);
        assert_eq!(rows[0], ("NVIDIA GB10 (unified)".to_string(), 131072 * 85 / 100, 120000 * 85 / 100));
        assert_eq!(rows[1], ("NVIDIA RTX A2000 12GB".to_string(), 12282, 11900));
        let h = Hw { os: "linux", arch: "aarch64", accel: Accel::Cuda { cuda: (13, 0) }, gpus: vec![(rows[0].0.clone(), rows[0].1)], ram_mib: 131072,
            gpu_free_mib: vec![rows[0].2], ram_avail_mib: 120000 };
        assert!(h.unified() && !hw("linux", "x86_64", Accel::Cpu).unified());
        assert_eq!(cuda_from_version_json(r#"{"cuda": {"name": "CUDA SDK", "version": "12.6.68"}}"#), Some((12, 6)));
    }

    #[test]
    fn visible_devices_are_indices() {
        assert_eq!(parse_visible("0"), Some(vec![0]));
        assert_eq!(parse_visible("1, 3"), Some(vec![1, 3]));
        assert_eq!(parse_visible(""), Some(vec![]));
        assert_eq!(parse_visible("GPU-5c1e"), None, "UUIDs: keep every GPU");
    }

    #[test]
    fn picks_the_matching_release_assets() {
        let t = "b12078";
        assert_eq!(llama_assets(&hw("linux", "x86_64", Accel::Cuda { cuda: (13, 0) }), t)[0], "llama-b12078-bin-ubuntu-cuda-12.8-x64.tar.gz");
        assert_eq!(llama_assets(&hw("linux", "x86_64", Accel::Cuda { cuda: (13, 4) }), t)[1], "cudart-llama-b12078-bin-ubuntu-cuda-13.4-x64.tar.gz");
        assert_eq!(llama_assets(&hw("macos", "aarch64", Accel::Metal), t), vec!["llama-b12078-bin-macos-arm64.tar.gz"]);
        assert_eq!(llama_assets(&hw("windows", "x86_64", Accel::Cuda { cuda: (12, 6) }), t)[1], "cudart-llama-bin-win-cuda-12.4-x64.zip");
        assert_eq!(llama_assets(&hw("linux", "x86_64", Accel::Cpu), t), vec!["llama-b12078-bin-ubuntu-x64.tar.gz"]);
    }

    #[test]
    fn falls_back_to_cuda_12_8_then_cpu() {
        let t = "mbloop-b1";
        let fb = llama_asset_fallbacks(&hw("linux", "x86_64", Accel::Cuda { cuda: (13, 5) }), t);
        assert_eq!(fb[0][0], "llama-mbloop-b1-bin-ubuntu-cuda-13.5-x64.tar.gz");
        assert_eq!(fb[1][0], "llama-mbloop-b1-bin-ubuntu-cuda-12.8-x64.tar.gz");
        assert_eq!(fb[2], vec!["llama-mbloop-b1-bin-ubuntu-x64.tar.gz"]);
        assert_eq!(llama_asset_fallbacks(&hw("windows", "x86_64", Accel::Vulkan), t), vec![vec!["llama-mbloop-b1-bin-win-cpu-x64.zip".to_string()]]);
        assert!(llama_asset_fallbacks(&hw("macos", "aarch64", Accel::Metal), t).is_empty());
    }
}
