//! Topology-aware Rayon thread pool optimized for AMD Ryzen 9 7950X3D (Zen 4, dual-CCD).
//!
//! Architecture target:
//! - CCD0 (3D V-Cache): 8 physical cores / 16 threads sharing 96 MB L3 cache.
//!   Ideal for real-time rendering (`render_online_low` + `reconstruct_frame`), keeping BVH,
//!   G-buffers, neural weights, and `RuntimeHistory` hot in L3 with zero cross-CCD Infinity Fabric hops.
//! - CCD1 (Frequency): 8 physical cores / 16 threads sharing 32 MB L3 cache.
//!   Used together with CCD0 in `AllCores` mode for offline dataset export (`dcnrt_export`).
//!
//! Controlled at runtime via `DCNRT_THREAD_MODE`:
//! - `vcache` (default): pin workers to the largest-L3 CCD (CCD0 on 7950X3D), physical cores first.
//! - `vcache-smt`: pin workers to all logical CPUs on the largest-L3 CCD (16 threads on 7950X3D).
//! - `all`: use all online CPUs (offline throughput / `dcnrt_export`).
//! - `single`: 1 worker thread (determinism / baseline benchmarking).
//!
//! On single-CCD or non-Linux systems, falls back cleanly to all online logical CPUs.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ThreadMode {
    VCachePhysical,
    VCacheSmt,
    AllCores,
    Single,
}

impl ThreadMode {
    pub fn from_env(default_mode: ThreadMode) -> Self {
        match std::env::var("DCNRT_THREAD_MODE")
            .ok()
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("vcache") | Some("ccd0") => Self::VCachePhysical,
            Some("vcache-smt") | Some("ccd0-smt") => Self::VCacheSmt,
            Some("all") | Some("throughput") => Self::AllCores,
            Some("single") | Some("1") => Self::Single,
            _ => default_mode,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CcdGroup {
    pub l3_size_kb: usize,
    pub logical_cpus: Vec<usize>,
    pub physical_first_cpus: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct TopologyReport {
    pub mode: ThreadMode,
    pub num_ccds: usize,
    pub selected_l3_kb: usize,
    pub selected_cpus: Vec<usize>,
    pub affinity_applied: bool,
}

impl TopologyReport {
    pub fn summary(&self) -> String {
        let mode_str = match self.mode {
            ThreadMode::VCachePhysical => "vcache(phys)",
            ThreadMode::VCacheSmt => "vcache(smt)",
            ThreadMode::AllCores => "all",
            ThreadMode::Single => "single",
        };
        format!(
            "mode={} | ccds={} | selected_threads={} | l3={}MB | pinned={}",
            mode_str,
            self.num_ccds,
            self.selected_cpus.len(),
            self.selected_l3_kb / 1024,
            self.affinity_applied
        )
    }
}

/// Parses Linux cpulist strings like `"0-7,16-23"` into sorted CPU IDs.
fn parse_cpu_list(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in s.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.parse::<usize>(), b.parse::<usize>()) {
                for id in lo..=hi {
                    out.push(id);
                }
            }
        } else if let Ok(id) = p.parse::<usize>() {
            out.push(id);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn parse_cache_size_kb(s: &str) -> usize {
    let t = s.trim();
    if let Some(m) = t.strip_suffix('M').or_else(|| t.strip_suffix('m')) {
        m.trim().parse::<usize>().unwrap_or(0) * 1024
    } else if let Some(k) = t.strip_suffix('K').or_else(|| t.strip_suffix('k')) {
        k.trim().parse::<usize>().unwrap_or(0)
    } else {
        t.parse::<usize>().unwrap_or(0) / 1024
    }
}

/// Discovers L3 cache groups (CCDs) from Linux sysfs without external dependencies.
pub fn discover_ccds() -> Vec<CcdGroup> {
    let base = Path::new("/sys/devices/system/cpu");
    if !base.exists() {
        return Vec::new();
    }

    // Key by canonical shared_cpu_list string so each CCD appears once.
    let mut groups: BTreeMap<String, CcdGroup> = BTreeMap::new();
    let entries = match fs::read_dir(base) {
        Ok(e) => e,
        Err(_) => return Vec::new(),
    };

    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if !name_str.starts_with("cpu") {
            continue;
        }
        let cpu_id: usize = match name_str[3..].parse() {
            Ok(id) => id,
            Err(_) => continue,
        };
        let cache_dir = entry.path().join("cache");
        let c_entries = match fs::read_dir(cache_dir) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for ce in c_entries.flatten() {
            let p = ce.path();
            let level = fs::read_to_string(p.join("level")).unwrap_or_default();
            if level.trim() != "3" {
                continue;
            }
            let shared = fs::read_to_string(p.join("shared_cpu_list")).unwrap_or_default();
            let key = shared.trim().to_string();
            if key.is_empty() {
                continue;
            }
            let l3_kb = parse_cache_size_kb(&fs::read_to_string(p.join("size")).unwrap_or_default());
            let grp = groups.entry(key.clone()).or_insert_with(|| CcdGroup {
                l3_size_kb: l3_kb,
                logical_cpus: parse_cpu_list(&key),
                physical_first_cpus: Vec::new(),
            });
            if l3_kb > grp.l3_size_kb {
                grp.l3_size_kb = l3_kb;
            }
            // Record the lowest logical CPU per physical core (thread_siblings_list).
            let sibs = fs::read_to_string(entry.path().join("topology/thread_siblings_list"))
                .unwrap_or_default();
            let sib_ids = parse_cpu_list(&sibs);
            let rep = sib_ids.first().copied().unwrap_or(cpu_id);
            if rep == cpu_id && !grp.physical_first_cpus.contains(&cpu_id) {
                grp.physical_first_cpus.push(cpu_id);
            }
        }
    }

    let mut out: Vec<CcdGroup> = groups.into_values().collect();
    for g in &mut out {
        g.physical_first_cpus.sort_unstable();
        if g.physical_first_cpus.is_empty() {
            g.physical_first_cpus = g.logical_cpus.clone();
        }
    }
    // Sort largest L3 cache first (places 7950X3D 96 MB V-Cache CCD0 at index 0).
    out.sort_by(|a, b| b.l3_size_kb.cmp(&a.l3_size_kb).then_with(|| a.logical_cpus.cmp(&b.logical_cpus)));
    out
}

#[cfg(target_os = "linux")]
fn set_current_thread_affinity(cpu_id: usize) -> bool {
    // Raw Linux `sched_setaffinity(0, sizeof(cpu_set_t), &mask)` — zero extra crate dependencies.
    #[repr(C)]
    struct CpuSet {
        bits: [u64; 16], // up to 1024 logical CPUs
    }
    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const CpuSet) -> i32;
    }
    if cpu_id >= 1024 {
        return false;
    }
    let mut set = CpuSet { bits: [0u64; 16] };
    set.bits[cpu_id / 64] |= 1u64 << (cpu_id % 64);
    unsafe { sched_setaffinity(0, core::mem::size_of::<CpuSet>(), &set) == 0 }
}

#[cfg(not(target_os = "linux"))]
fn set_current_thread_affinity(_cpu_id: usize) -> bool {
    false
}

/// Configures the global Rayon pool once according to detected CCD/L3 topology and `DCNRT_THREAD_MODE`.
/// Respects explicit `RAYON_NUM_THREADS` when set by the user for benchmarking.
pub fn init_rayon_pool(default_mode: ThreadMode) -> TopologyReport {
    let mode = ThreadMode::from_env(default_mode);
    let ccds = discover_ccds();
    let num_ccds = ccds.len();
    let total_online = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let (selected_cpus, selected_l3_kb) = if matches!(mode, ThreadMode::Single) {
        let first = ccds
            .first()
            .and_then(|c| c.physical_first_cpus.first().copied())
            .unwrap_or(0);
        let l3 = ccds.first().map(|c| c.l3_size_kb).unwrap_or(0);
        (vec![first], l3)
    } else if let Some(vcache_ccd) = ccds.first() {
        match mode {
            ThreadMode::VCachePhysical => (vcache_ccd.physical_first_cpus.clone(), vcache_ccd.l3_size_kb),
            ThreadMode::VCacheSmt => (vcache_ccd.logical_cpus.clone(), vcache_ccd.l3_size_kb),
            ThreadMode::AllCores => {
                let mut all = Vec::new();
                let mut l3_sum = 0;
                for c in &ccds {
                    all.extend_from_slice(&c.logical_cpus);
                    l3_sum += c.l3_size_kb;
                }
                all.sort_unstable();
                all.dedup();
                (all, l3_sum)
            }
            ThreadMode::Single => unreachable!(),
        }
    } else {
        ((0..total_online).collect(), 0)
    };

    // Do not override explicit RAYON_NUM_THREADS (preserves 1-core vs N-core benchmark overrides).
    let explicit_env = std::env::var("RAYON_NUM_THREADS").is_ok();
    let mut affinity_applied = false;
    if !explicit_env && !selected_cpus.is_empty() {
        let pin_list = selected_cpus.clone();
        let should_pin = num_ccds > 1 || matches!(mode, ThreadMode::Single);
        if should_pin {
            affinity_applied = true;
        }
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(selected_cpus.len())
            .start_handler(move |idx| {
                if should_pin {
                    if let Some(&cpu_id) = pin_list.get(idx) {
                        let _ = set_current_thread_affinity(cpu_id);
                    }
                }
            })
            .build_global();
    }

    TopologyReport {
        mode,
        num_ccds,
        selected_l3_kb,
        selected_cpus,
        affinity_applied,
    }
}
