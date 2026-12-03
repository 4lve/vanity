//! Single-thread throughput of the two ways to make a candidate key.

use super::{keygen_backend, walk, MatchTargets, BATCH};
use num_format::{Locale, ToFormattedString};
use std::time::Instant;

/// Seed-based: seed -> SHA-512 -> clamp -> scalar·B -> compress -> match.
fn seeds_per_second(targets: &MatchTargets, seconds: f64) -> f64 {
    let keygen = keygen_backend();
    let mut seeds = [[0u8; 32]; BATCH];
    for seed in seeds.iter_mut() {
        *seed = rand::random();
    }
    let mut used = [[0u8; 32]; BATCH];
    let mut pubkeys = [[0u8; 32]; BATCH];
    let mut keys = 0u64;
    let mut matches = 0u64;
    let start = Instant::now();
    while start.elapsed().as_secs_f64() < seconds {
        unsafe { keygen(&mut seeds, &mut used, &mut pubkeys) };
        for pubkey in &pubkeys {
            matches +=
                (targets.match_mask_active(pubkey, 1) != 0) as u64;
        }
        keys += BATCH as u64;
    }
    std::hint::black_box(matches);
    keys as f64 / start.elapsed().as_secs_f64()
}

pub fn bench(seconds: f64) {
    let fmt =
        |rate: f64| (rate as u64).to_formatted_string(&Locale::en);
    // Long enough that nothing matches: this measures the search.
    let prefix = MatchTargets::new(&[("vanityvanity", "")], false);
    let suffix = MatchTargets::new(&[("", "vanityvanity")], false);

    eprintln!("one thread, ~{seconds}s per line\n");
    let seeds = seeds_per_second(&prefix, seconds);
    println!(
        "seed grind  ({:<20}) {:>14} keys/s",
        super::backend_name(),
        fmt(seeds)
    );
    for (label, targets) in [("prefix", &prefix), ("suffix", &suffix)] {
        let sieve = targets.sieve(1);
        let ys = walk::bench(&sieve, seconds);
        let keys = ys * sieve.keys_per_y as f64;
        println!(
            "curve walk  ({:<20}) {:>14} keys/s  {label}  ({:.0}x)",
            walk::backend_name(),
            fmt(keys),
            keys / seeds
        );
    }

    #[cfg(all(feature = "gpu", not(feature = "opencl"), not(feature = "metal")))]
    {
        eprintln!("\none gpu (cuda), ~2s per line\n");
        let gpu_seed_rate = gpu_keypair_bench(&prefix);
        println!(
            "gpu seed    ({:<20}) {:>14} keys/s",
            "cuda comb",
            fmt(gpu_seed_rate)
        );
        for (label, targets) in [("prefix", &prefix), ("suffix", &suffix)] {
            let gpu_walk_rate = gpu_expanded_bench(targets);
            println!(
                "gpu walk    ({:<20}) {:>14} keys/s  {label}  ({:.1}x)",
                "cuda fe9+tc",
                fmt(gpu_walk_rate),
                gpu_walk_rate / gpu_seed_rate.max(1.0)
            );
        }
    }

    eprintln!(
        "\nthe walk computes one y per step; a suffix can match with \
         either sign of x, so each y counts as two keys"
    );
}

#[cfg(all(feature = "gpu", not(feature = "opencl"), not(feature = "metal")))]
fn gpu_keypair_bench(targets: &MatchTargets) -> f64 {
    let blob = targets.gpu_blob();
    let ctx = unsafe {
        crate::gpu_keypair_init(0, blob.as_ptr(), blob.len() as u64, false)
    };
    let seed: [u8; 32] = rand::random();
    let t0 = Instant::now();
    unsafe { crate::gpu_keypair_launch(ctx, seed.as_ptr()) };
    while unsafe { crate::gpu_keypair_query(ctx) } == 0 {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let mut out = [0u8; 40];
    unsafe { crate::gpu_keypair_read(ctx, out.as_mut_ptr()) };
    let elapsed = t0.elapsed().as_secs_f64();
    unsafe { crate::gpu_keypair_destroy(ctx) };
    let count = u64::from_le_bytes(out[32..40].try_into().unwrap());
    count as f64 / elapsed.max(1e-9)
}

#[cfg(all(feature = "gpu", not(feature = "opencl"), not(feature = "metal")))]
fn gpu_expanded_bench(targets: &MatchTargets) -> f64 {
    let blob = targets.gpu_expanded_blob();
    let sieve_blob = targets.sieve(1).gpu_blob();
    let ctx = unsafe {
        crate::gpu_expanded_init(0, blob.as_ptr(), blob.len() as u64, false)
    };
    unsafe {
        crate::gpu_expanded_set_sieve(
            ctx,
            sieve_blob.as_ptr(),
            sieve_blob.len() as u64,
            1,
        );
    }
    let seed: [u8; 32] = rand::random();
    let t0 = Instant::now();
    unsafe { crate::gpu_expanded_launch(ctx, seed.as_ptr()) };
    while unsafe { crate::gpu_expanded_query(ctx) } == 0 {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let mut out = [0u8; 48];
    unsafe { crate::gpu_expanded_read(ctx, out.as_mut_ptr()) };
    let elapsed = t0.elapsed().as_secs_f64();
    unsafe { crate::gpu_expanded_destroy(ctx) };
    let count = u64::from_le_bytes(out[40..48].try_into().unwrap());
    count as f64 / elapsed.max(1e-9)
}
