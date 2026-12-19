//! V1 of `direct-dct-tracking/docs/design/vo-design.md`: `CCOUNT` cost of every kernel of the
//! recommended hybrid H, on synthetic 160 x 120 planes, in naive and tuned variants.
//!
//! ```mermaid
//! flowchart LR
//!     G[synthetic key and current luma] --> S[sinks: green, 2x2, DMA words]
//!     G --> B[band-pass L0, pyramid L1 L2, census]
//!     B --> M[SAD / census search, 64 patches]
//!     B --> L[pooled LK step]
//!     G --> P[32x32 phase correlation]
//!     R[floor points] --> H[2-point RANSAC]
//! ```
//!
//! The current frame is the keyframe moved by [`SHIFT`] with bilinear sampling, and both
//! carry the same saturated 6 x 6 highlight. Output lines:
//! `V1,<item>,<cold>,<median>,<min>,<units>,<cycles per unit>,<check>`.

#[path = "v1/estimation.rs"]
mod estimation;
#[path = "v1/matching.rs"]
mod matching;
#[path = "v1/phase.rs"]
mod phase;
#[path = "v1/planes.rs"]
mod planes;

use core::fmt::Display;
use core::hint::black_box;

use esp_println::println;
use firmware::bench::{Stats, measure};

use estimation::{PATCHES, POINTS, Patch};
use matching::{POSITIONS, Vector};
use phase::{AREA, Complex, N};
use planes::{H, W};

/// Pixels of level 0.
const AREA0: usize = W * H;

/// Pixels of level 1.
const AREA1: usize = AREA0 / 4;

/// Pixels of level 2.
const AREA2: usize = AREA0 / 16;

/// True motion of the current frame against the keyframe, in pixels: the bilinear weights
/// below give 3 - 179/256 and 2 - 102/256.
const SHIFT: (f32, f32) = (2.300_781, 1.601_563);

/// Memory of the sink kernels.
#[derive(Clone, Copy)]
pub struct Sink {
    /// Raw Bayer or Y8 QVGA input, as words so that the SWAR kernels load 32 bits.
    raw: [u32; AREA0],
    /// The 160 x 120 output.
    out: [u8; AREA0],
    /// Two QVGA rows of I2S DMA words.
    words: [u32; 4 * W],
}

/// Memory of the plane and matching kernels.
#[derive(Clone, Copy)]
pub struct Track {
    /// Keyframe luma.
    key_l: [u8; AREA0],
    /// Current luma.
    cur_l: [u8; AREA0],
    /// Keyframe band-pass.
    key_b: [u8; AREA0],
    /// Current band-pass.
    cur_b: [u8; AREA0],
    /// Keyframe census.
    key_c: [u8; AREA0],
    /// Current census.
    cur_c: [u8; AREA0],
    /// Level 1 luma.
    l1: [u8; AREA1],
    /// Level 1 band-pass.
    b1: [u8; AREA1],
    /// Level 2 luma.
    l2: [u8; AREA2],
    /// Level 2 band-pass.
    b2: [u8; AREA2],
}

/// Memory of the refinement kernel.
#[derive(Clone, Copy)]
pub struct Refine {
    /// Keyframe luma.
    key_l: [u8; AREA0],
    /// Current luma.
    cur_l: [u8; AREA0],
    /// Keyframe band-pass.
    key_b: [u8; AREA0],
    /// Current band-pass.
    cur_b: [u8; AREA0],
    /// Keyframe patches.
    patches: [Patch; PATCHES],
}

/// Memory of the phase correlation.
#[derive(Clone, Copy)]
pub struct Phase {
    /// Keyframe luma.
    key_l: [u8; AREA0],
    /// Current luma.
    cur_l: [u8; AREA0],
    /// First complex plane.
    x: Complex,
    /// Second complex plane.
    y: Complex,
}

/// Runs every V1 item. `memory` is the bench memory; V1 reinterprets it per group.
pub fn run(memory: &mut crate::Memory) {
    let overhead = measure(|| ()).median;
    println!("V1,item,cold,median,min,units,cycles_per_unit,check");
    report("ccount_overhead", stats_of(|| ()), 1, overhead, "");
    // SAFETY: every field of every variant is a plain array of integers or floats, valid
    // for any bit pattern; one variant is in use at a time.
    sinks(unsafe { &mut memory.sink }, overhead);
    // SAFETY: as above.
    track(unsafe { &mut memory.track }, overhead);
    // SAFETY: as above.
    refine(unsafe { &mut memory.refine }, overhead);
    // SAFETY: as above.
    correlate(unsafe { &mut memory.phase }, overhead);
    ransac(overhead);
    mac(overhead);
}

/// Measures `f` with the M1 protocol.
fn stats_of<R>(f: impl FnMut() -> R) -> Stats {
    measure(f)
}

/// Prints one result line. The cycles per unit subtract the `CCOUNT` overhead from the
/// median.
fn report(item: &str, stats: Stats, units: u32, overhead: u32, check: impl Display) {
    let net = u64::from(stats.median.saturating_sub(overhead));
    let hundredths = net * 100 / u64::from(units.max(1));
    println!(
        "V1,{item},{},{},{},{units},{}.{:02},{check}",
        stats.cold,
        stats.median,
        stats.min,
        hundredths / 100,
        hundredths % 100
    );
}

/// The sinks of core 0, per output pixel.
#[inline(never)]
fn sinks(m: &mut Sink, overhead: u32) {
    fill_words(&mut m.raw, &mut m.words);
    let units = u32::try_from(AREA0).expect("19200 fits u32");
    let raw = &m.raw;
    let out = &mut m.out;

    let s = stats_of(|| planes::green_naive(black_box(bytes(raw)), out));
    report("sink_green_naive", s, units, overhead, fnv1a(out));
    let s = stats_of(|| planes::green_swar(black_box(raw), out));
    report("sink_green_swar", s, units, overhead, fnv1a(out));
    let s = stats_of(|| planes::avg_naive(black_box(bytes(raw)), out));
    report("sink_avg2x2_naive", s, units, overhead, fnv1a(out));
    let s = stats_of(|| planes::avg_swar(black_box(raw), out));
    report("sink_avg2x2_swar", s, units, overhead, fnv1a(out));
    let words = &m.words;
    let s = stats_of(|| planes::avg_dma_words(black_box(words), out));
    report("sink_avg2x2_dma_words", s, units, overhead, fnv1a(out));
    let s = stats_of(|| planes::green_dma_words(black_box(words), out));
    report("sink_green_dma_words", s, units, overhead, fnv1a(out));
}

/// Fills the sink inputs with deterministic noise.
fn fill_words(raw: &mut [u32], words: &mut [u32]) {
    for (i, w) in raw.iter_mut().enumerate() {
        *w = hash(index_u32(i), 7);
    }

    for (i, w) in words.iter_mut().enumerate() {
        *w = (hash(index_u32(i), 9) & 0xFF) << 16;
    }
}

/// Views a word slice as bytes.
fn bytes(words: &[u32]) -> &[u8] {
    // SAFETY: u8 has no alignment or validity requirement, and the length covers exactly
    // the words' bytes.
    unsafe { core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4) }
}

/// Band-pass, pyramid, census and the 64-patch searches.
#[inline(never)]
fn track(m: &mut Track, overhead: u32) {
    synthesize(&mut m.key_l, &mut m.cur_l);
    let units = u32::try_from(AREA0).expect("19200 fits u32");
    let mut cells = [0_u32; 300];
    let (key_l, key_b) = (&m.key_l, &mut m.key_b);

    let s = stats_of(|| {
        cells.fill(0);
        planes::bandpass_naive(black_box(key_l), W, H, key_b, &mut cells);
    });
    let naive = (fnv1a(key_b), cells.iter().sum::<u32>());
    report("bandpass_l0_naive", s, units, overhead, format_args!("{:08x}/{}", naive.0, naive.1));
    let s = stats_of(|| {
        cells.fill(0);
        planes::bandpass_cells(black_box(key_l), W, H, key_b, &mut cells);
    });
    let tuned = (fnv1a(key_b), cells.iter().sum::<u32>());
    let same = if naive == tuned { "same" } else { "DIFFERS" };
    report("bandpass_l0_cells", s, units, overhead, format_args!("{:08x}/{} {same}", tuned.0, tuned.1));

    pyramid(m, overhead);
    let (key_l, key_c) = (&m.key_l, &mut m.key_c);
    let s = stats_of(|| planes::census3(black_box(key_l), key_c));
    report("census3_l0", s, units, overhead, fnv1a(key_c));
    planes::bandpass_cells(&m.cur_l, W, H, &mut m.cur_b, &mut cells);
    planes::census3(&m.cur_l, &mut m.cur_c);
    searches(m, overhead);
}

/// The pyramid steps and band-pass of levels 1 and 2, and the whole core-0 chain.
#[inline(never)]
fn pyramid(m: &mut Track, overhead: u32) {
    let mut cells = [0_u32; 300];
    let units1 = u32::try_from(AREA1).expect("fits u32");
    let units2 = u32::try_from(AREA2).expect("fits u32");
    let s = stats_of(|| planes::down2(black_box(&m.key_l), W, &mut m.l1));
    report("down2_l0_to_l1", s, units1, overhead, fnv1a(&m.l1));
    let s = stats_of(|| planes::bandpass_cells(black_box(&m.l1), W / 2, H / 2, &mut m.b1, &mut cells));
    report("bandpass_l1", s, units1, overhead, fnv1a(&m.b1));
    let s = stats_of(|| planes::down2(black_box(&m.l1), W / 2, &mut m.l2));
    report("down2_l1_to_l2", s, units2, overhead, fnv1a(&m.l2));
    let s = stats_of(|| planes::bandpass_cells(black_box(&m.l2), W / 4, H / 4, &mut m.b2, &mut cells));
    report("bandpass_l2", s, units2, overhead, fnv1a(&m.b2));

    let s = stats_of(|| {
        cells.fill(0);
        planes::bandpass_cells(black_box(&m.key_l), W, H, &mut m.key_b, &mut cells);
        planes::down2(&m.key_l, W, &mut m.l1);
        planes::bandpass_cells(&m.l1, W / 2, H / 2, &mut m.b1, &mut cells);
        planes::down2(&m.l1, W / 2, &mut m.l2);
        planes::bandpass_cells(&m.l2, W / 4, H / 4, &mut m.b2, &mut cells);
    });
    let units0 = u32::try_from(AREA0).expect("fits u32");
    report("core0_pyramid_chain_per_l0_px", s, units0, overhead, "excl. sink");
}

/// Top-left of patch `k` of the 8 x 8 grid in the keyframe.
const fn patch_origin(k: usize) -> (usize, usize) {
    (8 + 18 * (k % 8), 8 + 13 * (k / 8))
}

/// The 64-patch searches; the prediction is the keyframe position plus (2, 2).
#[inline(never)]
fn searches(m: &Track, overhead: u32) {
    type Search = fn(&[u8; 64], &[u8], usize, &mut [u32; POSITIONS]);
    let kernels: [(&str, Search, bool); 5] = [
        ("sad_naive_64patches", matching::sad_naive, false),
        ("sad_rows_64patches", matching::sad_rows, false),
        ("sad_asm_loop_64patches", matching::sad_asm, false),
        ("sad_asm_loop_iram_64patches", matching::sad_asm_iram, false),
        ("census_hamming_64patches", matching::hamming_rows, true),
    ];
    let pairs = u32::try_from(PATCHES * POSITIONS * 64).expect("fits u32");
    for (name, kernel, census) in kernels {
        let (key, cur) = if census { (&m.key_c, &m.cur_c) } else { (&m.key_b, &m.cur_b) };
        let mut costs = [0_u32; POSITIONS];
        let s = stats_of(|| {
            for k in 0..PATCHES {
                let (x, y) = patch_origin(k);
                let t = matching::template(key, x, y);
                kernel(black_box(&t), black_box(cur), matching::window(x + 2, y + 2), &mut costs);
            }
        });
        let (mut at_truth, mut checksum) = (0, 0_u32);
        for k in 0..PATCHES {
            let (x, y) = patch_origin(k);
            kernel(&matching::template(key, x, y), cur, matching::window(x + 2, y + 2), &mut costs);
            at_truth += usize::from(matching::argmin(&costs) == 40);
            checksum = costs.iter().fold(checksum, |a, &c| a.rotate_left(3) ^ c);
        }

        report(name, s, pairs, overhead, format_args!("argmin_at_truth={at_truth}/64 sum={checksum:08x}"));
    }
}

/// The pooled LK step, per pixel-step, and its convergence from a 0.7 px start error.
#[inline(never)]
fn refine(m: &mut Refine, overhead: u32) {
    synthesize(&mut m.key_l, &mut m.cur_l);
    let mut cells = [0_u32; 300];
    planes::bandpass_cells(&m.key_l, W, H, &mut m.key_b, &mut cells);
    planes::bandpass_cells(&m.cur_l, W, H, &mut m.cur_b, &mut cells);
    for (k, patch) in m.patches.iter_mut().enumerate() {
        let (x, y) = patch_origin(k);
        *patch = Patch::new(&m.key_b, x, y);
    }

    let (patches, cur) = (&m.patches, &m.cur_b);
    let start = [2.0, 2.0, 0.0];
    let s = stats_of(|| estimation::lk_step(black_box(patches), black_box(cur), start));
    let mut motion = start;
    let mut residuals = [0_u32; 4];
    for r in &mut residuals {
        let (next, residual) = estimation::lk_step(patches, cur, motion);
        (motion, *r) = (next, residual);
    }

    let units = u32::try_from(PATCHES * 64).expect("fits u32");
    report(
        "lk_step_64patches",
        s,
        units,
        overhead,
        format_args!(
            "after4=({:.3} {:.3} {:.5}) truth=({:.3} {:.3} 0) residuals={residuals:?}",
            motion[0], motion[1], motion[2], SHIFT.0, SHIFT.1
        ),
    );
}

/// The 32 x 32 phase correlation on level-0 luma, both variants.
#[inline(never)]
fn correlate(m: &mut Phase, overhead: u32) {
    synthesize(&mut m.key_l, &mut m.cur_l);
    let a: [u8; AREA] = core::array::from_fn(|i| m.key_l[(44 + i / N) * W + 64 + i % N]);
    let b: [u8; AREA] = core::array::from_fn(|i| m.cur_l[(44 + i / N) * W + 64 + i % N]);
    let (x, y) = (&mut m.x, &mut m.y);
    let s = stats_of(|| phase::correlate_naive(black_box(&a), black_box(&b), x, y));
    let p = phase::correlate_naive(&a, &b, x, y);
    report("phase_corr32_naive_3fft", s, 1, overhead, format_args!("peak=({} {})", p % N, p / N));
    let s = stats_of(|| phase::correlate_packed(black_box(&a), black_box(&b), x, y));
    let p = phase::correlate_packed(&a, &b, x, y);
    report("phase_corr32_packed_2fft", s, 1, overhead, format_args!("peak=({} {})", p % N, p / N));
}

/// 32 hypotheses of the 2-point RANSAC on 64 floor points with 16 outliers.
#[inline(never)]
fn ransac(overhead: u32) {
    let (p, q) = floor_points();
    let mut pairs = [(0_usize, 0_usize); 32];
    let mut state = 12345_u32;
    for pair in &mut pairs {
        let i = next_index(&mut state, POINTS);
        let j = (i + 1 + next_index(&mut state, POINTS - 1)) % POINTS;
        *pair = (i, j);
    }

    let s = stats_of(|| {
        let mut best = (0, [0.0; 4]);
        for &(i, j) in black_box(&pairs) {
            let candidate = estimation::hypothesis(&p, &q, i, j, 2.0);
            if candidate.0 > best.0 {
                best = candidate;
            }
        }
        best
    });
    let best = pairs
        .iter()
        .map(|&(i, j)| estimation::hypothesis(&p, &q, i, j, 2.0))
        .max_by_key(|h| h.0)
        .unwrap_or((0, [0.0; 4]));
    report(
        "ransac2pt_32hyp",
        s,
        32,
        overhead,
        format_args!("best_inliers={}/64 (48 true) sin={:.4} t=({:.2} {:.2})", best.0, best.1[1], best.1[2], best.1[3]),
    );
}

/// Floor points in mm and their images under yaw 0.05 rad and (12, -7) mm, with every
/// fourth point an outlier.
fn floor_points() -> ([[f32; 2]; POINTS], [[f32; 2]; POINTS]) {
    let (cos, sin) = (0.998_75_f32, 0.049_979_f32);
    let p: [[f32; 2]; POINTS] = core::array::from_fn(|k| {
        let (column, row) = (index_u32(k % 8), index_u32(k / 8));
        [small(40 * column) - 150.0, small(30 * row) - 100.0]
    });
    let q = core::array::from_fn(|k| {
        let noise = small(hash(index_u32(k), 3) % 64) / 64.0 - 0.5;
        let outlier = if k % 4 == 3 { 25.0 } else { 0.0 };
        [
            cos * p[k][0] - sin * p[k][1] + 12.0 + noise + outlier,
            sin * p[k][0] + cos * p[k][1] - 7.0 - noise - outlier,
        ]
    });
    (p, q)
}

/// The 64-term multiply-accumulate: plain, unrolled, MAC16.
#[inline(never)]
fn mac(overhead: u32) {
    let mut w = Vector([0; 66]);
    let mut c = Vector([0; 66]);
    for k in 0..64 {
        w.0[k] = small_i16(hash(index_u32(k), 1) % 512) - 256;
        c.0[k] = small_i16(hash(index_u32(k), 2) % 2048) - 1024;
    }

    type Mac = fn(&Vector, &Vector) -> i32;
    let kernels: [(&str, Mac); 3] = [
        ("mac64_naive", matching::mac64_naive),
        ("mac64_unrolled4", matching::mac64_unrolled),
        ("mac64_mac16_loop", matching::mac64_mac16),
    ];
    let expected = matching::mac64_naive(&w, &c);
    for (name, kernel) in kernels {
        let s = stats_of(|| kernel(black_box(&w), black_box(&c)));
        let got = kernel(&w, &c);
        let same = if got == expected { "same" } else { "DIFFERS" };
        report(name, s, 64, overhead, format_args!("{got} {same}"));
    }
}

/// Writes the keyframe (3 x 3 blurred hash noise in 64 to 191) and the current frame, the
/// keyframe moved by [`SHIFT`] with bilinear sampling. Both get the same saturated 6 x 6
/// highlight at (100, 30).
fn synthesize(key: &mut [u8], cur: &mut [u8]) {
    for y in 0..H {
        for x in 0..W {
            let (xi, yi) = (signed(x), signed(y));
            key[y * W + x] = blur_byte(9 * blurred(xi, yi), 81);
            let sample = (256 - 179) * (256 - 102) * blurred(xi - 3, yi - 2)
                + 179 * (256 - 102) * blurred(xi - 2, yi - 2)
                + (256 - 179) * 102 * blurred(xi - 3, yi - 1)
                + 179 * 102 * blurred(xi - 2, yi - 1);
            cur[y * W + x] = blur_byte(sample, 9 * 65536);
            if (100..106).contains(&x) && (30..36).contains(&y) {
                (key[y * W + x], cur[y * W + x]) = (255, 255);
            }
        }
    }
}

/// Sum of the 3 x 3 noise around `(x, y)`, 9 times the blurred value.
fn blurred(x: i32, y: i32) -> u32 {
    let mut sum = 0;
    for dy in -1..=1 {
        for dx in -1..=1 {
            sum += 64 + (hash(x.wrapping_add(dx).cast_unsigned(), y.wrapping_add(dy).cast_unsigned()) & 127);
        }
    }

    sum
}

/// Returns `(sum + divisor / 2) / divisor` as a byte; the callers keep it below 256.
fn blur_byte(sum: u32, divisor: u32) -> u8 {
    u8::try_from((sum + divisor / 2) / divisor).unwrap_or(u8::MAX)
}

/// A 32-bit integer hash of two coordinates.
const fn hash(x: u32, y: u32) -> u32 {
    let mut h = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h
}

/// Returns a pseudo-random index below `bound` from an LCG state.
fn next_index(state: &mut u32, bound: usize) -> usize {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    usize::try_from(*state >> 8).unwrap_or(0) % bound
}

/// Converts an index below 2^31 to `u32`.
fn index_u32(i: usize) -> u32 {
    u32::try_from(i).expect("indices stay below 2^31")
}

/// Converts a coordinate below 2^31 to `i32`.
fn signed(i: usize) -> i32 {
    i32::try_from(i).expect("coordinates stay below 2^31")
}

/// Converts a value below 2^24 to `f32`.
#[expect(clippy::cast_precision_loss, reason = "callers pass values below 2^24, exact in f32")]
const fn small(v: u32) -> f32 {
    v as f32
}

/// Converts a value below 2^15 to `i16`.
fn small_i16(v: u32) -> i16 {
    i16::try_from(v).expect("callers pass values below 2^15")
}

/// FNV-1a hash of `bytes`.
fn fnv1a(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0x811c_9dc5, |hash, &byte| {
        (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
    })
}
