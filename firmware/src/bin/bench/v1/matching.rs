//! The SAD search of `vo-design.md` section 4.3 step 2: one 8 x 8 template from the
//! keyframe against the 81 positions of a +-4 px window in the current band-pass plane.
//! Also the census variant (Hamming distance) and the 64-term multiply-accumulate of M1 with
//! and without the MAC16 unit.
//!
//! Every search writes the 81 costs row by row (`dy` outer, `dx` inner).

use core::arch::asm;

use super::planes::W;

/// Positions of a +-4 px search.
pub const POSITIONS: usize = 81;

/// Search radius in pixels.
const RADIUS: usize = 4;

/// Side of the search window: an 8 px template plus twice the radius.
const SPAN: usize = 8 + 2 * RADIUS;

/// Returns the offset of the search window's top-left pixel in a [`W`]-wide plane, for a
/// predicted template top-left `(x, y)`. The window must lie inside the plane.
pub const fn window(x: usize, y: usize) -> usize {
    (y - RADIUS) * W + x - RADIUS
}

/// Copies the 8 x 8 template with top-left `(x, y)` out of a [`W`]-wide plane.
pub fn template(plane: &[u8], x: usize, y: usize) -> [u8; 64] {
    let mut t = [0; 64];
    for (row, out) in t.chunks_exact_mut(8).enumerate() {
        out.copy_from_slice(&plane[(y + row) * W + x..][..8]);
    }

    t
}

/// SAD search with plain indexing and `abs_diff`.
pub fn sad_naive(t: &[u8; 64], plane: &[u8], origin: usize, costs: &mut [u32; POSITIONS]) {
    for dy in 0..9 {
        for dx in 0..9 {
            let mut sum = 0;
            for r in 0..8 {
                for c in 0..8 {
                    let p = plane[origin + (dy + r) * W + dx + c];
                    sum += u32::from(t[r * 8 + c].abs_diff(p));
                }
            }

            costs[dy * 9 + dx] = sum;
        }
    }
}

/// SAD search with fixed-size row arrays: one bounds check per window row, an 8-pixel inner
/// loop that the compiler sees in full.
pub fn sad_rows(t: &[u8; 64], plane: &[u8], origin: usize, costs: &mut [u32; POSITIONS]) {
    let mut rows = [[0_u8; SPAN]; SPAN];
    for (i, row) in rows.iter_mut().enumerate() {
        row.copy_from_slice(&plane[origin + i * W..][..SPAN]);
    }

    for (dy, cost_row) in costs.chunks_exact_mut(9).enumerate() {
        for (dx, cost) in cost_row.iter_mut().enumerate() {
            *cost = t
                .chunks_exact(8)
                .zip(&rows[dy..dy + 8])
                .map(|(tr, wr)| row_sad(tr, &wr[dx..dx + 8]))
                .sum();
        }
    }
}

/// SAD of two 8-pixel rows, unrolled by the compiler.
#[inline(always)]
fn row_sad(a: &[u8], b: &[u8]) -> u32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (i32::from(x) - i32::from(y)).unsigned_abs())
        .sum()
}

/// SAD search with a hand-written inner kernel: a zero-overhead `loop` over the 8 rows and
/// `sub` + `abs` per pixel (5 instructions per pair).
pub fn sad_asm(t: &[u8; 64], plane: &[u8], origin: usize, costs: &mut [u32; POSITIONS]) {
    let last = origin + (SPAN - 1) * W + SPAN;
    assert!(last <= plane.len(), "the search window lies inside the plane");
    for dy in 0..9 {
        for dx in 0..9 {
            let start = origin + dy * W + dx;
            // SAFETY: the assert above keeps all 8 x 8 pixels from `start` inside `plane`.
            costs[dy * 9 + dx] = unsafe { sad8x8_loop(t.as_ptr(), plane.as_ptr().add(start)) };
        }
    }
}

/// [`sad_asm`] placed in IRAM, to compare instruction fetch from flash cache and IRAM.
#[esp_hal::ram]
pub fn sad_asm_iram(t: &[u8; 64], plane: &[u8], origin: usize, costs: &mut [u32; POSITIONS]) {
    let last = origin + (SPAN - 1) * W + SPAN;
    assert!(last <= plane.len(), "the search window lies inside the plane");
    for dy in 0..9 {
        for dx in 0..9 {
            let start = origin + dy * W + dx;
            // SAFETY: the assert above keeps all 8 x 8 pixels from `start` inside `plane`.
            costs[dy * 9 + dx] = unsafe { sad8x8_loop(t.as_ptr(), plane.as_ptr().add(start)) };
        }
    }
}

/// SAD of a contiguous 8 x 8 template against 8 rows of a [`W`]-wide plane.
///
/// # Safety
///
/// `t` must point to 64 readable bytes, and `p` to 8 rows of 8 readable bytes, [`W`] apart.
#[inline(always)]
unsafe fn sad8x8_loop(t: *const u8, p: *const u8) -> u32 {
    let sum: u32;
    // SAFETY: the caller guarantees the reads. LBEG, LEND and LCOUNT are not used by
    // compiled code, and the bench masks interrupts.
    unsafe {
        asm!(
            "movi {acc}, 0",
            "movi {n}, 8",
            "loop {n}, 1f",
            "l8ui {a}, {t}, 0", "l8ui {b}, {p}, 0", "l8ui {c}, {t}, 1", "l8ui {d}, {p}, 1",
            "sub {a}, {a}, {b}", "sub {c}, {c}, {d}", "abs {a}, {a}", "abs {c}, {c}",
            "add {acc}, {acc}, {a}", "add {acc}, {acc}, {c}",
            "l8ui {a}, {t}, 2", "l8ui {b}, {p}, 2", "l8ui {c}, {t}, 3", "l8ui {d}, {p}, 3",
            "sub {a}, {a}, {b}", "sub {c}, {c}, {d}", "abs {a}, {a}", "abs {c}, {c}",
            "add {acc}, {acc}, {a}", "add {acc}, {acc}, {c}",
            "l8ui {a}, {t}, 4", "l8ui {b}, {p}, 4", "l8ui {c}, {t}, 5", "l8ui {d}, {p}, 5",
            "sub {a}, {a}, {b}", "sub {c}, {c}, {d}", "abs {a}, {a}", "abs {c}, {c}",
            "add {acc}, {acc}, {a}", "add {acc}, {acc}, {c}",
            "l8ui {a}, {t}, 6", "l8ui {b}, {p}, 6", "l8ui {c}, {t}, 7", "l8ui {d}, {p}, 7",
            "sub {a}, {a}, {b}", "sub {c}, {c}, {d}", "abs {a}, {a}", "abs {c}, {c}",
            "add {acc}, {acc}, {a}", "add {acc}, {acc}, {c}",
            "addi {t}, {t}, 8",
            "add {p}, {p}, {s}",
            "1:",
            acc = out(reg) sum,
            n = out(reg) _,
            a = out(reg) _,
            b = out(reg) _,
            c = out(reg) _,
            d = out(reg) _,
            t = inout(reg) t => _,
            p = inout(reg) p => _,
            s = in(reg) W,
            options(nostack, readonly),
        );
    }

    sum
}

/// Bits set per byte value.
static POPCOUNT: [u8; 256] = popcount_table();

/// Builds [`POPCOUNT`].
const fn popcount_table() -> [u8; 256] {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        #[expect(clippy::cast_possible_truncation, reason = "a byte has at most 8 bits set")]
        {
            table[i] = i.count_ones() as u8;
        }
        i += 1;
    }

    table
}

/// Census search: Hamming distance of 8-bit census codes through a 256-entry table, with
/// fixed-size row arrays as [`sad_rows`].
pub fn hamming_rows(t: &[u8; 64], plane: &[u8], origin: usize, costs: &mut [u32; POSITIONS]) {
    let mut rows = [[0_u8; SPAN]; SPAN];
    for (i, row) in rows.iter_mut().enumerate() {
        row.copy_from_slice(&plane[origin + i * W..][..SPAN]);
    }

    for (dy, cost_row) in costs.chunks_exact_mut(9).enumerate() {
        for (dx, cost) in cost_row.iter_mut().enumerate() {
            *cost = t
                .chunks_exact(8)
                .zip(&rows[dy..dy + 8])
                .map(|(tr, wr)| {
                    tr.iter()
                        .zip(&wr[dx..dx + 8])
                        .map(|(&a, &b)| u32::from(POPCOUNT[usize::from(a ^ b)]))
                        .sum::<u32>()
                })
                .sum();
        }
    }
}

/// Returns the index of the smallest cost; the first one on ties.
pub fn argmin(costs: &[u32; POSITIONS]) -> usize {
    let mut best = 0;
    for (i, &c) in costs.iter().enumerate() {
        if c < costs[best] {
            best = i;
        }
    }

    best
}

/// 64 `i16` values, 4-byte aligned, with two extra zero entries that the MAC16 kernel reads
/// past the end.
#[derive(Clone, Copy)]
#[repr(C, align(4))]
pub struct Vector(pub [i16; 66]);

/// The 64-term multiply-accumulate of M1: plain iterator code.
pub fn mac64_naive(w: &Vector, c: &Vector) -> i32 {
    w.0[..64]
        .iter()
        .zip(&c.0[..64])
        .map(|(&a, &b)| i32::from(a) * i32::from(b))
        .sum()
}

/// The 64-term multiply-accumulate, unrolled by 4 with 4 accumulators.
pub fn mac64_unrolled(w: &Vector, c: &Vector) -> i32 {
    let mut acc = [0_i32; 4];
    for (a, b) in w.0[..64].chunks_exact(4).zip(c.0[..64].chunks_exact(4)) {
        for k in 0..4 {
            acc[k] += i32::from(a[k]) * i32::from(b[k]);
        }
    }

    acc.iter().sum()
}

/// The 64-term multiply-accumulate on the MAC16 unit: `ldinc` loads two `i16` per word,
/// `mula.dd` multiplies and accumulates into the 40-bit `ACC`, in a zero-overhead `loop`.
pub fn mac64_mac16(w: &Vector, c: &Vector) -> i32 {
    let sum: i32;
    // SAFETY: the kernel reads 33 words from each vector, which holds 33 words. The
    // registers M0 to M3, ACC and the loop registers are not used by compiled code, and the
    // bench masks interrupts.
    unsafe {
        asm!(
            "movi {z}, 0",
            "wsr.acclo {z}",
            "wsr.acchi {z}",
            "addi {w}, {w}, -4",
            "addi {c}, {c}, -4",
            "ldinc m0, {w}",
            "ldinc m2, {c}",
            "movi {n}, 16",
            "loop {n}, 1f",
            "ldinc m1, {w}",
            "mula.dd.ll.ldinc m3, {c}, m0, m2",
            "mula.dd.hh m0, m2",
            "ldinc m0, {w}",
            "mula.dd.ll.ldinc m2, {c}, m1, m3",
            "mula.dd.hh m1, m3",
            "1:",
            "rsr.acclo {out}",
            z = out(reg) _,
            n = out(reg) _,
            out = out(reg) sum,
            w = inout(reg) w.0.as_ptr() => _,
            c = inout(reg) c.0.as_ptr() => _,
            options(nostack, readonly),
        );
    }

    sum
}
