//! Cycle measurement for the `bench` binary: `CCOUNT` timing with interrupts masked, and the
//! run protocol of the M1 experiment (one cold run that doubles as the warm-up, then
//! [`RUNS`] timed runs, reported as median and minimum).

use core::hint::black_box;

use esp_hal::xtensa_lx::{interrupt, timer};

/// Timed runs after the cold run.
pub const RUNS: usize = 20;

/// Cycles of one measured item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    /// The first run: cold instruction and data cache. It is also the warm-up run.
    pub cold: u32,
    /// Median of the [`RUNS`] timed runs: the mean of the two middle values, rounded down.
    pub median: u32,
    /// Fastest of the [`RUNS`] timed runs.
    pub min: u32,
}

/// Returns the cycles that `f` takes on this core, read from the Xtensa `CCOUNT` special
/// register, with the interrupts of this core masked. Includes a few cycles of overhead for
/// the two register reads; measure an empty closure to know them.
///
/// `CCOUNT` wraps after 2^32 cycles, 17.9 s at 240 MHz, far above anything measured here.
pub fn cycles<R>(f: impl FnOnce() -> R) -> u32 {
    interrupt::free(|| {
        let start = timer::get_cycle_count();
        black_box(f());
        timer::get_cycle_count().wrapping_sub(start)
    })
}

/// Runs `f` once cold and [`RUNS`] times warm, and returns the cycle statistics.
pub fn measure<R>(mut f: impl FnMut() -> R) -> Stats {
    let cold = cycles(&mut f);
    let mut runs = [0_u32; RUNS];
    for run in &mut runs {
        *run = cycles(&mut f);
    }

    runs.sort_unstable();
    Stats {
        cold,
        median: runs[RUNS / 2 - 1].midpoint(runs[RUNS / 2]),
        min: runs[0],
    }
}

/// The byte that [`paint`] fills an unused stack with.
const PAINT: u8 = 0x5a;

/// Bytes at the bottom of a stack that [`used`] ignores: esp-hal writes its stack guard word
/// at offset 60 (`ESP_HAL_CONFIG_STACK_GUARD_OFFSET`) and the entry closure of the APP core
/// right above it. The closures of the `bench` binary hold one pointer.
const GUARD_BYTES: usize = 128;

/// Fills a stack that no core runs on yet with [`PAINT`], so that [`used`] can find its high
/// water mark later.
pub fn paint(stack: &mut [u8]) {
    stack.fill(PAINT);
}

/// Returns the high water mark of a stack that [`paint`] filled, in bytes: everything above
/// the lowest byte that no longer holds the paint. The stack grows down from the end of the
/// slice. A result equal to the length means the stack may have overflowed.
#[must_use]
pub fn used(stack: &[u8]) -> usize {
    let untouched = stack
        .iter()
        .skip(GUARD_BYTES)
        .take_while(|&&byte| byte == PAINT)
        .count();
    stack.len() - GUARD_BYTES.min(stack.len()) - untouched
}
