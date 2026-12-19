//! M1 cycle benchmark of the `direct-dct-tracking` plan: no camera, stored JPEG frames.
//!
//! Each frame in [`FRAMES`] is copied from flash to a DRAM buffer and run through the stages
//! below on the APP core (core 1) with its interrupts masked, timed with `CCOUNT` (see
//! [`firmware::bench`]). Results go out as CSV lines over UART0 with `esp-println` at the
//! bootloader's 115200 baud; the binary camera link is not used.
//!
//! ```mermaid
//! flowchart LR
//!     F[frame in flash] --> D[copy to DRAM]
//!     D --> E[entropy: Decoder over all blocks]
//!     D --> I[luma: Decoder + dct::pixels]
//!     I --> P[QVGA luma plane]
//!     P --> T[FAST-9 detect]
//!     T --> B[BRIEF-256 describe]
//!     D --> K[kernels: one IDCT, FAST score, BRIEF, 64-MAC]
//! ```
//!
//! Output lines: `M1,<frame>,<item>,<cold>,<median>,<min>,<extra>` in cycles.
//!
//! After M1, the binary runs V1 of `direct-dct-tracking/docs/design/vo-design.md`: the
//! kernels of the visual odometry (module `v1`), on synthetic planes in the same memory.
//! Build with the environment variable `BENCH_V1_ONLY` set to skip M1.

#![no_std]
#![no_main]
#![feature(asm_experimental_arch)]

#[path = "bench/v1.rs"]
mod v1;

use core::hint::black_box;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, Ordering};

use cam_vision::{Packed, Params, brief, fast};
use esp_backtrace as _;
use esp_hal::clock::CpuClock;
use esp_hal::main;
use esp_hal::system::{CpuControl, Stack};
use esp_println::println;
use firmware::bench::{self, RUNS, Stats, measure};
use mjpeg_vision::{Block, Decoder, Error, dct};

esp_bootloader_esp_idf::esp_app_desc!();

/// One stored test frame.
struct Frame {
    /// Short name printed in every result line.
    name: &'static str,
    /// The complete JPEG image as the sensor sent it.
    jpeg: &'static [u8],
}

/// The frames to measure. To add one (for example from `direct-dct-tracking/data/m0/`), add
/// an entry; it must fit [`JPEG_CAPACITY`] bytes.
const FRAMES: &[Frame] = &[
    Frame {
        name: "snap-1797690125441",
        jpeg: include_bytes!("../../../snapshots/esp32cam-1797690125441.jpg"),
    },
    Frame {
        name: "320x240-qs10",
        jpeg: include_bytes!("../../../../direct-dct-tracking/data/m0/320x240-qs10-00.jpg"),
    },
    Frame {
        name: "320x240-qs12",
        jpeg: include_bytes!("../../../../direct-dct-tracking/data/m0/320x240-qs12-00.jpg"),
    },
    Frame {
        name: "320x240-qs20",
        jpeg: include_bytes!("../../../../direct-dct-tracking/data/m0/320x240-qs20-00.jpg"),
    },
    Frame {
        name: "320x240-qs40",
        jpeg: include_bytes!("../../../../direct-dct-tracking/data/m0/320x240-qs40-00.jpg"),
    },
    Frame {
        name: "640x480-qs12",
        jpeg: include_bytes!("../../../../direct-dct-tracking/data/m0/640x480-qs12-00.jpg"),
    },
    Frame {
        name: "640x480-qs40",
        jpeg: include_bytes!("../../../../direct-dct-tracking/data/m0/640x480-qs40-00.jpg"),
    },
];

/// Bytes of the DRAM buffer that a frame is copied to before timing.
const JPEG_CAPACITY: usize = 48 * 1024;

/// Width of the luma plane in pixels: QVGA. Larger frames keep their top-left QVGA crop.
const WIDTH: u16 = 320;

/// Height of the luma plane in pixels: QVGA.
const HEIGHT: u16 = 240;

/// Keypoints kept per frame: one per 16 px cell of QVGA, as in `firmware::analysis`.
const KEYPOINTS: usize = 320;

/// Bytes of stack for the APP core.
const STACK_SIZE: usize = 32 * 1024;

/// CPU clock the results are taken at, in MHz: [`CpuClock::max`] on the ESP32.
const CPU_MHZ: u32 = 240;

/// The opt-level the binary was built with, from the build script.
const OPT_LEVEL: &str = env!("BENCH_OPT_LEVEL");

/// The cargo profile the binary was built with, from the build script.
const PROFILE: &str = env!("BENCH_PROFILE");

/// The weights of the 64-term multiply-accumulate kernel: arbitrary, nonzero, mixed signs.
const WEIGHTS: [i16; 64] = weights();

/// The memory the benchmark works in, all in DRAM.
#[derive(Clone, Copy)]
struct Buffers {
    /// The frame under test, copied from flash.
    jpeg: [u8; JPEG_CAPACITY],
    /// The decoded luma, [`WIDTH`] × [`HEIGHT`], row by row.
    plane: [u8; WIDTH as usize * HEIGHT as usize],
    /// Positions of the keypoints of the last detection.
    keypoints: [(u16, u16); KEYPOINTS],
}

/// The benchmark memory: M1 and each V1 group use it in turn.
#[derive(Clone, Copy)]
union Memory {
    /// M1: frame, luma plane, keypoints.
    m1: Buffers,
    /// V1 sinks.
    sink: v1::Sink,
    /// V1 band-pass, pyramid, census and searches.
    track: v1::Track,
    /// V1 refinement.
    refine: v1::Refine,
    /// V1 phase correlation.
    phase: v1::Phase,
}

/// The benchmark memory; see [`Memory`].
static mut MEMORY: Memory = Memory {
    m1: Buffers {
        jpeg: [0; JPEG_CAPACITY],
        plane: [0; WIDTH as usize * HEIGHT as usize],
        keypoints: [(0, 0); KEYPOINTS],
    },
};

/// Skips M1 when the binary was built with `BENCH_V1_ONLY` set.
const V1_ONLY: bool = option_env!("BENCH_V1_ONLY").is_some();

/// The stack of the APP core, in the DRAM the bootloader used.
#[esp_hal::ram(reclaimed)]
static mut STACK: MaybeUninit<Stack<STACK_SIZE>> = MaybeUninit::uninit();

/// Set by the APP core when all frames are measured.
static DONE: AtomicBool = AtomicBool::new(false);

#[main]
fn main() -> ! {
    let p = esp_hal::init(esp_hal::Config::default().with_cpu_clock(CpuClock::max()));
    print_header();

    // SAFETY: no core runs on STACK yet, and the slice ends before the next reference.
    bench::paint(unsafe { stack_bytes() });
    // SAFETY: main runs once and is the only user of STACK and MEMORY; the APP core gets
    // them below and the PRO core reads the stack again only after DONE.
    let stack = unsafe { &mut *core::ptr::addr_of_mut!(STACK).cast::<Stack<STACK_SIZE>>() };
    // SAFETY: as above.
    let memory = unsafe { &mut *core::ptr::addr_of_mut!(MEMORY) };

    let _app_core = CpuControl::new(p.CPU_CTRL)
        .start_app_core(stack, move || {
            if !V1_ONLY {
                // SAFETY: every field of `Buffers` is valid for any bit pattern.
                run(unsafe { &mut memory.m1 });
            }

            v1::run(memory);
            DONE.store(true, Ordering::Release);
        })
        .expect("the APP core starts");
    while !DONE.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }

    // SAFETY: the APP core finished the benchmark; reading its stack bytes races with nothing
    // that matters here.
    let used = bench::used(unsafe { stack_bytes() });
    println!("M1,-,app_stack_used_bytes,{used},,,of {STACK_SIZE}");
    println!("M1 done");
    loop {
        core::hint::spin_loop();
    }
}

/// Returns the bytes of the APP core stack.
///
/// # Safety
///
/// No other reference to [`STACK`] may be used while the slice lives.
unsafe fn stack_bytes() -> &'static mut [u8] {
    let start = core::ptr::addr_of_mut!(STACK).cast::<u8>();
    // SAFETY: STACK spans at least STACK_SIZE bytes; the caller excludes aliasing.
    unsafe { core::slice::from_raw_parts_mut(start, STACK_SIZE) }
}

/// Prints the build and memory facts that every result depends on, and the CSV header.
fn print_header() {
    println!(
        "M1 bench: profile={PROFILE} opt-level={OPT_LEVEL} cpu_mhz={CPU_MHZ} runs={RUNS} core=1 irq=masked"
    );
    println!(
        "M1 static: buffers={} (jpeg={JPEG_CAPACITY} plane={} keypoints={}) app_stack={STACK_SIZE}",
        size_of::<Buffers>(),
        usize::from(WIDTH) * usize::from(HEIGHT),
        size_of::<[(u16, u16); KEYPOINTS]>(),
    );
    println!("M1,frame,item,cold,median,min,extra");
}

/// Measures every frame. Runs on the APP core.
fn run(buffers: &mut Buffers) {
    for frame in FRAMES {
        if let Err(e) = bench_frame(frame, buffers) {
            println!("M1,{},error,,,,{e:?}", frame.name);
        }
    }
}

/// Measures one frame: the pipeline stages, then the kernels.
fn bench_frame(frame: &Frame, buffers: &mut Buffers) -> Result<(), Error> {
    let Some(jpeg) = buffers.jpeg.get_mut(..frame.jpeg.len()) else {
        println!("M1,{},skipped,,,,larger than {JPEG_CAPACITY} B", frame.name);
        return Ok(());
    };
    jpeg.copy_from_slice(frame.jpeg);
    let jpeg = &*jpeg;
    print_frame(frame.name, jpeg)?;

    let blocks = entropy(jpeg)?;
    report(
        frame.name,
        "entropy_all_components",
        measure(|| entropy(jpeg)),
        blocks,
    );

    let plane = &mut buffers.plane;
    let luma = decode_luma(jpeg, plane)?;
    let stats = measure(|| decode_luma(jpeg, plane));
    report(frame.name, "decode_idct_luma", stats, luma);
    println!("M1,{},luma_plane_fnv1a,,,,{:08x}", frame.name, fnv1a(plane));

    let keypoints = &mut buffers.keypoints;
    let found = detect(plane, keypoints);
    report(
        frame.name,
        "fast9_detect_qvga",
        measure(|| detect(plane, keypoints)),
        found,
    );
    let found = &keypoints[..found];
    let (described, checksum) = describe(plane, found);
    report(
        frame.name,
        "brief256_describe_all",
        measure(|| describe(plane, found)),
        described,
    );
    println!("M1,{},descriptor_checksum,,,,{checksum:08x}", frame.name);

    kernels(frame.name, jpeg, plane, found)
}

/// Prints size, components and block grid of a frame.
fn print_frame(name: &str, jpeg: &[u8]) -> Result<(), Error> {
    let decoder = Decoder::new(jpeg)?;
    let (width, height) = decoder.size();
    let (columns, rows) = decoder.grid(0);
    println!(
        "M1,{name},frame,,,,{width}x{height} bytes={} components={} luma_grid={columns}x{rows} crop={WIDTH}x{HEIGHT}",
        jpeg.len(),
        decoder.components(),
    );
    Ok(())
}

/// Prints one result line.
fn report(frame: &str, item: &str, stats: Stats, extra: impl core::fmt::Display) {
    println!(
        "M1,{frame},{item},{},{},{},{extra}",
        stats.cold, stats.median, stats.min
    );
}

/// Entropy-decodes every block of every component and returns the block count: the floor of
/// any JPEG pipeline. Chroma cannot be skipped, since the Huffman stream has no block offsets.
fn entropy(jpeg: &[u8]) -> Result<usize, Error> {
    let mut blocks = 0;
    for block in Decoder::new(jpeg)? {
        black_box(&block?);
        blocks += 1;
    }

    Ok(blocks)
}

/// Decodes the whole luma with [`dct::pixels`] per block and stores the top-left
/// [`WIDTH`] × [`HEIGHT`] into `plane`. Returns the number of luma blocks transformed.
fn decode_luma(jpeg: &[u8], plane: &mut [u8]) -> Result<usize, Error> {
    let decoder = Decoder::new(jpeg)?;
    let table = *decoder.table(0);
    let mut blocks = 0;
    for block in decoder {
        let block = block?;
        if block.component != 0 {
            continue;
        }

        // black_box keeps the transform of blocks outside the crop.
        let pixels = black_box(dct::pixels(&block.coefficients, &table));
        store(plane, block.x, block.y, &pixels);
        blocks += 1;
    }

    Ok(blocks)
}

/// Copies the 8 × 8 pixels of block `(column, row)` into `plane` if the block lies inside it.
fn store(plane: &mut [u8], column: usize, row: usize, pixels: &[u8; 64]) {
    let (width, height) = (usize::from(WIDTH), usize::from(HEIGHT));
    let (x, y) = (column * 8, row * 8);
    if x + 8 > width || y + 8 > height {
        return;
    }

    for (line, values) in pixels.chunks_exact(8).enumerate() {
        let start = (y + line) * width + x;
        plane[start..start + 8].copy_from_slice(values);
    }
}

/// Runs `cam-vision` FAST-9 with the tracker's default threshold and cell over the plane and
/// stores the corners in `keypoints`. Returns how many it stored.
fn detect(plane: &[u8], keypoints: &mut [(u16, u16)]) -> usize {
    let params = Params::default();
    let image = Packed::new(plane, WIDTH, HEIGHT, 1);
    let mut count = 0;
    fast::detect(&image, params.threshold, params.cell, |x, y, _score| {
        if let Some(slot) = keypoints.get_mut(count) {
            *slot = (x, y);
            count += 1;
        }
    });
    count
}

/// Computes the BRIEF-256 descriptor of every keypoint. Returns how many had one, and a
/// checksum of all descriptors for comparison with the host.
fn describe(plane: &[u8], keypoints: &[(u16, u16)]) -> (usize, u32) {
    let image = Packed::new(plane, WIDTH, HEIGHT, 1);
    let mut described = 0;
    let mut checksum = 0_u32;
    for &(x, y) in keypoints {
        if let Some(descriptor) = brief::describe(&image, i32::from(x), i32::from(y)) {
            described += 1;
            checksum = descriptor
                .iter()
                .fold(checksum, |sum, &word| sum.rotate_left(5) ^ word);
        }
    }

    (described, checksum)
}

/// Measures the single kernels: the `CCOUNT` overhead, one IDCT of a dense and of a DC-only
/// block, one FAST score, one BRIEF descriptor and one 64-term multiply-accumulate.
fn kernels(name: &str, jpeg: &[u8], plane: &[u8], keypoints: &[(u16, u16)]) -> Result<(), Error> {
    let (table, dense, nonzero, flat) = sample_blocks(jpeg)?;
    report(name, "kernel_ccount_overhead", measure(|| ()), "");
    let stats = measure(|| dct::pixels(black_box(&dense), black_box(&table)));
    report(name, "kernel_idct_densest_block", stats, nonzero);
    if let Some(flat) = flat {
        let stats = measure(|| dct::pixels(black_box(&flat), black_box(&table)));
        report(name, "kernel_idct_dc_only_block", stats, 1);
    }

    let stats = measure(|| mac64(black_box(&WEIGHTS), black_box(&dense)));
    report(name, "kernel_mac64_i16_i32", stats, 64);
    if let Some(&(x, y)) = keypoints.first() {
        let image = Packed::new(plane, WIDTH, HEIGHT, 1);
        let (x, y) = (i32::from(x), i32::from(y));
        let threshold = Params::default().threshold;
        let stats = measure(|| fast::score(black_box(&image), x, y, threshold));
        report(name, "kernel_fast9_score", stats, format_args!("{x}/{y}"));
        let stats = measure(|| brief::describe(black_box(&image), x, y));
        report(
            name,
            "kernel_brief256_describe",
            stats,
            format_args!("{x}/{y}"),
        );
    }

    Ok(())
}

/// Returns the luma quantization table, the luma block with the most nonzero coefficients
/// with that count, and the first luma block with only a DC coefficient, if any.
fn sample_blocks(jpeg: &[u8]) -> Result<([u16; 64], Block, usize, Option<Block>), Error> {
    let decoder = Decoder::new(jpeg)?;
    let table = *decoder.table(0);
    let (mut dense, mut most, mut flat) = ([0; 64], 0, None);
    for block in decoder {
        let block = block?;
        if block.component != 0 {
            continue;
        }

        let nonzero = block.coefficients.iter().filter(|&&c| c != 0).count();
        if nonzero > most {
            (dense, most) = (block.coefficients, nonzero);
        }

        if flat.is_none() && block.coefficients[1..].iter().all(|&c| c == 0) {
            flat = Some(block.coefficients);
        }
    }

    Ok((table, dense, most, flat))
}

/// The 64-term weighted sum of variant C: `i16` weights times `i16` coefficients into `i32`.
fn mac64(weights: &[i16; 64], coefficients: &Block) -> i32 {
    weights
        .iter()
        .zip(coefficients)
        .map(|(&w, &c)| i32::from(w) * i32::from(c))
        .sum()
}

/// Builds [`WEIGHTS`].
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "i stays below 64"
)]
const fn weights() -> [i16; 64] {
    let mut weights = [0; 64];
    let mut i = 0;
    while i < 64 {
        weights[i] = (i as i16 * 37) % 251 - 125;
        i += 1;
    }

    weights
}

/// FNV-1a hash of `bytes`, to compare the decoded plane with the host.
fn fnv1a(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0x811c_9dc5, |hash, &byte| {
        (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
    })
}
