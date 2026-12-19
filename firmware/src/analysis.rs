//! Motion analysis of the JPEG images on the second core.
//!
//! The first core (PRO) captures and sends; the second core (APP) runs the motion detector.
//! Both share one image: the first core posts it before it sends it over the UART, the
//! second core analyzes it meanwhile, and the first core waits for the result before it
//! reuses the buffer. Sending takes longer than the analysis, so the wait is usually short.
//!
//! ```mermaid
//! sequenceDiagram
//!     participant PRO as PRO core
//!     participant APP as APP core
//!     PRO->>APP: post(image)
//!     par
//!         PRO->>PRO: send image over UART
//!     and
//!         APP->>APP: detect motion
//!     end
//!     PRO->>APP: wait()
//!     APP-->>PRO: motion report
//! ```

use core::cell::Cell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicU8, Ordering};

use cam_protocol::motion::{Regions, Report};
use critical_section::Mutex;
use esp_hal::peripherals::CPU_CTRL;
use esp_hal::system::{AppCoreGuard, CpuControl, Stack};
use esp_hal::time::Instant;
use mjpeg_vision::{Detector, Error};
use ov3660::FrameSize;

/// Frequencies per block that the motion detector remembers. Five cover all structures of
/// half a block and larger.
const FREQUENCIES: usize = 5;

/// Blocks the motion detector can hold: 80 × 60, VGA. Larger images are not analyzed.
const BLOCKS: usize = 80 * 60;

/// Smallest proven change of a block that counts as motion, in grey levels of contrast.
const THRESHOLD: u8 = 4;

/// Bytes of stack for the APP core. The JPEG decoder needs at most 2 KB.
const STACK_SIZE: usize = 8 * 1024;

/// The reference coefficients of the motion detector, 48 KB. They live in the DRAM the
/// bootloader used, because the image buffer and the DMA ring fill the main DRAM.
#[esp_hal::ram(reclaimed)]
static mut MEMORY: MaybeUninit<[[i16; FREQUENCIES]; BLOCKS]> = MaybeUninit::uninit();

/// The stack of the APP core.
static mut STACK: Stack<STACK_SIZE> = Stack::new();

/// No job: the APP core waits.
const IDLE: u8 = 0;
/// [`JOB`] holds an image to analyze.
const PENDING: u8 = 1;
/// [`RESULT`] holds the report of the last image.
const DONE: u8 = 2;

/// Where the handoff stands: [`IDLE`], [`PENDING`] or [`DONE`]. Whoever moves it on owns
/// [`JOB`] and [`RESULT`] until then.
static STATE: AtomicU8 = AtomicU8::new(IDLE);

/// The image to analyze: address, length and frame size.
static JOB: Mutex<Cell<(usize, usize, FrameSize)>> = Mutex::new(Cell::new((0, 0, FrameSize::Vga)));

/// The report of the last image, or why the detector rejected it.
static RESULT: Mutex<Cell<Result<Report, Error>>> = Mutex::new(Cell::new(Err(Error::Truncated)));

/// Starts the motion detector on the APP core. Keep the guard: dropping it parks the core.
///
/// # Panics
///
/// If called twice, or if the APP core does not start.
pub fn start(cpu_control: CPU_CTRL<'static>) -> AppCoreGuard<'static> {
    // SAFETY: called once, so nothing else refers to STACK.
    let stack = unsafe { &mut *core::ptr::addr_of_mut!(STACK) };
    let detector = Detector::new(memory(), THRESHOLD);

    CpuControl::new(cpu_control)
        .start_app_core(stack, move || worker(detector))
        .expect("the APP core starts")
}

/// Hands an image to the APP core. Do not change `image` until [`wait`] returns.
pub fn post(image: &[u8], size: FrameSize) {
    critical_section::with(|cs| {
        JOB.borrow(cs)
            .set((image.as_ptr() as usize, image.len(), size));
    });
    STATE.store(PENDING, Ordering::Release);
}

/// Waits until the APP core finished the image of [`post`] and returns its report.
///
/// # Errors
///
/// Why the detector rejected the image: [`Error::OutOfMemory`] above VGA, or a damaged image.
pub fn wait() -> Result<Report, Error> {
    while STATE.load(Ordering::Acquire) != DONE {
        core::hint::spin_loop();
    }

    let report = critical_section::with(|cs| RESULT.borrow(cs).get());
    STATE.store(IDLE, Ordering::Release);
    report
}

/// The loop of the APP core: analyzes each posted image.
fn worker(mut detector: Detector<'static, FREQUENCIES>) {
    loop {
        if STATE.load(Ordering::Acquire) != PENDING {
            core::hint::spin_loop();
            continue;
        }

        let (address, len, size) = critical_section::with(|cs| JOB.borrow(cs).get());
        // SAFETY: `post` took the address and length from a slice that the PRO core leaves
        // unchanged until `wait` returns, which needs DONE from below.
        let image = unsafe { core::slice::from_raw_parts(address as *const u8, len) };
        let started = Instant::now();
        let report = analyze(&mut detector, image, size).map(|mut report| {
            report.analysis_us = u32::try_from(started.elapsed().as_micros()).unwrap_or(u32::MAX);
            report
        });

        critical_section::with(|cs| RESULT.borrow(cs).set(report));
        STATE.store(DONE, Ordering::Release);
    }
}

/// Zeroes the motion detector's memory and returns it. Call it once.
fn memory() -> &'static mut [[i16; FREQUENCIES]; BLOCKS] {
    let memory = core::ptr::addr_of_mut!(MEMORY).cast::<[[i16; FREQUENCIES]; BLOCKS]>();
    // SAFETY: `start` calls this once, so nothing else refers to MEMORY. Zero bytes are valid
    // i16 values, so the memory is initialized afterwards.
    unsafe { memory.write_bytes(0, 1) };
    // SAFETY: initialized above, and the only reference to it.
    unsafe { &mut *memory }
}

/// Runs the motion detector over one JPEG image and merges the changed blocks into regions.
/// Fails if the image is too large for the detector or damaged.
fn analyze(
    detector: &mut Detector<'_, FREQUENCIES>,
    image: &[u8],
    size: FrameSize,
) -> Result<Report, Error> {
    let mut regions = Regions::default();
    let found = detector.update(image, |x, y| {
        // At most 80 × 60 blocks: both fit a byte.
        regions.add_block(x as u8, y as u8);
    })?;
    regions.consolidate();

    let (width, height) = size.dimensions();
    Ok(Report {
        columns: width.div_ceil(8),
        rows: height.div_ceil(8),
        changed: u16::try_from(found.changed).unwrap_or(u16::MAX),
        brightness_shift: found.brightness_shift,
        analysis_us: 0,
        has_reference: found.has_reference,
        regions,
    })
}
