//! Image analysis on the second core: motion regions of JPEG images, optical flow of
//! uncompressed frames.
//!
//! The first core (PRO) captures and sends; the second core (APP) analyzes. JPEG images go to
//! the DCT motion detector of `mjpeg-vision`, which never decodes pixels. Uncompressed frames
//! (grayscale, raw, YUV 4:2:2, RGB565) go to the FAST+BRIEF tracker of `cam-vision`, over the
//! whole frame.
//!
//! Both cores share one image: the first core posts it before it sends it over the UART, the
//! second core analyzes it meanwhile, and the first core waits for the result before it
//! reuses the buffer. Sending takes longer than the analysis, so the wait is usually short.
//!
//! ```mermaid
//! sequenceDiagram
//!     participant PRO as PRO core
//!     participant APP as APP core
//!     PRO->>APP: post(image, size, format)
//!     par
//!         PRO->>PRO: send image over UART
//!     and
//!         APP->>APP: detect motion (JPEG) or track keypoints
//!     end
//!     PRO->>APP: wait()
//!     APP-->>PRO: motion or flow report
//! ```

use core::cell::Cell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicU8, Ordering};

use cam_protocol::flow::{self, Vector};
use cam_protocol::motion::{self, Regions};
use cam_vision::{Flow, Keypoint, Luma, Packed, Params, Rgb565, Summary, Tracker};
use critical_section::Mutex;
use esp_hal::peripherals::CPU_CTRL;
use esp_hal::system::{AppCoreGuard, CpuControl, Stack};
use esp_hal::time::Instant;
use mjpeg_vision::{Detector, Error};
use ov3660::{FrameSize, PixelFormat};

/// Frequencies per block that the motion detector remembers. Five cover all structures of
/// half a block and larger.
const FREQUENCIES: usize = 5;

/// Blocks the motion detector can hold: 80 × 60, VGA. Larger images are not analyzed.
const BLOCKS: usize = 80 * 60;

/// Smallest proven change of a block that counts as motion, in grey levels of contrast.
const THRESHOLD: u8 = 4;

/// Bytes of stack for the APP core. The JPEG decoder needs at most 2 KB; the tracker
/// copies BRIEF patches and flow reports of more than 1 KB each.
const STACK_SIZE: usize = 16 * 1024;

/// Keypoints the tracker keeps from one frame to the next.
const POINTS: usize = SCRATCH;

/// Keypoints the tracker finds in one frame at most: one per 16 px cell of QVGA (300). Larger
/// frames of busy scenes lose the keypoints of their last rows.
const SCRATCH: usize = 320;

/// The memory of the analysis, 73 KB. It lives in the DRAM the bootloader used, because the
/// image buffer and the DMA ring fill the main DRAM.
#[repr(C)]
struct Memory {
    /// The reference coefficients of the motion detector, 48 KB.
    detector: [[i16; FREQUENCIES]; BLOCKS],
    /// The tracker's keypoints of the last frame, 12.5 KB.
    points: [Keypoint; POINTS],
    /// The tracker's keypoints of the frame being processed, 12.5 KB.
    scratch: [Keypoint; SCRATCH],
}

/// The analysis memory; see [`Memory`].
#[esp_hal::ram(reclaimed)]
static mut MEMORY: MaybeUninit<Memory> = MaybeUninit::uninit();

/// The stack of the APP core, in the reclaimed DRAM too: the main DRAM has no room left.
#[esp_hal::ram(reclaimed)]
static mut STACK: MaybeUninit<Stack<STACK_SIZE>> = MaybeUninit::uninit();

/// No job: the APP core waits.
const IDLE: u8 = 0;
/// [`JOB`] holds an image to analyze.
const PENDING: u8 = 1;
/// [`RESULT`] holds the report of the last image.
const DONE: u8 = 2;

/// Where the handoff stands: [`IDLE`], [`PENDING`] or [`DONE`]. Whoever moves it on owns
/// [`JOB`] and [`RESULT`] until then.
static STATE: AtomicU8 = AtomicU8::new(IDLE);

/// What one analysis found.
#[derive(Debug, Clone, Copy)]
#[expect(
    clippy::large_enum_variant,
    reason = "one Outcome lives in a static and is copied once per frame; boxing needs a heap"
)]
pub enum Outcome {
    /// The motion regions of a JPEG image, or why the detector rejected it.
    Motion(Result<motion::Report, Error>),
    /// The optical flow of an uncompressed frame.
    Flow(flow::Report),
}

/// The image to analyze: address, length, frame size and pixel format.
type Job = (usize, usize, FrameSize, PixelFormat);

/// The image to analyze; see [`Job`].
static JOB: Mutex<Cell<Job>> = Mutex::new(Cell::new((0, 0, FrameSize::Vga, PixelFormat::Jpeg)));

/// What the analysis of the last image found.
static RESULT: Mutex<Cell<Outcome>> = Mutex::new(Cell::new(Outcome::Motion(Err(Error::Truncated))));

/// Starts the analysis on the APP core. Keep the guard: dropping it parks the core.
///
/// # Panics
///
/// If called twice, or if the APP core does not start.
pub fn start(cpu_control: CPU_CTRL<'static>) -> AppCoreGuard<'static> {
    // SAFETY: called once, so nothing else refers to STACK. A Stack holds only uninitialized
    // bytes, so any content is valid, and MaybeUninit keeps its 16-byte alignment.
    let stack = unsafe { &mut *core::ptr::addr_of_mut!(STACK).cast::<Stack<STACK_SIZE>>() };
    let memory = memory();
    let worker = Worker {
        detector: Detector::new(&mut memory.detector, THRESHOLD),
        tracker: Tracker::new(&mut memory.points, &mut memory.scratch),
        last: None,
    };

    CpuControl::new(cpu_control)
        .start_app_core(stack, move || worker.run())
        .expect("the APP core starts")
}

/// Hands an image to the APP core. Do not change `image` until [`wait`] returns.
pub fn post(image: &[u8], size: FrameSize, format: PixelFormat) {
    critical_section::with(|cs| {
        JOB.borrow(cs)
            .set((image.as_ptr() as usize, image.len(), size, format));
    });
    STATE.store(PENDING, Ordering::Release);
}

/// Waits until the APP core finished the image of [`post`] and returns what it found.
pub fn wait() -> Outcome {
    while STATE.load(Ordering::Acquire) != DONE {
        core::hint::spin_loop();
    }

    let report = critical_section::with(|cs| RESULT.borrow(cs).get());
    STATE.store(IDLE, Ordering::Release);
    report
}

/// The state of the APP core.
struct Worker {
    /// Finds motion regions in JPEG images.
    detector: Detector<'static, FREQUENCIES>,
    /// Tracks keypoints through uncompressed frames.
    tracker: Tracker<'static>,
    /// Size and format of the last frame the tracker saw.
    last: Option<(FrameSize, PixelFormat)>,
}

impl Worker {
    /// The loop of the APP core: analyzes each posted image.
    fn run(mut self) {
        loop {
            if STATE.load(Ordering::Acquire) != PENDING {
                core::hint::spin_loop();
                continue;
            }

            let (address, len, size, format) = critical_section::with(|cs| JOB.borrow(cs).get());
            // SAFETY: `post` took the address and length from a slice that the PRO core leaves
            // unchanged until `wait` returns, which needs DONE from below.
            let image = unsafe { core::slice::from_raw_parts(address as *const u8, len) };
            let outcome = if format == PixelFormat::Jpeg {
                Outcome::Motion(self.motion(image, size))
            } else {
                Outcome::Flow(self.flow(image, size, format))
            };

            critical_section::with(|cs| RESULT.borrow(cs).set(outcome));
            STATE.store(DONE, Ordering::Release);
        }
    }

    /// Finds the motion regions of a JPEG image and times it.
    fn motion(&mut self, image: &[u8], size: FrameSize) -> Result<motion::Report, Error> {
        let started = Instant::now();
        let mut report = analyze(&mut self.detector, image, size)?;
        report.analysis_us = elapsed_us(started);
        Ok(report)
    }

    /// Tracks the keypoints of an uncompressed frame over the whole frame.
    fn flow(&mut self, image: &[u8], size: FrameSize, format: PixelFormat) -> flow::Report {
        if self.last != Some((size, format)) {
            // Keypoints of another size or format do not match.
            self.tracker.clear();
            self.last = Some((size, format));
        }

        let started = Instant::now();
        let (width, height) = size.dimensions();
        let mut report = flow::Report::default();
        let summary = match format {
            PixelFormat::Yuv422 => track(
                &mut self.tracker,
                &Packed::new(image, width, height, 2),
                &mut report,
            ),
            PixelFormat::Rgb565 => track(
                &mut self.tracker,
                &Rgb565::new(image, width, height),
                &mut report,
            ),
            // Raw Bayer data counts as brightness, like the viewer shows it.
            _ => track(
                &mut self.tracker,
                &Packed::new(image, width, height, 1),
                &mut report,
            ),
        };

        report.detected = summary.detected;
        report.matched = summary.matched;
        report.flow_us = elapsed_us(started);
        report
    }
}

/// Runs the tracker over one frame and collects the matches into `report`.
fn track(tracker: &mut Tracker<'_>, image: &impl Luma, report: &mut flow::Report) -> Summary {
    tracker.update(image, &Params::default(), |flow: Flow| {
        // A full report keeps the first matches; `matched` still counts all.
        let _ = report.push(Vector {
            id: flow.id,
            x: flow.x,
            y: flow.y,
            dx: flow.dx,
            dy: flow.dy,
        });
    })
}

/// Returns the microseconds since `started`, saturated.
fn elapsed_us(started: Instant) -> u32 {
    u32::try_from(started.elapsed().as_micros()).unwrap_or(u32::MAX)
}

/// Zeroes the analysis memory and returns it. Call it once.
fn memory() -> &'static mut Memory {
    let memory = core::ptr::addr_of_mut!(MEMORY).cast::<Memory>();
    // SAFETY: `start` calls this once, so nothing else refers to MEMORY. Memory holds only
    // integers, for which zero bytes are valid, so it is initialized afterwards.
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
) -> Result<motion::Report, Error> {
    let mut regions = Regions::default();
    let found = detector.update(image, |x, y| {
        // At most 80 × 60 blocks: both fit a byte.
        regions.add_block(x as u8, y as u8);
    })?;
    regions.consolidate();

    let (width, height) = size.dimensions();
    Ok(motion::Report {
        columns: width.div_ceil(8),
        rows: height.div_ceil(8),
        changed: u16::try_from(found.changed).unwrap_or(u16::MAX),
        brightness_shift: found.brightness_shift,
        analysis_us: 0,
        has_reference: found.has_reference,
        regions,
    })
}
