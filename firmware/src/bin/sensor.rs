//! V2 sensor bench of `direct-dct-tracking/docs/design/vo-design.md`: frame rate, byte count
//! and row timing per mode and sensor clock (E1), exposure and gain against the flash LED at
//! 25 % (E4), LED PWM ripple (E5), and frames for the Bayer order (E3).
//!
//! Bench only: no host link, no commands. Results go out as text over UART0 at the
//! bootloader's 115200 baud with `esp-println`, lines starting with `V2,`. Frames go out as
//! hex between `V2,dump,...` and `V2,enddump`. The streaming `firmware` binary is unchanged.
//!
//! ```mermaid
//! flowchart LR
//!     M[per mode: format, size, clock] --> V[VSYNC edges, CCOUNT]
//!     M --> S[byte stream: frame means, row sums, descriptor times]
//!     S --> D[hex dumps]
//!     M --> E[exposure x gain sweep, LED 25 % and off]
//!     M --> R[row-mean ripple, LED off / 5 kHz / 40 kHz]
//! ```
//!
//! Frames come from the continuous byte stream: capture starts at the end of a `VSYNC` pulse,
//! and frame `k` is bytes `k * len .. (k + 1) * len`. The `VSYNC` count during the stream
//! checks that no byte got lost.

#![no_std]
#![no_main]

use core::fmt::Write as _;

use esp_backtrace as _;
use esp_hal::clock::CpuClock;
use esp_hal::delay::Delay;
use esp_hal::gpio::{DriveMode, Input, InputConfig, Level, Output, OutputConfig};
use esp_hal::i2c::master::{Config as I2cConfig, I2c};
use esp_hal::ledc::channel::{self, Channel, ChannelIFace};
use esp_hal::ledc::timer::{self, TimerIFace};
use esp_hal::ledc::{HighSpeed, LSGlobalClkSource, Ledc, LowSpeed};
use esp_hal::main;
use esp_hal::time::Rate;
use esp_hal::xtensa_lx::timer::get_cycle_count;
use esp_println::println;
use firmware::camera::{Capture, Pins};
use ov3660::{Config, FrameSize, Ov3660, PixelFormat, Pll};

esp_bootloader_esp_idf::esp_app_desc!();

/// The `XCLK` frequency fed to the sensor, as in the streaming firmware.
const XCLK_HZ: u32 = 20_000_000;

/// CPU cycles per microsecond.
const CYCLES_PER_US: u32 = 240;

/// `VSYNC` periods per mode for the frame rate (the milestone asks for 1,000). The build
/// variable `SENSOR_QUICK` lowers it to 30 for a smoke test.
const VSYNC_FRAMES: u32 = if option_env!("SENSOR_QUICK").is_some() { 30 } else { 1000 };

/// Flash LED duty during captures, in percent (the user asked for a quarter).
const LED_PCT: u8 = 25;

/// Largest frame in bytes: QVGA at one byte per pixel.
const MAX_FRAME: usize = 320 * 240;

/// Largest frame height in rows.
const MAX_ROWS: usize = 240;

/// Descriptor completions stamped per stream.
const STAMPS: usize = 96;

/// The frame buffer for dumps.
static mut FRAME: [u8; MAX_FRAME] = [0; MAX_FRAME];

/// Frames whose row sums [`stream`] keeps.
const ROW_FRAMES: usize = 16;

/// Row sums of the first [`ROW_FRAMES`] frames of the last [`stream`]. Only [`stream`] writes
/// it and only [`ripple`] reads it, both on the one core that runs `main`.
static mut ROWS: [[u32; MAX_ROWS]; ROW_FRAMES] = [[0; MAX_ROWS]; ROW_FRAMES];

/// The sensor on the board's I2C bus.
type Sensor<'d> = Ov3660<I2c<'d, esp_hal::Blocking>>;

/// One capture mode.
#[derive(Clone, Copy)]
struct Mode {
    /// Short name printed in every line.
    name: &'static str,
    /// Pixel format.
    format: PixelFormat,
    /// Frame size.
    size: FrameSize,
    /// `true` for `Pll::JPEG_20MHZ` (50 MHz `SYSCLK`), `false` for the vendor clock.
    fast: bool,
    /// Value written to the ISP format mux `0x501F` after the format, if any. The driver's
    /// raw table writes 0x00 (ISP YUV); 0x03 is ISP raw after defect correction and 0x04
    /// raw from the sensor in the OV5640 family.
    mux: Option<u8>,
}

/// The modes of E1, in run order.
const MODES: [Mode; 11] = [
    Mode { name: "y8_qqvga_default", format: PixelFormat::Grayscale, size: FrameSize::Qqvga, fast: false, mux: None },
    Mode { name: "y8_qqvga_50mhz", format: PixelFormat::Grayscale, size: FrameSize::Qqvga, fast: true, mux: None },
    Mode { name: "y8_qvga_default", format: PixelFormat::Grayscale, size: FrameSize::Qvga, fast: false, mux: None },
    Mode { name: "y8_qvga_50mhz", format: PixelFormat::Grayscale, size: FrameSize::Qvga, fast: true, mux: None },
    Mode { name: "raw_qvga_default", format: PixelFormat::Raw, size: FrameSize::Qvga, fast: false, mux: None },
    Mode { name: "raw_qvga_50mhz", format: PixelFormat::Raw, size: FrameSize::Qvga, fast: true, mux: None },
    Mode { name: "raw_qqvga_50mhz", format: PixelFormat::Raw, size: FrameSize::Qqvga, fast: true, mux: None },
    Mode { name: "raw03_qvga_default", format: PixelFormat::Raw, size: FrameSize::Qvga, fast: false, mux: Some(3) },
    Mode { name: "raw03_qvga_50mhz", format: PixelFormat::Raw, size: FrameSize::Qvga, fast: true, mux: Some(3) },
    Mode { name: "raw04_qvga_50mhz", format: PixelFormat::Raw, size: FrameSize::Qvga, fast: true, mux: Some(4) },
    Mode { name: "raw03_qqvga_50mhz", format: PixelFormat::Raw, size: FrameSize::Qqvga, fast: true, mux: Some(3) },
];

/// The flash LED channel and its two PWM timers.
struct Led<'a> {
    /// LEDC low-speed channel 1 on GPIO4.
    channel: Channel<'a, LowSpeed>,
    /// 5 kHz, as in the streaming firmware.
    slow: &'a dyn TimerIFace<LowSpeed>,
    /// 40 kHz, the design's first fix for ripple.
    fast: &'a dyn TimerIFace<LowSpeed>,
}

impl Led<'_> {
    /// Lights the LED at `pct` percent on the 40 kHz timer if `fast`, else on 5 kHz.
    fn set(&mut self, pct: u8, fast: bool) {
        let timer = if fast { self.fast } else { self.slow };
        self.channel
            .configure(channel::config::Config { timer, duty_pct: pct, drive_mode: DriveMode::PushPull })
            .expect("LEDC accepts a duty of at most 100 %");
    }
}

/// What one stream of frames measured.
struct Stream {
    /// Sum of all bytes per frame, for up to 32 frames.
    sums: [u32; 32],
    /// Bytes equal to 255 in the last frame.
    saturated: u32,
    /// Per row: sum over frames of the row mean, in 1/W units (row sums).
    row_s1: [u64; MAX_ROWS],
    /// Per row: sum over frames of the squared row sum.
    row_s2: [u64; MAX_ROWS],
    /// Byte sums of the four Bayer phases (row parity * 2 + column parity) in the last frame.
    phases: [u32; 4],
    /// `CCOUNT` of each descriptor completion in the first frame, relative to the start.
    stamps: [u32; STAMPS],
    /// Stream byte position at each stamp.
    stamp_bytes: [u32; STAMPS],
    /// Stamps used.
    stamp_count: usize,
    /// `VSYNC` rising edges seen while streaming, and the stream bytes at the first and last.
    vsync: (u32, u32, u32),
    /// `false` if the stream timed out.
    complete: bool,
}

#[main]
fn main() -> ! {
    let p = esp_hal::init(esp_hal::Config::default().with_cpu_clock(CpuClock::max()));
    let mut delay = Delay::new();
    let _red = Output::new(p.GPIO33, Level::High, OutputConfig::default());
    let _pwdn = Output::new(p.GPIO32, Level::Low, OutputConfig::default());

    let mut ledc = Ledc::new(p.LEDC);
    ledc.set_global_slow_clock(LSGlobalClkSource::APBClk);
    let mut hstimer = ledc.timer::<HighSpeed>(timer::Number::Timer0);
    hstimer
        .configure(timer::config::Config {
            duty: timer::config::Duty::Duty2Bit,
            clock_source: timer::HSClockSource::APBClk,
            frequency: Rate::from_hz(XCLK_HZ),
        })
        .expect("the XCLK timer configures");
    let mut xclk = ledc.channel(channel::Number::Channel0, p.GPIO0);
    xclk.configure(channel::config::Config { timer: &hstimer, duty_pct: 50, drive_mode: DriveMode::PushPull })
        .expect("the XCLK channel configures");
    delay.delay_millis(20);

    let mut slow = ledc.timer::<LowSpeed>(timer::Number::Timer0);
    slow.configure(timer::config::Config {
        duty: timer::config::Duty::Duty8Bit,
        clock_source: timer::LSClockSource::APBClk,
        frequency: Rate::from_khz(5),
    })
    .expect("the 5 kHz timer configures");
    let mut fast = ledc.timer::<LowSpeed>(timer::Number::Timer1);
    fast.configure(timer::config::Config {
        duty: timer::config::Duty::Duty8Bit,
        clock_source: timer::LSClockSource::APBClk,
        frequency: Rate::from_khz(40),
    })
    .expect("the 40 kHz timer configures");
    let mut led = Led { channel: ledc.channel(channel::Number::Channel1, p.GPIO4), slow: &slow, fast: &fast };
    led.set(0, false);

    let i2c = I2c::new(p.I2C0, I2cConfig::default().with_frequency(Rate::from_khz(100)))
        .expect("I2C configures")
        .with_sda(p.GPIO26)
        .with_scl(p.GPIO27);
    let mut sensor = Ov3660::new(i2c);
    let config = Config {
        format: PixelFormat::Grayscale,
        frame_size: FrameSize::Qqvga,
        xclk_hz: XCLK_HZ,
        ..Config::default()
    };
    if let Err(e) = sensor.init(&config, &mut delay) {
        println!("V2,error,init,{e:?}");
    }

    let pins = Pins {
        data: [
            Input::new(p.GPIO5, InputConfig::default()),
            Input::new(p.GPIO18, InputConfig::default()),
            Input::new(p.GPIO19, InputConfig::default()),
            Input::new(p.GPIO21, InputConfig::default()),
            Input::new(p.GPIO36, InputConfig::default()),
            Input::new(p.GPIO39, InputConfig::default()),
            Input::new(p.GPIO34, InputConfig::default()),
            Input::new(p.GPIO35, InputConfig::default()),
        ],
        pclk: Input::new(p.GPIO22, InputConfig::default()),
        href: Input::new(p.GPIO23, InputConfig::default()),
        vsync: Input::new(p.GPIO25, InputConfig::default()),
    };
    let mut capture = Capture::new(p.I2S0, pins);
    // SAFETY: main runs once and is the only user of FRAME.
    let frame = unsafe { &mut *core::ptr::addr_of_mut!(FRAME) };

    println!("V2 sensor bench: xclk={XCLK_HZ} led_pct={LED_PCT} vsync_frames={VSYNC_FRAMES}");
    let mut bench = Bench { sensor: &mut sensor, capture: &mut capture, led: &mut led, delay, frame };
    bench.run();
    println!("V2 done");
    loop {
        core::hint::spin_loop();
    }
}

/// Everything the experiments use.
struct Bench<'a, 'd> {
    /// The sensor.
    sensor: &'a mut Sensor<'d>,
    /// The I2S camera receiver.
    capture: &'a mut Capture<'d>,
    /// The flash LED.
    led: &'a mut Led<'d>,
    /// Blocking delay.
    delay: Delay,
    /// Frame buffer for dumps.
    frame: &'a mut [u8; MAX_FRAME],
}

impl Bench<'_, '_> {
    /// Runs E1 per mode, the dumps, then E4 and E5 in the 50 MHz QVGA modes.
    fn run(&mut self) {
        self.led.set(LED_PCT, false);
        println!("V2,e1,mode,fps_x1000,period_min_us,period_max_us,vsync_high_us,bytes_per_vsync,expected,first_stamp_us,last_stamp_us,stream_bytes_per_ms,mean");
        for mode in MODES {
            self.e1(mode);
        }

        self.dumps();
        for mode in [MODES[3], MODES[0]] {
            self.e4(mode);
        }

        self.e4_latency(MODES[0]);
        self.e4_latency(MODES[3]);
        self.e5(MODES[3]);
        self.led.set(0, false);
    }

    /// Selects a mode with automatic exposure and gain, and waits for them to settle.
    fn select(&mut self, mode: Mode) {
        let result = self
            .sensor
            .set_frame_size(mode.size)
            .and_then(|()| self.sensor.set_pixel_format(mode.format))
            .and_then(|()| if mode.fast { self.sensor.set_pll(Pll::JPEG_20MHZ) } else { Ok(()) })
            .and_then(|()| mode.mux.map_or(Ok(()), |v| self.sensor.write_register(0x501F, v)))
            .and_then(|()| self.sensor.set_auto_exposure(true))
            .and_then(|()| self.sensor.set_auto_gain(true));
        if let Err(e) = result {
            println!("V2,error,{},{e:?}", mode.name);
        }

        self.delay.delay_millis(1500);
    }

    /// E1: frame period from `VSYNC`, bytes per frame and row timing from the stream.
    fn e1(&mut self, mode: Mode) {
        self.select(mode);
        let (w, h) = mode.size.dimensions();
        let len = usize::from(w) * usize::from(h);
        let Some(v) = vsync_periods(self.capture, VSYNC_FRAMES) else {
            println!("V2,e1,{},no vsync", mode.name);
            return;
        };

        let s = stream(self.capture, len, usize::from(w), 8, None);
        let per_vsync = if s.vsync.0 > 1 { (s.vsync.2 - s.vsync.1) / (s.vsync.0 - 1) } else { 0 };
        let last = s.stamp_count.saturating_sub(1);
        let (t0, t1) = (s.stamps[0], s.stamps[last]);
        let rate = u64::from(s.stamp_bytes[last] - s.stamp_bytes[0]) * u64::from(CYCLES_PER_US) * 1000
            / u64::from((t1 - t0).max(1));
        println!(
            "V2,e1,{},{},{},{},{},{per_vsync},{len},{},{},{rate},{}{}",
            mode.name,
            v.fps_x1000,
            v.min / CYCLES_PER_US,
            v.max / CYCLES_PER_US,
            v.high / CYCLES_PER_US,
            t0 / CYCLES_PER_US,
            t1 / CYCLES_PER_US,
            s.sums[7] / u32::try_from(len).unwrap_or(1),
            if s.complete { "" } else { ",INCOMPLETE" },
        );
    }

    /// Dumps one frame per mode for the host: integrity at 50 MHz and the Bayer order (raw
    /// against RGB565 of the same scene).
    fn dumps(&mut self) {
        let rgb = Mode { name: "rgb565_qqvga_default", format: PixelFormat::Rgb565, size: FrameSize::Qqvga, fast: false, mux: None };
        for mode in [MODES[0], MODES[1], MODES[3], MODES[5], MODES[8], MODES[9], MODES[10], rgb] {
            self.select(mode);
            let (w, h) = mode.size.dimensions();
            let bpp = if mode.format == PixelFormat::Rgb565 { 2 } else { 1 };
            let len = usize::from(w) * usize::from(h) * bpp;
            let s = stream(self.capture, len, usize::from(w) * bpp, 4, Some(&mut self.frame[..len]));
            println!("V2,dump,{},{w},{h},{bpp},{}", mode.name, if s.complete { "ok" } else { "INCOMPLETE" });
            dump(&self.frame[..len]);
            println!("V2,enddump");
        }
    }

    /// E4: frame mean and saturation over exposure and gain, LED at 25 % and off.
    fn e4(&mut self, mode: Mode) {
        self.select(mode);
        let (w, h) = mode.size.dimensions();
        let len = usize::from(w) * usize::from(h);
        self.manual(43, 16);
        println!("V2,e4,mode,led_pct,gain_x16,exposure_lines,mean_x100,saturated_permille,phase_means");
        for (led, gains) in [(LED_PCT, &[16_u16, 32, 64, 128][..]), (0, &[128][..])] {
            self.led.set(led, false);
            for &gain in gains {
                for lines in [11_u16, 22, 43, 65, 87, 130, 174, 217] {
                    self.manual(lines, gain);
                    let s = stream(self.capture, len, usize::from(w), 6, None);
                    let mean_x100 = u64::from(s.sums[5]) * 100 / u64::try_from(len).unwrap_or(1);
                    let quarter = u32::try_from(len / 4).unwrap_or(1);
                    println!(
                        "V2,e4,{},{led},{gain},{lines},{mean_x100},{},{}/{}/{}/{}",
                        mode.name,
                        u64::from(s.saturated) * 1000 / u64::try_from(len).unwrap_or(1),
                        s.phases[0] / quarter,
                        s.phases[1] / quarter,
                        s.phases[2] / quarter,
                        s.phases[3] / quarter,
                    );
                }
            }
        }

        self.led.set(LED_PCT, false);
    }

    /// E4 latency: frame means of 28 consecutive frames; the exposure goes from 22 to 174
    /// lines when frame 3 completes and back to 22 when frame 15 completes.
    fn e4_latency(&mut self, mode: Mode) {
        self.select(mode);
        let (w, h) = mode.size.dimensions();
        let len = usize::from(w) * usize::from(h);
        self.manual(22, 64);
        let _ = stream(self.capture, len, usize::from(w), 8, None);
        let sensor = &mut *self.sensor;
        let mut hook = |frame: usize| {
            let lines = match frame {
                3 => 174,
                15 => 22,
                _ => return,
            };
            let _ = sensor.set_manual_exposure(lines);
        };
        let s = stream_with(self.capture, len, usize::from(w), 28, None, &mut hook);
        let mut line = heapless_line();
        for sum in &s.sums[..28] {
            let _ = write!(line, "{},", u64::from(*sum) * 100 / u64::try_from(len).unwrap_or(1));
        }
        let done = if s.complete { "ok" } else { "INCOMPLETE" };
        println!("V2,e4_latency,{},writes after frames 3 (22->174) and 15 (174->22),{done},vsyncs={},means_x100={}", mode.name, s.vsync.0, line.as_str());
    }

    /// E5: temporal ripple of the row means over 16 frames, LED off, 5 kHz and 40 kHz.
    fn e5(&mut self, mode: Mode) {
        self.select(mode);
        let (w, h) = mode.size.dimensions();
        let len = usize::from(w) * usize::from(h);
        println!("V2,e5,mode,led,exposure_lines,gain_x16,mean_x100,frame_flicker_ppm,row_band_ppm,row_ripple_ppm");
        for (name, pct, fast) in [("off", 0, false), ("5khz", LED_PCT, false), ("40khz", LED_PCT, true)] {
            self.led.set(pct, fast);
            for lines in [22_u16, 43, 87, 130, 174, 217] {
                self.manual(lines, 64);
                let s = stream(self.capture, len, usize::from(w), ROW_FRAMES, None);
                let (flicker, bands, rows, mean_x100) = ripple(usize::from(w), usize::from(h));
                let done = if s.complete { "" } else { ",INCOMPLETE" };
                println!("V2,e5,{},{name},{lines},64,{mean_x100},{flicker},{bands},{rows}{done}", mode.name);
            }
        }

        self.led.set(LED_PCT, false);
    }

    /// Turns automatic exposure and gain off and sets both.
    fn manual(&mut self, lines: u16, gain: u16) {
        let result = self
            .sensor
            .set_auto_exposure(false)
            .and_then(|()| self.sensor.set_auto_gain(false))
            .and_then(|()| self.sensor.set_manual_gain(gain))
            .and_then(|()| self.sensor.set_manual_exposure(lines));
        if let Err(e) = result {
            println!("V2,error,manual {lines} {gain},{e:?}");
        }
    }
}

/// A small text buffer.
fn heapless_line() -> Line {
    Line { bytes: [0; 256], len: 0 }
}

/// A fixed text buffer for one output line.
struct Line {
    /// The text.
    bytes: [u8; 256],
    /// Bytes in use.
    len: usize,
}

impl Line {
    /// Returns the text.
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len]).unwrap_or("")
    }
}

impl core::fmt::Write for Line {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let end = self.len + s.len();
        let slot = self.bytes.get_mut(self.len..end).ok_or(core::fmt::Error)?;
        slot.copy_from_slice(s.as_bytes());
        self.len = end;
        Ok(())
    }
}

/// `VSYNC` statistics in cycles.
struct Vsync {
    /// Mean frame rate in 1/1000 frames per second.
    fps_x1000: u32,
    /// Shortest period.
    min: u32,
    /// Longest period.
    max: u32,
    /// Width of the last high pulse.
    high: u32,
}

/// Times `frames` `VSYNC` periods in a tight loop. `None` if no edge comes within 2 s.
fn vsync_periods(capture: &Capture<'_>, frames: u32) -> Option<Vsync> {
    let limit = 2 * 240_000_000;
    let mut last_rise = wait_edge(capture, true, limit)?;
    // CCOUNT wraps after 17.9 s: sum the periods, not the span.
    let mut total = 0_u64;
    let (mut min, mut max, mut high) = (u32::MAX, 0, 0);
    for _ in 0..frames {
        let fall = wait_edge(capture, false, limit)?;
        high = fall.wrapping_sub(last_rise);
        let rise = wait_edge(capture, true, limit)?;
        let period = rise.wrapping_sub(last_rise);
        (min, max, last_rise) = (min.min(period), max.max(period), rise);
        total += u64::from(period);
    }

    let fps_x1000 = u32::try_from(u64::from(frames) * 240_000_000_000 / total.max(1)).unwrap_or(0);
    Some(Vsync { fps_x1000, min, max, high })
}

/// Waits until `VSYNC` changes to `level` and returns the `CCOUNT` then; `None` after
/// `limit` cycles.
fn wait_edge(capture: &Capture<'_>, level: bool, limit: u32) -> Option<u32> {
    let start = get_cycle_count();
    while capture.vsync() == level {
        if get_cycle_count().wrapping_sub(start) > limit {
            return None;
        }
    }

    while capture.vsync() != level {
        if get_cycle_count().wrapping_sub(start) > limit {
            return None;
        }
    }

    Some(get_cycle_count())
}

/// Waits for the end of the next `VSYNC` pulse, for at most 1 s.
fn wait_vsync_end(capture: &Capture<'_>) {
    let _ = wait_edge(capture, true, 240_000_000);
    let _ = wait_edge(capture, false, 240_000_000);
}

/// Streams `frames` frames of `len` bytes from the end of the next `VSYNC` pulse, with
/// `width` bytes per row. Copies frame `frames - 1` into `copy` if given.
fn stream(capture: &mut Capture<'_>, len: usize, width: usize, frames: usize, copy: Option<&mut [u8]>) -> Stream {
    stream_with(capture, len, width, frames, copy, &mut |_| {})
}

/// [`stream`] that calls `hook` with the index of each frame when its last byte arrives.
fn stream_with(
    capture: &mut Capture<'_>,
    len: usize,
    width: usize,
    frames: usize,
    mut copy: Option<&mut [u8]>,
    hook: &mut dyn FnMut(usize),
) -> Stream {
    let mut s = Stream {
        sums: [0; 32],
        saturated: 0,
        row_s1: [0; MAX_ROWS],
        row_s2: [0; MAX_ROWS],
        phases: [0; 4],
        stamps: [0; STAMPS],
        stamp_bytes: [0; STAMPS],
        stamp_count: 0,
        vsync: (0, 0, 0),
        complete: false,
    };
    let total = len * frames;
    let last_start = total - len;
    let (mut pos, mut column, mut row, mut row_sum) = (0_usize, 0_usize, 0_usize, 0_u32);
    let mut frame_sum = 0_u32;
    wait_vsync_end(capture);
    capture.start();
    let start = get_cycle_count();
    let mut high = false;
    while pos < total {
        if get_cycle_count().wrapping_sub(start) > 2 * 240_000_000 {
            capture.stop();
            return s;
        }

        let level = capture.vsync();
        if level && !high {
            s.vsync.0 += 1;
            if s.vsync.0 == 1 {
                s.vsync.1 = capture.bytes;
            }
            s.vsync.2 = capture.bytes;
        }
        high = level;

        capture.poll(|bytes| {
            if pos < len && s.stamp_count < STAMPS {
                s.stamps[s.stamp_count] = get_cycle_count().wrapping_sub(start);
                s.stamp_bytes[s.stamp_count] = u32::try_from(pos).unwrap_or(0);
                s.stamp_count += 1;
            }

            for &b in bytes {
                if pos >= total {
                    return true;
                }

                if pos >= last_start {
                    if let Some(out) = copy.as_deref_mut() {
                        out[pos - last_start] = b;
                    }
                    if b == 255 {
                        s.saturated += 1;
                    }
                    s.phases[(row & 1) * 2 + (column & 1)] += u32::from(b);
                }

                row_sum += u32::from(b);
                pos += 1;
                column += 1;
                if column == width {
                    frame_sum += row_sum;
                    let frame = pos / len - usize::from(pos % len == 0);
                    if frame < ROW_FRAMES {
                        // SAFETY: only this function writes ROWS, and no reference to it lives.
                        unsafe { (*core::ptr::addr_of_mut!(ROWS))[frame][row] = row_sum };
                    }
                    let r = u64::from(row_sum);
                    s.row_s1[row] += r;
                    s.row_s2[row] += r * r;
                    (column, row_sum) = (0, 0);
                    row += 1;
                    if row * width == len {
                        s.sums[(pos / len - 1).min(31)] = frame_sum;
                        hook(pos / len - 1);
                        (row, frame_sum) = (0, 0);
                    }
                }
            }

            false
        });
    }

    capture.stop();
    s.complete = true;
    s
}

/// E5 metrics over the [`ROW_FRAMES`] frames of the last stream, each in ppm of the mean:
/// the temporal deviation of the frame mean (flicker), the median over rows of the temporal
/// deviation of the frame-normalized row mean (bands, mains), and the median over rows of the
/// temporal deviation of its second difference across rows (row-to-row ripple, the PWM
/// signature). Also returns the mean times 100.
fn ripple(w: usize, h: usize) -> (u32, u32, u32, u32) {
    // SAFETY: stream wrote ROWS before, and no mutable reference to it lives.
    let rows = unsafe { &*core::ptr::addr_of!(ROWS) };
    let n = ROW_FRAMES as f32;
    let mut frame_means = [0.0_f32; ROW_FRAMES];
    let mut norm = [[0.0_f32; MAX_ROWS]; ROW_FRAMES];
    for f in 0..ROW_FRAMES {
        let total: u32 = rows[f][..h].iter().sum();
        frame_means[f] = total as f32 / (w * h) as f32;
        for r in 0..h {
            norm[f][r] = rows[f][r] as f32 / w as f32 / frame_means[f].max(1e-3);
        }
    }

    let mean = frame_means.iter().sum::<f32>() / n;
    let flicker = deviation(&frame_means) / mean.max(1e-3);
    let mut bands = [0.0_f32; MAX_ROWS];
    let mut ripple = [0.0_f32; MAX_ROWS];
    for r in 1..h - 1 {
        let column: [f32; ROW_FRAMES] = core::array::from_fn(|f| norm[f][r]);
        let second: [f32; ROW_FRAMES] =
            core::array::from_fn(|f| norm[f][r] - 0.5 * (norm[f][r - 1] + norm[f][r + 1]));
        bands[r] = deviation(&column);
        ripple[r] = deviation(&second);
    }

    let ppm = |v: f32| (v * 1e6) as u32;
    (ppm(flicker), ppm(median(&mut bands[1..h - 1])), ppm(median(&mut ripple[1..h - 1])), (mean * 100.0) as u32)
}

/// Standard deviation of `v`.
fn deviation(v: &[f32]) -> f32 {
    let n = v.len() as f32;
    let m = v.iter().sum::<f32>() / n;
    sqrt(v.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / n)
}

/// Median of `v`; sorts it.
fn median(v: &mut [f32]) -> f32 {
    v.sort_unstable_by(f32::total_cmp);
    v[v.len() / 2]
}

/// `sqrt(x)` for `x >= 0` by Newton from a bit-level first guess.
fn sqrt(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }

    let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1fc0_0000);
    for _ in 0..4 {
        y = 0.5 * (y + x / y);
    }
    y
}

/// Prints `bytes` as hex, 64 bytes per line.
fn dump(bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut line = [0_u8; 128];
    for chunk in bytes.chunks(64) {
        for (i, &b) in chunk.iter().enumerate() {
            line[2 * i] = HEX[usize::from(b >> 4)];
            line[2 * i + 1] = HEX[usize::from(b & 15)];
        }
        println!("D,{}", core::str::from_utf8(&line[..2 * chunk.len()]).unwrap_or(""));
    }
}
