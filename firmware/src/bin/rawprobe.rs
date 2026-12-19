//! Raw Bayer probe for `direct-dct-tracking/docs/experiments/005-raw-bayer.md`: an interactive
//! register console over UART0 at 1.5 Mbaud, for finding and checking the OV3660 raw output.
//!
//! Bench only. One command per line, answers end with `OK` or `ERR`:
//!
//! - `w AAAA VV`: write register `AAAA` (hex) with `VV` (hex).
//! - `r AAAA`: read a register.
//! - `m F S P`: driver mode: format `F` (0 JPEG, 1 YUV, 2 Y8, 3 RGB565, 4 raw), frame size
//!   index `S` (`FrameSize::ALL`), `P` 1 for `Pll::JPEG_20MHZ` (50 MHz `SYSCLK`); AE and AGC on.
//! - `t`: timing over 4 frames: `VSYNC` period, `HREF` lines per frame, `HREF` high and period.
//! - `c N [SKIP]`: skips `SKIP` bytes (default 0) after the end of a `VSYNC` pulse, captures
//!   the next `N` and sends them as `BIN N`, a newline and the raw bytes; then the stream
//!   positions of the `VSYNC` rising edges. Two calls with `SKIP` 0 and half a frame give a
//!   frame larger than the buffer (raw HVGA, 153,600 B) from two frames of a still scene.
//! - `k W N A`: captures one frame of `W`-byte lines and reduces it while it streams in, as
//!   the VO's core 0 will, then sends `N` result bytes like `c`. `A` 0 keeps the green sites
//!   of a BGGR mosaic (`W / 2` per line: `Gb` on even lines, `Gr` on odd ones), 1 averages
//!   them to the green plane `(p[2y][2x+1] + p[2y+1][2x] + 1) / 2`, 2 averages 2 x 2 blocks
//!   (`(sum + 2) / 4`, for Y8). Used by `direct-dct-tracking`'s `vo-sim desk`.
//! - `l P`: flash LED duty in percent.
//! - `o H V`: orientation, `H` 1 mirrors, `V` 1 flips.
//! - `p 0|1`: test pattern off or on.
//! - `e LINES GAIN`: AE and AGC off with manual exposure and gain; `e 0 0` turns both on.

#![no_std]
#![no_main]

use core::ptr::read_volatile;

use esp_backtrace as _;
use esp_hal::Blocking;
use esp_hal::clock::CpuClock;
use esp_hal::delay::Delay;
use esp_hal::gpio::{DriveMode, Input, InputConfig, Level, Output, OutputConfig};
use esp_hal::i2c::master::{Config as I2cConfig, I2c};
use esp_hal::ledc::channel::{self, Channel, ChannelIFace};
use esp_hal::ledc::timer::{self, TimerIFace};
use esp_hal::ledc::{HighSpeed, LSGlobalClkSource, Ledc, LowSpeed};
use esp_hal::main;
use esp_hal::time::Rate;
use esp_hal::uart::{Config as UartConfig, Uart};
use esp_hal::xtensa_lx::timer::get_cycle_count;
use firmware::camera::{Capture, Pins};
use ov3660::{Config, FrameSize, Orientation, Ov3660, PixelFormat, Pll};

esp_bootloader_esp_idf::esp_app_desc!();

/// The `XCLK` frequency fed to the sensor.
const XCLK_HZ: u32 = 20_000_000;

/// Capture buffer size in bytes.
const BUFFER: usize = 120 * 1024;

/// The capture buffer.
static mut FRAME: [u8; BUFFER] = [0; BUFFER];

/// `GPIO_IN_REG`: levels of GPIO0 to GPIO31.
const GPIO_IN: *const u32 = 0x3FF4_403C as *const u32;

/// `HREF` on GPIO23.
const HREF_BIT: u32 = 1 << 23;

/// `VSYNC` on GPIO25.
const VSYNC_BIT: u32 = 1 << 25;

/// One second in CPU cycles.
const SECOND: u32 = 240_000_000;

/// Output text on the UART.
struct Out<'d>(Uart<'d, Blocking>);

impl core::fmt::Write for Out<'_> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.bytes(s.as_bytes());
        Ok(())
    }
}

impl Out<'_> {
    /// Writes every byte.
    fn bytes(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            match self.0.write(data) {
                Ok(n) => data = &data[n..],
                Err(_) => return,
            }
        }
    }
}

/// Reads the input levels of GPIO0 to GPIO31.
fn gpio_in() -> u32 {
    // SAFETY: GPIO_IN_REG is a read-only register of the GPIO peripheral.
    unsafe { read_volatile(GPIO_IN) }
}

/// Waits until `bit` reads `level`; returns the cycle count or `None` after one second.
fn wait(bit: u32, level: bool, start: u32) -> Option<u32> {
    loop {
        if (gpio_in() & bit != 0) == level {
            return Some(get_cycle_count());
        }
        if get_cycle_count().wrapping_sub(start) > SECOND {
            return None;
        }
    }
}

#[main]
fn main() -> ! {
    let p = esp_hal::init(esp_hal::Config::default().with_cpu_clock(CpuClock::max()));
    let mut delay = Delay::new();
    let _red = Output::new(p.GPIO33, Level::High, OutputConfig::default());
    let _pwdn = Output::new(p.GPIO32, Level::Low, OutputConfig::default());
    let uart = Uart::new(p.UART0, UartConfig::default().with_baudrate(1_500_000))
        .expect("UART configures")
        .with_tx(p.GPIO1)
        .with_rx(p.GPIO3);
    let mut out = Out(uart);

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
    let mut led: Channel<'_, LowSpeed> = ledc.channel(channel::Number::Channel1, p.GPIO4);
    let _ = led.configure(channel::config::Config { timer: &slow, duty_pct: 0, drive_mode: DriveMode::PushPull });

    let i2c = I2c::new(p.I2C0, I2cConfig::default().with_frequency(Rate::from_khz(100)))
        .expect("I2C configures")
        .with_sda(p.GPIO26)
        .with_scl(p.GPIO27);
    let mut sensor = Ov3660::new(i2c);
    let config = Config { format: PixelFormat::Grayscale, frame_size: FrameSize::Qqvga, xclk_hz: XCLK_HZ, ..Config::default() };
    let init = sensor.init(&config, &mut delay);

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

    use core::fmt::Write as _;
    let _ = writeln!(out, "RAWPROBE ready init={init:?}");
    let mut line = [0_u8; 64];
    let mut len = 0;
    loop {
        let mut byte = [0_u8; 1];
        if out.0.read_buffered(&mut byte).unwrap_or(0) == 0 {
            continue;
        }
        if byte[0] != b'\n' {
            if len < line.len() {
                line[len] = byte[0];
                len += 1;
            }
            continue;
        }

        let text = core::str::from_utf8(&line[..len]).unwrap_or("").trim();
        len = 0;
        let mut words = text.split_ascii_whitespace();
        let cmd = words.next().unwrap_or("");
        let hex = |w: Option<&str>| w.and_then(|s| u32::from_str_radix(s, 16).ok()).unwrap_or(0);
        let dec = |w: Option<&str>| w.and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
        let ok = match cmd {
            "w" => {
                let (a, v) = (hex(words.next()), hex(words.next()));
                sensor.write_register(a as u16, v as u8).is_ok()
            }
            "r" => {
                let a = hex(words.next());
                match sensor.read_register(a as u16) {
                    Ok(v) => {
                        let _ = writeln!(out, "R {a:04x} {v:02x}");
                        true
                    }
                    Err(_) => false,
                }
            }
            "m" => {
                let (f, s, fast) = (dec(words.next()), dec(words.next()), dec(words.next()));
                let format = PixelFormat::ALL[(f as usize).min(4)];
                let size = FrameSize::ALL[(s as usize).min(11)];
                sensor
                    .set_frame_size(size)
                    .and_then(|()| sensor.set_pixel_format(format))
                    .and_then(|()| if fast == 1 { sensor.set_pll(Pll::JPEG_20MHZ) } else { Ok(()) })
                    .and_then(|()| sensor.set_auto_exposure(true))
                    .and_then(|()| sensor.set_auto_gain(true))
                    .is_ok()
            }
            "e" => {
                let (lines, gain) = (dec(words.next()), dec(words.next()));
                if lines == 0 {
                    sensor.set_auto_exposure(true).and_then(|()| sensor.set_auto_gain(true)).is_ok()
                } else {
                    sensor
                        .set_auto_exposure(false)
                        .and_then(|()| sensor.set_auto_gain(false))
                        .and_then(|()| sensor.set_manual_gain(gain as u16))
                        .and_then(|()| sensor.set_manual_exposure(lines as u16))
                        .is_ok()
                }
            }
            "o" => {
                let (hmirror, vflip) = (dec(words.next()) == 1, dec(words.next()) == 1);
                sensor.set_orientation(Orientation { hmirror, vflip }).is_ok()
            }
            "p" => sensor.set_test_pattern(dec(words.next()) == 1).is_ok(),
            "l" => {
                let pct = dec(words.next()).min(100) as u8;
                led.configure(channel::config::Config { timer: &slow, duty_pct: pct, drive_mode: DriveMode::PushPull }).is_ok()
            }
            "t" => timing(&mut out),
            "g" => {
                let (mut h, mut v, mut k) = (0_u32, 0_u32, 0_u32);
                for _ in 0..1_000_000 {
                    let x = gpio_in();
                    h += (x >> 23) & 1;
                    v += (x >> 25) & 1;
                    k += (x >> 22) & 1;
                }
                let _ = writeln!(out, "G href={h} vsync={v} pclk={k} raw={:08x}", gpio_in());
                true
            }
            "c" => {
                let n = (dec(words.next()) as usize).min(BUFFER);
                let skip = dec(words.next()) as usize;
                capture_bytes(&mut capture, &mut out, &mut frame[..n], skip)
            }
            "k" => {
                let (w, n, how) = (dec(words.next()) as usize, dec(words.next()) as usize, dec(words.next()));
                let reduce = match how {
                    0 => Some(Reduce::GreenSites),
                    1 => Some(Reduce::GreenMean),
                    2 => Some(Reduce::Mean2x2),
                    _ => None,
                };
                match reduce {
                    Some(reduce) if (2..LINE).contains(&w) && w % 2 == 0 => {
                        capture_reduced(&mut capture, &mut out, &mut frame[..n.min(BUFFER)], w, reduce)
                    }
                    _ => false,
                }
            }
            _ => false,
        };
        let _ = writeln!(out, "{}", if ok { "OK" } else { "ERR" });
    }
}

/// Prints, for 4 frames, the `VSYNC` period (falling edge to falling edge: the pulse is low),
/// the `HREF` lines in the frame, and the `HREF` high time and period, in cycles.
fn timing(out: &mut Out<'_>) -> bool {
    use core::fmt::Write as _;
    let start = get_cycle_count();
    if wait(VSYNC_BIT, true, start).is_none() {
        return false;
    }
    let Some(mut v_fall) = wait(VSYNC_BIT, false, start) else { return false };
    for _ in 0..4 {
        let (mut lines, mut hi_min, mut hi_max, mut per_min, mut per_max) = (0_u32, u32::MAX, 0, u32::MAX, 0);
        let (mut rise_at, t0) = (0_u32, get_cycle_count());
        let mut prev = gpio_in();
        loop {
            let now = gpio_in();
            let t = get_cycle_count();
            if now & VSYNC_BIT == 0 && prev & VSYNC_BIT != 0 {
                let period = t.wrapping_sub(v_fall);
                v_fall = t;
                let _ = writeln!(out, "T vsync_cycles={period} lines={lines} href_hi={hi_min}..{hi_max} href_period={per_min}..{per_max}");
                break;
            }
            if now & HREF_BIT != 0 && prev & HREF_BIT == 0 {
                if lines > 0 {
                    let per = t.wrapping_sub(rise_at);
                    per_min = per_min.min(per);
                    per_max = per_max.max(per);
                }
                rise_at = t;
                lines += 1;
            }
            if now & HREF_BIT == 0 && prev & HREF_BIT != 0 && lines > 0 {
                let hi = t.wrapping_sub(rise_at);
                hi_min = hi_min.min(hi);
                hi_max = hi_max.max(hi);
            }
            prev = now;
            if t.wrapping_sub(t0) > SECOND {
                return false;
            }
        }
    }
    true
}

/// Captures `buf.len()` bytes from the end of a `VSYNC` pulse, sends them, and prints the
/// stream positions of the `VSYNC` rising edges seen meanwhile.
fn capture_bytes(capture: &mut Capture<'_>, out: &mut Out<'_>, buf: &mut [u8], mut skip: usize) -> bool {
    use core::fmt::Write as _;
    let start = get_cycle_count();
    if wait(VSYNC_BIT, true, start).is_none() || wait(VSYNC_BIT, false, start).is_none() {
        return false;
    }
    capture.start();
    let (mut pos, mut high) = (0_usize, false);
    let mut edges = [0_u32; 8];
    let mut edge_count = 0;
    let t0 = get_cycle_count();
    while pos < buf.len() {
        if get_cycle_count().wrapping_sub(t0) > 2 * SECOND {
            break;
        }
        let level = capture.vsync();
        if level && !high && edge_count < edges.len() {
            edges[edge_count] = capture.bytes;
            edge_count += 1;
        }
        high = level;
        capture.poll(|mut bytes| {
            let dropped = skip.min(bytes.len());
            skip -= dropped;
            bytes = &bytes[dropped..];
            let n = bytes.len().min(buf.len() - pos);
            buf[pos..pos + n].copy_from_slice(&bytes[..n]);
            pos += n;
            pos >= buf.len()
        });
    }
    capture.stop();
    let _ = writeln!(out, "BIN {pos}");
    out.bytes(&buf[..pos]);
    let _ = write!(out, "\nV");
    for e in &edges[..edge_count] {
        let _ = write!(out, " {e}");
    }
    let _ = writeln!(out);
    pos == buf.len()
}

/// Longest input line `k` accepts, in bytes.
const LINE: usize = 512;

// The last slot of `Reducer::above` carries a split pair's left pixel, so lines are shorter.
const _: () = assert!(LINE > 480);

/// How `k` reduces a frame while it streams in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reduce {
    /// The two green sites of each BGGR cell, unchanged.
    GreenSites,
    /// The mean of the two green sites of each BGGR cell.
    GreenMean,
    /// The mean of each 2 x 2 block.
    Mean2x2,
}

/// Captures one frame of `w`-byte lines from the end of a `VSYNC` pulse, reduces it into
/// `buf` as the bytes arrive, and sends `buf` like [`capture_bytes`].
fn capture_reduced(capture: &mut Capture<'_>, out: &mut Out<'_>, buf: &mut [u8], w: usize, reduce: Reduce) -> bool {
    use core::fmt::Write as _;
    let start = get_cycle_count();
    if wait(VSYNC_BIT, true, start).is_none() || wait(VSYNC_BIT, false, start).is_none() {
        return false;
    }
    let mut state = Reducer { w, reduce, above: [0; LINE], col: 0, row: 0, pos: 0 };
    capture.start();
    let t0 = get_cycle_count();
    while state.pos < buf.len() && get_cycle_count().wrapping_sub(t0) <= 2 * SECOND {
        capture.poll(|mut bytes| {
            // One line segment at a time, so the inner loops stay tight: the raw HVGA bus
            // brings 1,023 bytes every 82 µs.
            while !bytes.is_empty() && state.pos < buf.len() {
                let n = bytes.len().min(state.w - state.col);
                state.segment(&bytes[..n], buf);
                bytes = &bytes[n..];
                state.col += n;
                if state.col == state.w {
                    (state.col, state.row) = (0, state.row + 1);
                }
            }
            state.pos >= buf.len()
        });
    }
    let pos = state.pos;
    capture.stop();
    let _ = writeln!(out, "BIN {pos}");
    out.bytes(&buf[..pos]);
    let _ = writeln!(out, "\nV");
    pos == buf.len()
}

/// State of a streaming reduction.
struct Reducer {
    /// Input line length in bytes.
    w: usize,
    /// What to compute.
    reduce: Reduce,
    /// The last even line.
    above: [u8; LINE],
    /// Column of the next input byte.
    col: usize,
    /// Line of the next input byte.
    row: usize,
    /// Output bytes written.
    pos: usize,
}

impl Reducer {
    /// Reduces `seg`, the bytes of line `row` from column `col` on, into `out`. In RAM and
    /// without bounds checks in the loops: the raw HVGA bus brings 1,023 bytes every 82 µs.
    #[esp_hal::ram]
    fn segment(&mut self, seg: &[u8], out: &mut [u8]) {
        let (col, odd_row) = (self.col, self.row % 2 == 1);
        if !odd_row && self.reduce != Reduce::GreenSites {
            self.above[col..col + seg.len()].copy_from_slice(seg);
            return;
        }
        // First index in `seg` of the column that produces an output: green sites sit where
        // line + column is odd; the means fire on the odd line at its even (green) or odd
        // (second pixel of the pair) columns.
        let parity = match self.reduce {
            Reduce::GreenSites => usize::from(!odd_row),
            Reduce::GreenMean => 0,
            Reduce::Mean2x2 => 1,
        };
        let first = (parity + 2 - col % 2) % 2;
        let start = self.pos.min(out.len());
        let out = &mut out[start..];
        let inputs = seg.get(first..).unwrap_or_default().iter().step_by(2);
        let written = match self.reduce {
            Reduce::GreenSites => out.iter_mut().zip(inputs).map(|(o, &b)| *o = b).count(),
            Reduce::GreenMean => {
                let above = self.above[col + first + 1..].iter().step_by(2);
                out.iter_mut()
                    .zip(inputs.zip(above))
                    .map(|(o, (&b, &a))| *o = ((u16::from(a) + u16::from(b) + 1) / 2) as u8)
                    .count()
            }
            Reduce::Mean2x2 => {
                // At index 0 the pair's left pixel ended the previous segment.
                let carried = self.above[LINE - 1];
                let above = self.above[col + first - 1..].chunks_exact(2).map(|p| u16::from(p[0]) + u16::from(p[1]));
                out.iter_mut()
                    .zip(inputs.enumerate().zip(above))
                    .map(|(o, ((i, &b), a))| {
                        let k = first + 2 * i;
                        let left = if k == 0 { carried } else { seg[k - 1] };
                        *o = ((a + u16::from(left) + u16::from(b) + 2) / 4) as u8;
                    })
                    .count()
            }
        };
        self.pos += written;
        // A pair split across segments: keep its left pixel.
        if let Some(&last) = seg.last() {
            self.above[LINE - 1] = last;
        }
    }
}
