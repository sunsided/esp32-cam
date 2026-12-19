//! Streams JPEG images from the OV3660 of an AI-Thinker ESP32-CAM to the host.
//!
//! Pins from the AI-Thinker `camera_pins.h`: `XCLK` GPIO0, `SIOD` GPIO26, `SIOC` GPIO27,
//! `PWDN` GPIO32, `D0`..`D7` GPIO5, 18, 19, 21, 36, 39, 34, 35, `VSYNC` GPIO25, `HREF`
//! GPIO23, `PCLK` GPIO22. The red LED on GPIO33 (active low) toggles per image.

#![no_std]
#![no_main]

use cam_protocol::control::{Command, Settings};
use cam_protocol::jpeg::Assembler;
use cam_protocol::motion;
use cam_protocol::{Kind, MAX_IMAGE, RawHeader};
use esp_backtrace as _;
use esp_hal::clock::CpuClock;
use esp_hal::delay::Delay;
use esp_hal::gpio::{DriveMode, Input, InputConfig, Level, Output, OutputConfig};
use esp_hal::i2c::master::{Config as I2cConfig, I2c};
use esp_hal::ledc::channel::{self, ChannelHW, ChannelIFace};
use esp_hal::ledc::timer::{self, TimerIFace};
use esp_hal::ledc::{HighSpeed, LSGlobalClkSource, Ledc, LowSpeed};
use esp_hal::main;
use esp_hal::time::{Duration, Instant, Rate};
use esp_hal::uart::{Config as UartConfig, Uart};
use firmware::analysis;
use firmware::camera::{Capture, Pins};
use firmware::link::{BAUD, Link};
use ov3660::registers::{AecPkManual, IspControl01, PreIspTest};
use ov3660::{Config, Error, FrameSize, Interface, Ov3660, PixelFormat};

esp_bootloader_esp_idf::esp_app_desc!();

/// The `XCLK` frequency fed to the sensor.
const XCLK_HZ: u32 = 20_000_000;

/// The highest flash LED duty in percent. The LED has no thermal protection and gets hot
/// at full power.
const FLASH_MAX_PCT: u8 = 50;

/// PWM frequency of the breathing. Slow, so that even the faintest glow is a pulse of a few
/// microseconds, which the LED driver can switch; at 5 kHz such pulses stay dark.
const BREATH_HZ: u32 = 250;

/// The brightest point of the flash LED's breathing, in 1/65536 of full duty: about 0.1 %,
/// a 4 µs pulse at 250 Hz.
const BREATH_PEAK: u16 = 64;

/// PWM cycles per duty step of the breathing: 64 steps of 6 cycles at 250 Hz make 1.5 s up
/// and 1.5 s down.
const BREATH_CYCLES_PER_STEP: u16 = 6;

/// Holds the JPEG image that is being collected.
static mut IMAGE: [u8; MAX_IMAGE] = [0; MAX_IMAGE];

#[main]
fn main() -> ! {
    let p = esp_hal::init(esp_hal::Config::default().with_cpu_clock(CpuClock::max()));
    let delay = Delay::new();

    let mut red = Output::new(p.GPIO33, Level::High, OutputConfig::default());
    let _pwdn = Output::new(p.GPIO32, Level::Low, OutputConfig::default());

    let uart = Uart::new(p.UART0, UartConfig::default().with_baudrate(BAUD))
        .unwrap()
        .with_tx(p.GPIO1)
        .with_rx(p.GPIO3);
    let mut link = Link::new(uart);

    // XCLK: 80 MHz APB / 4 with a 2-bit duty timer.
    let mut ledc = Ledc::new(p.LEDC);
    ledc.set_global_slow_clock(LSGlobalClkSource::APBClk);
    let mut hstimer = ledc.timer::<HighSpeed>(timer::Number::Timer0);
    hstimer
        .configure(timer::config::Config {
            duty: timer::config::Duty::Duty2Bit,
            clock_source: timer::HSClockSource::APBClk,
            frequency: Rate::from_hz(XCLK_HZ),
        })
        .unwrap();
    let mut xclk = ledc.channel(channel::Number::Channel0, p.GPIO0);
    xclk.configure(channel::config::Config {
        timer: &hstimer,
        duty_pct: 50,
        drive_mode: DriveMode::PushPull,
    })
    .unwrap();
    delay.delay_millis(20);

    // Flash LED: 5 kHz PWM as a light, so that it leaves no bands in the image; 250 Hz with
    // 16 bits for the faint breathing.
    let mut lstimer = ledc.timer::<LowSpeed>(timer::Number::Timer0);
    lstimer
        .configure(timer::config::Config {
            duty: timer::config::Duty::Duty8Bit,
            clock_source: timer::LSClockSource::APBClk,
            frequency: Rate::from_khz(5),
        })
        .unwrap();
    let mut breath_timer = ledc.timer::<LowSpeed>(timer::Number::Timer1);
    breath_timer
        .configure(timer::config::Config {
            duty: timer::config::Duty::Duty16Bit,
            clock_source: timer::LSClockSource::APBClk,
            frequency: Rate::from_hz(BREATH_HZ),
        })
        .unwrap();
    let mut flash = ledc.channel(channel::Number::Channel1, p.GPIO4);
    flash
        .configure(channel::config::Config {
            timer: &lstimer,
            duty_pct: 0,
            drive_mode: DriveMode::PushPull,
        })
        .unwrap();
    let mut flash_pct = 0u8;
    let mut breathing = false;
    let mut breath_rising = true;

    let i2c = I2c::new(
        p.I2C0,
        I2cConfig::default().with_frequency(Rate::from_khz(100)),
    )
    .unwrap()
    .with_sda(p.GPIO26)
    .with_scl(p.GPIO27);
    let mut sensor = Ov3660::new(i2c);
    let config = Config {
        format: PixelFormat::Jpeg,
        frame_size: FrameSize::Vga,
        jpeg_quality: 12,
        xclk_hz: XCLK_HZ,
        ..Config::default()
    };
    let mut d = delay;
    match sensor.init(&config, &mut d) {
        Ok(()) => link.log(format_args!("ov3660 ready: {:?}", config)),
        Err(e) => link.log(format_args!("ov3660 init failed: {e:?}")),
    }

    link.send(
        Kind::Settings,
        &read_settings(&mut sensor, flash_pct).encode(),
    );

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

    // SAFETY: main runs once; IMAGE is used only here.
    let image = unsafe { &mut *core::ptr::addr_of_mut!(IMAGE) };
    let mut assembler = Assembler::new(image);
    let _app_core = analysis::start(p.CPU_CTRL);
    let mut timing = Timing::default();
    let mut frames = 0u32;
    let mut last_report = Instant::now();
    capture.start();
    loop {
        let sent = match frame_len(sensor.config()) {
            None => {
                let mut stream = Stream {
                    capture: &mut capture,
                    assembler: &mut assembler,
                    link: &mut link,
                    timing: &mut timing,
                };
                stream.jpeg(sensor.config().frame_size)
            }
            Some(len) => capture_raw(&mut capture, &mut assembler, &mut link, &sensor, len),
        };

        if sent {
            frames += 1;
            red.toggle();
        }

        if flash_pct == 0 {
            if !breathing {
                // The hardware fade starts from 0 on the slow timer.
                let _ = flash.configure(channel::config::Config {
                    timer: &breath_timer,
                    duty_pct: 0,
                    drive_mode: DriveMode::PushPull,
                });
                breathing = true;
                breath_rising = true;
            }

            breathe(&flash, &mut breath_rising);
        }

        if let Some(command) = link.poll_command() {
            if let Command::Flash(pct) = command {
                flash_pct = pct.min(FLASH_MAX_PCT);
                breathing = false;
                let _ = flash.configure(channel::config::Config {
                    timer: &lstimer,
                    duty_pct: flash_pct,
                    drive_mode: DriveMode::PushPull,
                });
            }

            if let Err(e) = apply(&mut sensor, command) {
                link.log(format_args!("{command:?} failed: {e:?}"));
            }

            link.send(
                Kind::Settings,
                &read_settings(&mut sensor, flash_pct).encode(),
            );
            if matches!(command, Command::FrameSize(_) | Command::PixelFormat(_)) {
                // The image in progress has the old size or format: drop it.
                assembler.reset();
                capture.start();
            }
        }

        if last_report.elapsed() > Duration::from_secs(2) {
            link.log(format_args!(
                "frames={frames} format={:?} size={:?} overflows={} analysis_us={} wait_us={} motion_error={:?} flash_duty={}{}",
                sensor.config().format,
                sensor.config().frame_size,
                assembler.overflows(),
                timing.analysis_us,
                timing.wait_us,
                timing.error,
                flash_duty(),
                if frame_len(sensor.config()).is_some_and(|len| len > MAX_IMAGE) {
                    " (frame larger than the 128 KB buffer: not captured)"
                } else {
                    ""
                },
            ));
            last_report = Instant::now();
        }
    }
}

/// Returns the byte length of an uncompressed image, or `None` for JPEG.
fn frame_len(config: &Config) -> Option<usize> {
    let bytes_per_pixel = config.format.bytes_per_pixel()?;
    let (width, height) = config.frame_size.dimensions();
    Some(usize::from(width) * usize::from(height) * usize::from(bytes_per_pixel))
}

/// How long the last motion analysis took.
#[derive(Default)]
struct Timing {
    /// Time the APP core spent on the analysis, in microseconds.
    analysis_us: u32,
    /// Time the PRO core waited for the analysis after sending the image, in microseconds.
    wait_us: u64,
    /// Why the detector rejected the last image; `None` if it analyzed it.
    error: Option<mjpeg_vision::Error>,
}

/// What streaming JPEG images needs, borrowed from `main` for one call.
struct Stream<'s, 'd, 'm> {
    /// The camera capture.
    capture: &'s mut Capture<'d>,
    /// Cuts JPEG images out of the captured bytes.
    assembler: &'s mut Assembler<'m>,
    /// The serial link to the host.
    link: &'s mut Link<'d>,
    /// How long the last motion analysis took.
    timing: &'s mut Timing,
}

impl Stream<'_, '_, '_> {
    /// Feeds the captured bytes to the JPEG assembler and sends a finished image. The APP
    /// core analyzes it for motion meanwhile; its report follows the image. Returns `true` if
    /// it sent an image.
    fn jpeg(&mut self, size: FrameSize) -> bool {
        let sent = self.capture.poll(|bytes| {
            let (_, image) = self.assembler.push(bytes);
            image
                .map(|image| {
                    analysis::post(image, size);
                    self.link.send(Kind::Jpeg, image);
                    let started = Instant::now();
                    let report = analysis::wait();
                    self.timing.wait_us = started.elapsed().as_micros();
                    self.timing.error = report.err();
                    if let Ok(report) = report {
                        self.timing.analysis_us = report.analysis_us;
                        let mut wire = [0; motion::Report::MAX_LEN];
                        let len = report.encode(&mut wire);
                        self.link.send(Kind::Motion, &wire[..len]);
                    }
                })
                .is_some()
        });
        if sent {
            self.assembler.reset();
            // The ring overflowed while the UART was busy: start over at a clean frame.
            self.capture.start();
        }

        sent
    }
}

/// Captures one uncompressed frame of `len` bytes from its start and sends it. Returns
/// `true` if it sent one; `false` if the frame did not fit, or `VSYNC` or the data did not
/// come in time.
fn capture_raw<B: Interface>(
    capture: &mut Capture<'_>,
    assembler: &mut Assembler<'_>,
    link: &mut Link<'_>,
    sensor: &Ov3660<B>,
    len: usize,
) -> bool {
    if len > MAX_IMAGE || !wait_for_frame_start(capture) {
        // Too large: let commands through without busy-looping on VSYNC.
        return false;
    }

    let config = sensor.config();
    let format = PixelFormat::ALL
        .iter()
        .position(|f| *f == config.format)
        .unwrap_or(0);
    let (width, height) = config.frame_size.dimensions();
    let header = RawHeader {
        format: format as u8,
        width,
        height,
    }
    .encode();

    assembler.collect_exactly(len);
    capture.start();
    let started = Instant::now();
    let mut sent = false;
    while !sent && started.elapsed() < Duration::from_secs(2) {
        sent = capture.poll(|bytes| {
            let (_, image) = assembler.push(bytes);
            image
                .map(|image| link.send_parts(Kind::Raw, &[&header, image]))
                .is_some()
        });
    }

    capture.stop();
    assembler.reset();
    sent
}

/// Waits for the end of the `VSYNC` pulse that starts a frame, for at most a second.
fn wait_for_frame_start(capture: &Capture<'_>) -> bool {
    let started = Instant::now();
    let timeout = Duration::from_secs(1);
    while !capture.vsync() {
        if started.elapsed() > timeout {
            return false;
        }
    }

    while capture.vsync() {
        if started.elapsed() > timeout {
            return false;
        }
    }

    true
}

/// Returns the current duty of the flash LED channel, in units of its timer.
fn flash_duty() -> u32 {
    // The register holds four fractional bits.
    esp_hal::peripherals::LEDC::regs()
        .lsch(1)
        .duty_r()
        .read()
        .bits()
        >> 4
}

/// Lets the flash LED breathe faintly: starts the next hardware fade, up or down, once the
/// last one ended. The fade runs without the CPU; a late call only holds the LED at the end
/// of a fade a little longer.
fn breathe(flash: &impl ChannelHW, rising: &mut bool) {
    if flash.is_duty_fade_running_hw() {
        return;
    }

    let start = if *rising { 0 } else { u32::from(BREATH_PEAK) };
    flash.start_duty_fade_hw(start, *rising, BREATH_PEAK, BREATH_CYCLES_PER_STEP, 1);
    *rising = !*rising;
}

/// Applies a camera command to the sensor. [`Command::Flash`] and [`Command::GetSettings`]
/// do not touch the sensor.
fn apply<B: Interface>(sensor: &mut Ov3660<B>, command: Command) -> Result<(), Error<B::Error>> {
    let mut orientation = sensor.config().orientation;
    match command {
        Command::FrameSize(index) => {
            let size = FrameSize::ALL
                .get(usize::from(index))
                .ok_or(Error::InvalidConfig)?;
            sensor.set_frame_size(*size)
        }
        Command::Quality(scale) => sensor.set_jpeg_quality(scale),
        Command::TestPattern(on) => sensor.set_test_pattern(on),
        Command::Mirror(on) => {
            orientation.hmirror = on;
            sensor.set_orientation(orientation)
        }
        Command::Flip(on) => {
            orientation.vflip = on;
            sensor.set_orientation(orientation)
        }
        Command::AutoExposure(on) => sensor.set_auto_exposure(on),
        Command::AutoGain(on) => sensor.set_auto_gain(on),
        Command::AutoWhiteBalance(on) => sensor.set_auto_white_balance(on),
        Command::PixelFormat(index) => {
            let format = PixelFormat::ALL
                .get(usize::from(index))
                .ok_or(Error::InvalidConfig)?;
            sensor.set_pixel_format(*format)
        }
        Command::Flash(_) | Command::GetSettings => Ok(()),
    }
}

/// Returns the settings as the sensor has them: the driver's configuration plus the
/// switches read back from their registers. A failed read reports the switch as off.
fn read_settings<B: Interface>(sensor: &mut Ov3660<B>, flash_pct: u8) -> Settings {
    let config = *sensor.config();
    let frame_size = FrameSize::ALL
        .iter()
        .position(|s| *s == config.frame_size)
        .unwrap_or(0);
    let aec = sensor.read::<AecPkManual>().ok();
    let pixel_format = PixelFormat::ALL
        .iter()
        .position(|f| *f == config.format)
        .unwrap_or(0);
    Settings {
        frame_size: frame_size as u8,
        pixel_format: pixel_format as u8,
        quality: config.jpeg_quality,
        flash: flash_pct,
        test_pattern: sensor.read::<PreIspTest>().is_ok_and(|r| r.enable()),
        mirror: config.orientation.hmirror,
        flip: config.orientation.vflip,
        auto_exposure: aec.is_some_and(|r| !r.aec_manual()),
        auto_gain: aec.is_some_and(|r| !r.agc_manual()),
        auto_white_balance: sensor.read::<IspControl01>().is_ok_and(|r| r.awb()),
    }
}
