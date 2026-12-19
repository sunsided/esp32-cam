//! Streams JPEG images from the OV3660 of an AI-Thinker ESP32-CAM to the host.
//!
//! Pins from the AI-Thinker `camera_pins.h`: `XCLK` GPIO0, `SIOD` GPIO26, `SIOC` GPIO27,
//! `PWDN` GPIO32, `D0`..`D7` GPIO5, 18, 19, 21, 36, 39, 34, 35, `VSYNC` GPIO25, `HREF`
//! GPIO23, `PCLK` GPIO22. The red LED on GPIO33 (active low) toggles per image.

#![no_std]
#![no_main]

use cam_protocol::Kind;
use cam_protocol::control::{Command, Settings};
use cam_protocol::jpeg::Assembler;
use esp_backtrace as _;
use esp_hal::clock::CpuClock;
use esp_hal::delay::Delay;
use esp_hal::gpio::{DriveMode, Input, InputConfig, Level, Output, OutputConfig};
use esp_hal::i2c::master::{Config as I2cConfig, I2c};
use esp_hal::ledc::channel::{self, ChannelIFace};
use esp_hal::ledc::timer::{self, TimerIFace};
use esp_hal::ledc::{HighSpeed, LSGlobalClkSource, Ledc, LowSpeed};
use esp_hal::main;
use esp_hal::time::{Duration, Instant, Rate};
use esp_hal::uart::{Config as UartConfig, Uart};
use firmware::camera::{Capture, Pins};
use firmware::link::{BAUD, Link};
use ov3660_ng::registers::{AecPkManual, IspControl01, PreIspTest};
use ov3660_ng::{Config, Error, FrameSize, Interface, Ov3660, PixelFormat};

esp_bootloader_esp_idf::esp_app_desc!();

/// The `XCLK` frequency fed to the sensor.
const XCLK_HZ: u32 = 20_000_000;

/// The largest JPEG image the firmware keeps, in bytes. Larger images are dropped.
const MAX_IMAGE: usize = 128 * 1024;

/// The highest flash LED duty in percent. The LED has no thermal protection and gets hot
/// at full power.
const FLASH_MAX_PCT: u8 = 50;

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

    // Flash LED: 5 kHz PWM, off.
    let mut lstimer = ledc.timer::<LowSpeed>(timer::Number::Timer0);
    lstimer
        .configure(timer::config::Config {
            duty: timer::config::Duty::Duty8Bit,
            clock_source: timer::LSClockSource::APBClk,
            frequency: Rate::from_khz(5),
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
    let mut frames = 0u32;
    let mut send_us = 0u64;
    let mut sent_bytes = 0u64;
    let mut last_report = Instant::now();
    capture.start();
    loop {
        let sent = capture.poll(|bytes| {
            let (_, image) = assembler.push(bytes);
            image
                .map(|image| {
                    let t = Instant::now();
                    link.send(Kind::Jpeg, image);
                    send_us = t.elapsed().as_micros();
                    sent_bytes += image.len() as u64;
                })
                .is_some()
        });

        if sent {
            frames += 1;
            red.toggle();
            assembler.reset();
            // The ring overflowed while the UART was busy: start over at a clean frame.
            capture.start();
        }

        if let Some(command) = link.poll_command() {
            if let Command::Flash(pct) = command {
                flash_pct = pct.min(FLASH_MAX_PCT);
                let _ = flash.set_duty(flash_pct);
            }

            if let Err(e) = apply(&mut sensor, command) {
                link.log(format_args!("{command:?} failed: {e:?}"));
            }

            link.send(
                Kind::Settings,
                &read_settings(&mut sensor, flash_pct).encode(),
            );
            if matches!(command, Command::FrameSize(_)) {
                // The image in progress has the old size: drop it.
                assembler.reset();
                capture.start();
            }
        }

        if last_report.elapsed() > Duration::from_secs(2) {
            link.log(format_args!(
                "frames={frames} sent={sent_bytes} last_send_us={send_us} bytes={} overflows={} i2s_raw={:#x}",
                capture.bytes,
                assembler.overflows(),
                capture.raw_status()
            ));
            last_report = Instant::now();
        }
    }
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
    Settings {
        frame_size: frame_size as u8,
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
