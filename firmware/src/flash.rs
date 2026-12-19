//! The white flash LED on GPIO4: a light, a faint breathing while a host receives images, or
//! off.
//!
//! As a light, the LED runs on a 5 kHz PWM, which leaves no bands in the image. The breathing
//! runs on a 250 Hz PWM: its faintest pulses last a few microseconds, which the LED driver can
//! switch; at 5 kHz such pulses stay dark.

use esp_hal::gpio::DriveMode;
use esp_hal::ledc::LowSpeed;
use esp_hal::ledc::channel::{self, Channel, ChannelHW, ChannelIFace};
use esp_hal::ledc::timer::Timer;

/// The highest duty of the light in percent. The LED has no thermal protection and gets hot
/// at full power.
pub const MAX_PCT: u8 = 50;

/// PWM frequency of the breathing timer, in Hz.
pub const BREATH_HZ: u32 = 250;

/// The brightest point of the breathing, in 1/65536 of full duty: about 0.1 %, a 4 µs pulse
/// at 250 Hz.
const BREATH_PEAK: u16 = 64;

/// PWM cycles per duty step of the breathing: 64 steps of 6 cycles at 250 Hz make 1.5 s up
/// and 1.5 s down.
const BREATH_CYCLES_PER_STEP: u16 = 6;

/// What the LED does.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Mode {
    /// Dark.
    Off,
    /// Fades faintly up and down.
    Breathing,
    /// Lights at the duty the host asked for.
    Light,
}

/// The flash LED and its two PWM timers.
pub struct FlashLed<'a> {
    /// The LEDC channel on GPIO4.
    channel: Channel<'a, LowSpeed>,
    /// 5 kHz, 8 bits: the light.
    light_timer: &'a Timer<'a, LowSpeed>,
    /// [`BREATH_HZ`], 16 bits: the breathing.
    breath_timer: &'a Timer<'a, LowSpeed>,
    /// What the LED does now.
    mode: Mode,
    /// The light's duty in percent, at most [`MAX_PCT`]; 0 when the host turned it off.
    pct: u8,
    /// Whether the next breathing fade goes up.
    rising: bool,
}

impl<'a> FlashLed<'a> {
    /// Takes the channel and the configured timers, and turns the LED off.
    pub fn new(
        channel: Channel<'a, LowSpeed>,
        light_timer: &'a Timer<'a, LowSpeed>,
        breath_timer: &'a Timer<'a, LowSpeed>,
    ) -> Self {
        let mut led = Self {
            channel,
            light_timer,
            breath_timer,
            mode: Mode::Light,
            pct: 0,
            rising: true,
        };
        led.enter(Mode::Off);
        led
    }

    /// Returns the light's duty in percent; 0 while the host has it off.
    pub const fn pct(&self) -> u8 {
        self.pct
    }

    /// Sets the light to `pct` percent, at most [`MAX_PCT`]. 0 hands the LED back to
    /// [`update`](Self::update).
    pub fn set_light(&mut self, pct: u8) {
        self.pct = pct.min(MAX_PCT);
        if self.pct > 0 {
            // Re-enter even from Light, to apply the new duty.
            self.enter(Mode::Light);
        }
    }

    /// Call often: lights or breathes while `host_listens`, otherwise goes dark. Losing the
    /// host also sets the light back to 0 %, so that it does not stay on unattended, and a
    /// host that returns finds it off in the settings.
    /// A late call only holds the breathing at the end of a fade a little longer.
    pub fn update(&mut self, host_listens: bool) {
        if !host_listens {
            self.pct = 0;
        }

        let wanted = match (self.pct, host_listens) {
            (1.., _) => Mode::Light,
            (0, true) => Mode::Breathing,
            (0, false) => Mode::Off,
        };
        if wanted != self.mode {
            self.enter(wanted);
        }

        if self.mode == Mode::Breathing && !self.channel.is_duty_fade_running_hw() {
            let start = if self.rising {
                0
            } else {
                u32::from(BREATH_PEAK)
            };
            self.channel.start_duty_fade_hw(
                start,
                self.rising,
                BREATH_PEAK,
                BREATH_CYCLES_PER_STEP,
                1,
            );
            self.rising = !self.rising;
        }
    }

    /// Switches the channel to the timer and duty of `mode`.
    fn enter(&mut self, mode: Mode) {
        let (timer, duty_pct) = match mode {
            Mode::Off => (self.light_timer, 0),
            Mode::Breathing => (self.breath_timer, 0),
            Mode::Light => (self.light_timer, self.pct),
        };
        let _ = self.channel.configure(channel::config::Config {
            timer,
            duty_pct,
            drive_mode: DriveMode::PushPull,
        });
        self.mode = mode;
        self.rising = true;
    }
}
