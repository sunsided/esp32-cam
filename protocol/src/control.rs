//! Camera control: commands from the host and the settings report from the device.
//!
//! The host sends one [`Command`] per [`Kind::Command`](crate::Kind::Command) packet. The
//! device applies it and answers with its complete [`Settings`] in a
//! [`Kind::Settings`](crate::Kind::Settings) packet, so the host shows what the sensor
//! really does, also when a command failed.

/// A change the host asks for. Two bytes on the wire: opcode, argument.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Command {
    /// Selects an image size: an index into `ov3660::FrameSize::ALL`, smallest first.
    FrameSize(u8),
    /// Sets the JPEG quantization scale, 0 to 63; lower is finer and larger.
    Quality(u8),
    /// Replaces the image with color bars.
    TestPattern(bool),
    /// Mirrors the image left to right.
    Mirror(bool),
    /// Flips the image upside down.
    Flip(bool),
    /// Automatic exposure.
    AutoExposure(bool),
    /// Automatic gain.
    AutoGain(bool),
    /// Automatic white balance.
    AutoWhiteBalance(bool),
    /// Brightness of the flash LED, 0 (off) to 100 percent.
    Flash(u8),
    /// Asks for the settings without changing anything.
    GetSettings,
    /// Selects a pixel format: an index into `ov3660::PixelFormat::ALL`, JPEG first.
    PixelFormat(u8),
    /// Tells the device that a host receives its images. The device answers nothing.
    Heartbeat,
}

impl Command {
    /// Returns the two wire bytes.
    #[must_use]
    pub const fn encode(self) -> [u8; 2] {
        match self {
            Self::FrameSize(index) => [1, index],
            Self::Quality(scale) => [2, scale],
            Self::TestPattern(on) => [3, on as u8],
            Self::Mirror(on) => [4, on as u8],
            Self::Flip(on) => [5, on as u8],
            Self::AutoExposure(on) => [6, on as u8],
            Self::AutoGain(on) => [7, on as u8],
            Self::AutoWhiteBalance(on) => [8, on as u8],
            Self::Flash(percent) => [9, percent],
            Self::GetSettings => [10, 0],
            Self::PixelFormat(index) => [11, index],
            Self::Heartbeat => [12, 0],
        }
    }

    /// Reads a command, or returns `None` for a wrong length or an unknown opcode.
    #[must_use]
    pub const fn decode(bytes: &[u8]) -> Option<Self> {
        let [opcode, arg] = *bytes else { return None };
        let on = arg != 0;
        Some(match opcode {
            1 => Self::FrameSize(arg),
            2 => Self::Quality(arg),
            3 => Self::TestPattern(on),
            4 => Self::Mirror(on),
            5 => Self::Flip(on),
            6 => Self::AutoExposure(on),
            7 => Self::AutoGain(on),
            8 => Self::AutoWhiteBalance(on),
            9 => Self::Flash(arg),
            10 => Self::GetSettings,
            11 => Self::PixelFormat(arg),
            12 => Self::Heartbeat,
            _ => return None,
        })
    }
}

/// The camera settings as the device applied them. Five bytes on the wire.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent switches of the sensor"
)]
pub struct Settings {
    /// Index into `ov3660::FrameSize::ALL`.
    pub frame_size: u8,
    /// Index into `ov3660::PixelFormat::ALL`.
    pub pixel_format: u8,
    /// JPEG quantization scale, 0 to 63.
    pub quality: u8,
    /// Flash LED brightness in percent.
    pub flash: u8,
    /// Color bars instead of the image.
    pub test_pattern: bool,
    /// Mirrored left to right.
    pub mirror: bool,
    /// Flipped upside down.
    pub flip: bool,
    /// Automatic exposure.
    pub auto_exposure: bool,
    /// Automatic gain.
    pub auto_gain: bool,
    /// Automatic white balance.
    pub auto_white_balance: bool,
}

impl Settings {
    /// Returns the five wire bytes: frame size, quality, flash, one bit per switch, then
    /// the pixel format.
    #[must_use]
    pub const fn encode(self) -> [u8; 5] {
        let flags = self.test_pattern as u8
            | (self.mirror as u8) << 1
            | (self.flip as u8) << 2
            | (self.auto_exposure as u8) << 3
            | (self.auto_gain as u8) << 4
            | (self.auto_white_balance as u8) << 5;
        [
            self.frame_size,
            self.quality,
            self.flash,
            flags,
            self.pixel_format,
        ]
    }

    /// Reads settings, or returns `None` for a wrong length.
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let [frame_size, quality, flash, flags, pixel_format] = *bytes else {
            return None;
        };
        let bit = |n: u8| flags & (1 << n) != 0;
        Some(Self {
            frame_size,
            pixel_format,
            quality,
            flash,
            test_pattern: bit(0),
            mirror: bit(1),
            flip: bit(2),
            auto_exposure: bit(3),
            auto_gain: bit(4),
            auto_white_balance: bit(5),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_round_trip() {
        for command in [
            Command::FrameSize(11),
            Command::Quality(63),
            Command::TestPattern(true),
            Command::Mirror(false),
            Command::Flip(true),
            Command::AutoExposure(true),
            Command::AutoGain(false),
            Command::AutoWhiteBalance(true),
            Command::Flash(100),
            Command::GetSettings,
            Command::PixelFormat(3),
            Command::Heartbeat,
        ] {
            assert_eq!(
                Command::decode(&command.encode()),
                Some(command),
                "{command:?}"
            );
        }

        assert_eq!(Command::decode(&[0, 0]), None, "unknown opcode");
        assert_eq!(Command::decode(&[1]), None, "too short");
    }

    #[test]
    fn settings_round_trip() {
        let settings = Settings {
            frame_size: 4,
            pixel_format: 2,
            quality: 12,
            flash: 30,
            test_pattern: true,
            flip: true,
            auto_gain: true,
            ..Settings::default()
        };
        assert_eq!(
            Settings::decode(&settings.encode()),
            Some(settings),
            "all fields survive"
        );
    }
}
