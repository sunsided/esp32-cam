//! Converts uncompressed sensor images to RGBA for display.

use cam_protocol::RawHeader;
use eframe::egui::{Color32, ColorImage};
use ov3660::PixelFormat;

/// Converts a raw frame to an image, or returns `None` for an unknown format or a pixel
/// buffer of the wrong length.
///
/// Raw Bayer data is shown as luminance, without demosaicing.
pub fn to_image(header: RawHeader, pixels: &[u8]) -> Option<ColorImage> {
    let format = *PixelFormat::ALL.get(usize::from(header.format))?;
    let (width, height) = (usize::from(header.width), usize::from(header.height));
    let expected = width * height * usize::from(format.bytes_per_pixel()?);
    if pixels.len() != expected {
        return None;
    }

    let rgba: Vec<Color32> = match format {
        PixelFormat::Grayscale | PixelFormat::Raw => {
            pixels.iter().map(|&y| Color32::from_gray(y)).collect()
        }
        PixelFormat::Yuv422 => pixels
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .flat_map(yuyv_pair)
            .collect(),
        PixelFormat::Rgb565 => pixels
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(rgb565)
            .collect(),
        PixelFormat::Jpeg => return None,
    };

    Some(ColorImage::new([width, height], rgba))
}

/// Converts one `Y0 U Y1 V` group to two pixels, with BT.601 full-range coefficients.
fn yuyv_pair([y0, u, y1, v]: [u8; 4]) -> [Color32; 2] {
    let (u, v) = (f32::from(u) - 128.0, f32::from(v) - 128.0);
    let pixel = |y: u8| {
        let y = f32::from(y);
        Color32::from_rgb(
            channel(y + 1.402 * v),
            channel(y - 0.344 * u - 0.714 * v),
            channel(y + 1.772 * u),
        )
    };
    [pixel(y0), pixel(y1)]
}

/// Converts one RGB565 pixel, high byte first, to 8 bits per channel.
fn rgb565([high, low]: [u8; 2]) -> Color32 {
    let value = u16::from_be_bytes([high, low]);
    let expand = |bits: u16, max: u16| {
        u8::try_from(u32::from(bits) * 255 / u32::from(max)).unwrap_or(u8::MAX)
    };
    Color32::from_rgb(
        expand(value >> 11, 31),
        expand((value >> 5) & 63, 63),
        expand(value & 31, 31),
    )
}

/// Rounds and clamps a channel value to 0..=255.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped to 0..=255 first"
)]
fn channel(value: f32) -> u8 {
    value.round().clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns the header of a 2 × 1 frame in `format`, an index into `PixelFormat::ALL`.
    fn header(format: u8) -> RawHeader {
        RawHeader {
            format,
            width: 2,
            height: 1,
        }
    }

    #[test]
    fn rgb565_is_high_byte_first() {
        let image = to_image(header(3), &[0xF8, 0x00, 0x00, 0x1F]).unwrap();
        assert_eq!(
            image.pixels(),
            [Color32::RED, Color32::BLUE],
            "red, then blue"
        );
    }

    #[test]
    fn yuyv_gray_stays_gray() {
        let image = to_image(header(1), &[200, 128, 50, 128]).unwrap();
        assert_eq!(
            image.pixels(),
            [Color32::from_gray(200), Color32::from_gray(50)],
            "no chroma"
        );
    }

    #[test]
    fn a_short_buffer_is_rejected() {
        assert!(
            to_image(header(2), &[1]).is_none(),
            "two pixels need two bytes"
        );
    }
}
