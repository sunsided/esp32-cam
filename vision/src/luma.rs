//! Brightness of a frame, read in place from the formats the camera sends.

/// A frame that yields a brightness per pixel.
pub trait Luma {
    /// Width in pixels.
    fn width(&self) -> u16;

    /// Height in pixels.
    fn height(&self) -> u16;

    /// Returns the brightness at `(x, y)`, or `None` outside the frame.
    fn get(&self, x: i32, y: i32) -> Option<u8>;

    /// Returns the brightness of all pixels, row by row, if the frame stores them like that.
    /// Detection reads such frames directly, which is many times faster than [`get`](Self::get).
    fn dense(&self) -> Option<&[u8]> {
        None
    }
}

/// Returns the index of `(x, y)` in a frame of `width` × `height`, or `None` outside.
fn index(x: i32, y: i32, width: u16, height: u16) -> Option<usize> {
    let x = u16::try_from(x).ok().filter(|&x| x < width)?;
    let y = u16::try_from(y).ok().filter(|&y| y < height)?;
    Some(usize::from(y) * usize::from(width) + usize::from(x))
}

/// A frame with the brightness of each pixel at a fixed byte distance: grayscale and raw
/// Bayer data with a `step` of 1, YUV 4:2:2 (`Y0 U Y1 V`) with a `step` of 2.
#[derive(Debug, Clone, Copy)]
pub struct Packed<'a> {
    /// The frame as the camera sent it.
    bytes: &'a [u8],
    /// Width in pixels.
    width: u16,
    /// Height in pixels.
    height: u16,
    /// Bytes from one pixel's brightness to the next one's.
    step: usize,
}

impl<'a> Packed<'a> {
    /// Wraps a frame. Pixels beyond the end of `bytes` read as outside the frame.
    #[must_use]
    pub const fn new(bytes: &'a [u8], width: u16, height: u16, step: usize) -> Self {
        Self {
            bytes,
            width,
            height,
            step,
        }
    }
}

impl Luma for Packed<'_> {
    fn width(&self) -> u16 {
        self.width
    }

    fn height(&self) -> u16 {
        self.height
    }

    fn get(&self, x: i32, y: i32) -> Option<u8> {
        let at = index(x, y, self.width, self.height)?;
        self.bytes.get(at * self.step).copied()
    }

    fn dense(&self) -> Option<&[u8]> {
        let len = usize::from(self.width) * usize::from(self.height);
        if self.step == 1 {
            self.bytes.get(..len)
        } else {
            None
        }
    }
}

/// An RGB565 frame, high byte first, read as BT.601 brightness.
#[derive(Debug, Clone, Copy)]
pub struct Rgb565<'a> {
    /// The frame as the camera sent it, two bytes per pixel.
    bytes: &'a [u8],
    /// Width in pixels.
    width: u16,
    /// Height in pixels.
    height: u16,
}

impl<'a> Rgb565<'a> {
    /// Wraps a frame. Pixels beyond the end of `bytes` read as outside the frame.
    #[must_use]
    pub const fn new(bytes: &'a [u8], width: u16, height: u16) -> Self {
        Self {
            bytes,
            width,
            height,
        }
    }
}

impl Luma for Rgb565<'_> {
    fn width(&self) -> u16 {
        self.width
    }

    fn height(&self) -> u16 {
        self.height
    }

    fn get(&self, x: i32, y: i32) -> Option<u8> {
        let at = index(x, y, self.width, self.height)? * 2;
        let value = u16::from_be_bytes([*self.bytes.get(at)?, *self.bytes.get(at + 1)?]);
        // Each channel scaled to 0..=255, then 0.299 R + 0.587 G + 0.114 B in 1/256.
        let red = u32::from(value >> 11) * 255 / 31;
        let green = u32::from((value >> 5) & 63) * 255 / 63;
        let blue = u32::from(value & 31) * 255 / 31;
        u8::try_from((77 * red + 150 * green + 29 * blue) >> 8).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_skips_chroma() {
        // Y0 U Y1 V of a 2 × 1 YUV frame.
        let frame = Packed::new(&[10, 128, 20, 128], 2, 1, 2);
        assert_eq!(
            (frame.get(0, 0), frame.get(1, 0)),
            (Some(10), Some(20)),
            "Y only"
        );
        assert_eq!(frame.get(2, 0), None, "outside");
        assert_eq!(frame.get(-1, 0), None, "outside");
    }

    #[test]
    fn rgb565_reads_brightness() {
        let frame = Rgb565::new(&[0xFF, 0xFF, 0x00, 0x00], 2, 1);
        assert_eq!(
            (frame.get(0, 0), frame.get(1, 0)),
            (Some(255), Some(0)),
            "white, black"
        );
    }
}
