//! Cuts JPEG images out of the byte stream of a camera, or collects uncompressed images of
//! a fixed length.
//!
//! The sensor sends one image after the other, with fill bytes between them. An image
//! starts with the SOI marker `FF D8` and ends with the EOI marker `FF D9`. Inside the
//! entropy-coded data, a data byte `FF` is followed by a stuffed `00`, so `FF D9` marks the
//! end only.

/// The state of an [`Assembler`].
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum State {
    /// Waiting for SOI; the bytes so far are not part of an image.
    Searching,
    /// Inside an image; `len` bytes of it are in the buffer.
    Collecting,
}

/// Collects one JPEG image at a time into a caller-provided buffer.
///
/// ```
/// use cam_protocol::jpeg::Assembler;
///
/// let mut buffer = [0; 16];
/// let mut assembler = Assembler::new(&mut buffer);
/// let stream = [0x00, 0xFF, 0xD8, 0x12, 0xFF, 0xD9, 0x00];
/// let (used, image) = assembler.push(&stream);
/// assert_eq!(image, Some(&[0xFF, 0xD8, 0x12, 0xFF, 0xD9][..]));
/// assert_eq!(used, 6, "the byte after EOI stays unread");
/// ```
#[derive(Debug)]
pub struct Assembler<'a> {
    /// Holds the image that is being collected. Never shorter than 4 bytes in use.
    buffer: &'a mut [u8],
    /// Bytes of the current image in `buffer`.
    len: usize,
    /// Whether the assembler is inside an image.
    state: State,
    /// The byte before the next one, to find two-byte markers across `push` calls.
    previous: u8,
    /// Images dropped because they did not fit into `buffer`.
    overflows: u32,
    /// `Some(n)` in raw mode: every byte belongs to the image, which ends after `n` bytes.
    fixed: Option<usize>,
}

impl<'a> Assembler<'a> {
    /// Creates an assembler that collects into `buffer`. Images longer than the buffer are
    /// dropped and counted in [`overflows`](Self::overflows).
    pub fn new(buffer: &'a mut [u8]) -> Self {
        Self {
            buffer,
            len: 0,
            state: State::Searching,
            previous: 0,
            overflows: 0,
            fixed: None,
        }
    }

    /// Forgets the image that is being collected and waits for the next SOI.
    pub fn reset(&mut self) {
        self.fixed = None;
        self.state = State::Searching;
        self.len = 0;
        self.previous = 0;
    }

    /// Forgets the image that is being collected and treats the next `len` bytes as one
    /// uncompressed image. Call it at the start of a frame. A `len` longer than the buffer
    /// counts as an overflow at once.
    pub fn collect_exactly(&mut self, len: usize) {
        self.reset();
        if len > self.buffer.len() {
            self.overflows = self.overflows.saturating_add(1);
            return;
        }

        self.fixed = Some(len);
        self.state = State::Collecting;
    }

    /// Returns the number of images dropped because they did not fit.
    #[must_use]
    pub const fn overflows(&self) -> u32 {
        self.overflows
    }

    /// Feeds bytes of the stream. Returns how many bytes it consumed and, when an image
    /// ended inside them, the image. Bytes after the end of an image are not consumed;
    /// feed them again after the image is used.
    pub fn push(&mut self, bytes: &[u8]) -> (usize, Option<&[u8]>) {
        for (index, &byte) in bytes.iter().enumerate() {
            if self.step(byte) {
                let image = self.buffer.get(..self.len).unwrap_or(&[]);
                // Raw mode takes one image per `collect_exactly`.
                self.state = State::Searching;
                self.previous = 0;
                return (index.saturating_add(1), Some(image));
            }
        }

        (bytes.len(), None)
    }

    /// Processes one byte and returns `true` if it completed an image.
    fn step(&mut self, byte: u8) -> bool {
        if let Some(target) = self.fixed {
            if self.state == State::Searching {
                return false;
            }

            self.append(byte);
            return self.len == target;
        }

        let previous = core::mem::replace(&mut self.previous, byte);
        match self.state {
            State::Searching if previous == 0xFF && byte == 0xD8 => {
                self.state = State::Collecting;
                self.len = 0;
                self.append(0xFF);
                self.append(0xD8);
                false
            }
            State::Searching => false,
            State::Collecting => {
                self.append(byte);
                self.state == State::Collecting && previous == 0xFF && byte == 0xD9
            }
        }
    }

    /// Appends a byte of the current image, or drops the image when the buffer is full.
    fn append(&mut self, byte: u8) {
        if let Some(slot) = self.buffer.get_mut(self.len) {
            *slot = byte;
            self.len = self.len.saturating_add(1);
        } else {
            self.overflows = self.overflows.saturating_add(1);
            self.state = State::Searching;
            self.len = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_split_across_pushes_are_found() {
        let mut buffer = [0; 32];
        let mut assembler = Assembler::new(&mut buffer);
        assert_eq!(assembler.push(&[0x55, 0xFF]), (2, None), "SOI not complete");
        assert_eq!(
            assembler.push(&[0xD8, 0xFF, 0x00, 0xFF]),
            (4, None),
            "stuffed FF is data"
        );
        let (used, image) = assembler.push(&[0xD9, 0xFF, 0xD8]);
        assert_eq!(used, 1, "stops after EOI");
        assert_eq!(
            image,
            Some(&[0xFF, 0xD8, 0xFF, 0x00, 0xFF, 0xD9][..]),
            "whole image"
        );
    }

    #[test]
    fn raw_mode_takes_exactly_the_length() {
        let mut buffer = [0; 8];
        let mut assembler = Assembler::new(&mut buffer);
        assembler.collect_exactly(3);
        assert_eq!(
            assembler.push(&[0xFF, 0xD9]),
            (2, None),
            "markers mean nothing in raw mode"
        );
        let (used, image) = assembler.push(&[7, 8]);
        assert_eq!(
            (used, image),
            (1, Some(&[0xFF, 0xD9, 7][..])),
            "three bytes, then stop"
        );
        assert_eq!(
            assembler.push(&[1, 2, 3]),
            (3, None),
            "idle until the next frame"
        );

        assembler.collect_exactly(9);
        assert_eq!(assembler.overflows(), 1, "longer than the buffer");
    }

    #[test]
    fn an_image_too_long_is_dropped() {
        let mut buffer = [0; 4];
        let mut assembler = Assembler::new(&mut buffer);
        let (_, image) = assembler.push(&[0xFF, 0xD8, 1, 2, 3, 0xFF, 0xD9]);
        assert_eq!(image, None, "the image did not fit");
        assert_eq!(assembler.overflows(), 1, "counted");
        let (_, image) = assembler.push(&[0xFF, 0xD8, 0xFF, 0xD9]);
        assert_eq!(
            image,
            Some(&[0xFF, 0xD8, 0xFF, 0xD9][..]),
            "the next image fits"
        );
    }
}
