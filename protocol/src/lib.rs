//! # Camera stream wire protocol
//!
//! The firmware sends packets over the UART that the USB-serial bridge carries to the host.
//! The same UART also carries the ROM bootloader's boot messages, so the host must find
//! packets in a byte stream that may hold anything else, and must recover after a lost
//! byte.
//!
//! ## Packet
//!
//! | Bytes | Field   | Value                                                     |
//! |-------|---------|-----------------------------------------------------------|
//! | 4     | magic   | [`MAGIC`]                                                 |
//! | 1     | kind    | [`Kind`]                                                  |
//! | 4     | length  | payload length, little endian, at most [`MAX_PAYLOAD`]    |
//! | n     | payload | JPEG image, UTF-8 text, command or settings               |
//! | 4     | CRC     | CRC-32 (IEEE) of kind, length and payload, little endian  |
//!
//! ```
//! use cam_protocol::{Kind, Parse, encode_header, encode_trailer, parse};
//!
//! let payload = b"hello";
//! let mut wire = Vec::new();
//! wire.extend_from_slice(b"boot noise");
//! wire.extend_from_slice(&encode_header(Kind::Log, payload.len() as u32));
//! wire.extend_from_slice(payload);
//! wire.extend_from_slice(&encode_trailer(Kind::Log, payload));
//!
//! let mut at = 0;
//! loop {
//!     match parse(&wire[at..]) {
//!         Parse::Skip(n) => at += n,
//!         Parse::Packet { kind, payload, .. } => {
//!             assert_eq!((kind, payload), (Kind::Log, &b"hello"[..]));
//!             break;
//!         }
//!         Parse::NeedMore => unreachable!("the packet is complete"),
//!     }
//! }
//! ```

#![no_std]
#![forbid(unsafe_code)]

pub mod control;
pub mod flow;
pub mod jpeg;
pub mod motion;

/// Marks the start of a packet.
pub const MAGIC: [u8; 4] = [0xA5, 0x5A, b'C', b'M'];

/// Bytes before the payload: magic, kind and length.
pub const HEADER_LEN: usize = 9;

/// Bytes after the payload: the CRC.
pub const TRAILER_LEN: usize = 4;

/// The largest image the firmware holds, in bytes. Larger JPEG images are dropped; larger
/// uncompressed frames are not captured.
pub const MAX_IMAGE: usize = 128 * 1024;

/// The longest payload. A longer length field means the header is noise.
pub const MAX_PAYLOAD: u32 = 256 * 1024;

/// What the payload of a packet holds.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    /// One JPEG image, from SOI to EOI.
    Jpeg = 1,
    /// One line of UTF-8 log text, without the line break.
    Log = 2,
    /// A [`control::Command`], from the host to the device.
    Command = 3,
    /// The [`control::Settings`] of the device, after every command.
    Settings = 4,
    /// One uncompressed image: a [`RawHeader`], then the pixels as the sensor sent them.
    Raw = 5,
    /// The [`motion::Report`] for the JPEG image sent just before.
    Motion = 6,
    /// The [`flow::Report`] for the uncompressed frame sent just before.
    Flow = 7,
}

impl Kind {
    /// Returns the kind for a kind byte, or `None` for an unknown kind.
    #[must_use]
    pub const fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            1 => Some(Self::Jpeg),
            2 => Some(Self::Log),
            3 => Some(Self::Command),
            4 => Some(Self::Settings),
            5 => Some(Self::Raw),
            6 => Some(Self::Motion),
            7 => Some(Self::Flow),
            _ => None,
        }
    }
}

/// The start of a [`Kind::Raw`] payload: what the pixels after it are.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct RawHeader {
    /// Index into `ov3660::PixelFormat::ALL`.
    pub format: u8,
    /// Width in pixels.
    pub width: u16,
    /// Height in pixels.
    pub height: u16,
}

impl RawHeader {
    /// Bytes of the header on the wire.
    pub const LEN: usize = 5;

    /// Returns the wire bytes: format, then width and height, little endian.
    #[must_use]
    pub const fn encode(self) -> [u8; Self::LEN] {
        let [w0, w1] = self.width.to_le_bytes();
        let [h0, h1] = self.height.to_le_bytes();
        [self.format, w0, w1, h0, h1]
    }

    /// Splits a [`Kind::Raw`] payload into its header and pixels.
    #[must_use]
    pub fn split(payload: &[u8]) -> Option<(Self, &[u8])> {
        let (head, pixels) = payload.split_at_checked(Self::LEN)?;
        let [format, w0, w1, h0, h1] = *head else {
            return None;
        };
        let header = Self {
            format,
            width: u16::from_le_bytes([w0, w1]),
            height: u16::from_le_bytes([h0, h1]),
        };
        Some((header, pixels))
    }
}

/// Returns the packet header for a payload of `len` bytes.
#[must_use]
pub fn encode_header(kind: Kind, len: u32) -> [u8; HEADER_LEN] {
    let mut header = [0; HEADER_LEN];
    let (magic, rest) = header.split_at_mut(MAGIC.len());
    magic.copy_from_slice(&MAGIC);
    let (kind_byte, length) = rest.split_at_mut(1);
    kind_byte.copy_from_slice(&[kind as u8]);
    length.copy_from_slice(&len.to_le_bytes());
    header
}

/// Returns the packet trailer: the CRC over kind, length and `payload`.
#[must_use]
pub fn encode_trailer(kind: Kind, payload: &[u8]) -> [u8; TRAILER_LEN] {
    let len = u32::try_from(payload.len()).unwrap_or(u32::MAX);
    let header = encode_header(kind, len);
    let crc = Crc32::new()
        .update(header.get(MAGIC.len()..).unwrap_or(&[]))
        .update(payload);
    crc.finish().to_le_bytes()
}

/// The result of [`parse`] on the start of a byte stream.
#[derive(Debug, PartialEq, Eq)]
pub enum Parse<'a> {
    /// The bytes so far are the start of a packet, or too few to tell. Read more and call
    /// [`parse`] again on the same start.
    NeedMore,
    /// The first `n` bytes are not a packet. Drop them and call [`parse`] again.
    Skip(usize),
    /// A packet with a valid CRC starts the stream and takes `len` bytes.
    Packet {
        /// The kind of the payload.
        kind: Kind,
        /// The payload.
        payload: &'a [u8],
        /// The length of the whole packet, header and trailer included.
        len: usize,
    },
}

/// Finds the first packet in `stream`.
///
/// Noise before a packet, a bad length, an unknown kind and a CRC mismatch all yield
/// [`Parse::Skip`], so the caller resynchronizes on the next magic.
#[must_use]
pub fn parse(stream: &[u8]) -> Parse<'_> {
    let Some(start) = find_magic(stream) else {
        // Keep a tail that may be the start of the magic.
        let keep = MAGIC.len().saturating_sub(1).min(stream.len());
        let skip = stream.len().saturating_sub(keep);
        return if skip == 0 {
            Parse::NeedMore
        } else {
            Parse::Skip(skip)
        };
    };
    if start > 0 {
        return Parse::Skip(start);
    }
    let Some(header) = stream.get(..HEADER_LEN) else {
        return Parse::NeedMore;
    };
    let kind_byte = header.get(4).copied().unwrap_or(0);
    let mut len_bytes = [0; 4];
    len_bytes.copy_from_slice(header.get(5..HEADER_LEN).unwrap_or(&[0; 4]));
    let len = u32::from_le_bytes(len_bytes);
    let Some(kind) = Kind::from_byte(kind_byte).filter(|_| len <= MAX_PAYLOAD) else {
        return Parse::Skip(1);
    };
    let payload_len = usize::try_from(len).unwrap_or(usize::MAX);
    let total = HEADER_LEN
        .saturating_add(payload_len)
        .saturating_add(TRAILER_LEN);
    let Some(packet) = stream.get(..total) else {
        return Parse::NeedMore;
    };
    let payload = packet
        .get(HEADER_LEN..HEADER_LEN.saturating_add(payload_len))
        .unwrap_or(&[]);
    let trailer = packet
        .get(total.saturating_sub(TRAILER_LEN)..)
        .unwrap_or(&[]);
    if trailer == encode_trailer(kind, payload) {
        Parse::Packet {
            kind,
            payload,
            len: total,
        }
    } else {
        Parse::Skip(1)
    }
}

/// Returns the offset of the first magic in `stream`.
fn find_magic(stream: &[u8]) -> Option<usize> {
    stream
        .windows(MAGIC.len())
        .position(|window| window == MAGIC)
}

/// A running CRC-32 (IEEE 802.3, reflected, as in zlib and PNG).
#[derive(Debug, Copy, Clone)]
pub struct Crc32(u32);

impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32 {
    /// Starts a CRC.
    #[must_use]
    pub const fn new() -> Self {
        Self(0xFFFF_FFFF)
    }

    /// Adds `data` to the CRC.
    #[must_use]
    pub fn update(self, data: &[u8]) -> Self {
        let crc = data.iter().fold(self.0, |crc, &byte| {
            let index = usize::from(u8::try_from((crc ^ u32::from(byte)) & 0xFF).unwrap_or(0));
            (crc >> 8) ^ TABLE.get(index).copied().unwrap_or(0)
        });
        Self(crc)
    }

    /// Returns the CRC of all data added.
    #[must_use]
    pub const fn finish(self) -> u32 {
        !self.0
    }
}

/// The byte-wise lookup table of the reflected polynomial 0xEDB88320.
const TABLE: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        #[expect(clippy::cast_possible_truncation, reason = "i < 256")]
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use std::vec;
    use std::vec::Vec;

    /// Encodes one packet.
    fn packet(kind: Kind, payload: &[u8]) -> Vec<u8> {
        let mut wire = Vec::new();
        wire.extend_from_slice(&encode_header(kind, u32::try_from(payload.len()).unwrap()));
        wire.extend_from_slice(payload);
        wire.extend_from_slice(&encode_trailer(kind, payload));
        wire
    }

    /// Parses every packet out of `wire`, as the host does.
    fn parse_all(wire: &[u8]) -> Vec<(Kind, Vec<u8>)> {
        let mut out = Vec::new();
        let mut at = 0;
        while at < wire.len() {
            match parse(&wire[at..]) {
                Parse::Skip(n) => at += n,
                Parse::Packet { kind, payload, len } => {
                    out.push((kind, payload.to_vec()));
                    at += len;
                }
                Parse::NeedMore => break,
            }
        }
        out
    }

    #[test]
    fn crc_matches_the_check_value() {
        assert_eq!(
            Crc32::new().update(b"123456789").finish(),
            0xCBF4_3926,
            "CRC-32 check value"
        );
    }

    #[test]
    fn packets_survive_noise_and_corruption() {
        let mut wire = b"ets Jun  8 2016 00:22:57\r\n\xA5\x5A".to_vec();
        wire.extend(packet(Kind::Log, b"first"));
        let mut broken = packet(Kind::Jpeg, &[0xFF, 0xD8, 1, 2, 3, 0xFF, 0xD9]);
        broken[12] ^= 0x40;
        wire.extend(broken);
        wire.extend(packet(Kind::Jpeg, &[0xFF, 0xD8, 0xFF, 0xD9]));
        assert_eq!(
            parse_all(&wire),
            [
                (Kind::Log, b"first".to_vec()),
                (Kind::Jpeg, vec![0xFF, 0xD8, 0xFF, 0xD9])
            ],
            "the corrupted packet is dropped, the others survive"
        );
    }

    #[test]
    fn raw_header_round_trips() {
        let header = RawHeader {
            format: 3,
            width: 320,
            height: 240,
        };
        let mut payload = header.encode().to_vec();
        payload.extend_from_slice(&[1, 2]);
        assert_eq!(
            RawHeader::split(&payload),
            Some((header, &[1, 2][..])),
            "header, then pixels"
        );
        assert_eq!(RawHeader::split(&[1, 2]), None, "too short");
    }

    #[test]
    fn a_partial_packet_needs_more() {
        let wire = packet(Kind::Log, b"split");
        assert_eq!(
            parse(&wire[..wire.len() - 1]),
            Parse::NeedMore,
            "missing CRC byte"
        );
        assert_eq!(parse(&wire[..2]), Parse::NeedMore, "partial magic");
    }
}
