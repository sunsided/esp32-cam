//! Packets to the host over UART0, which the USB-serial bridge of the carrier board carries.

use cam_protocol::control::Command;
use cam_protocol::{Crc32, Kind, MAGIC, Parse, encode_header, parse};
use core::fmt::Write as _;
use esp_hal::Blocking;
use esp_hal::uart::Uart;

/// The UART baud rate. The CH340 of the ESP32-CAM-MB carrier drops bytes at 2 Mbaud;
/// 1.5 Mbaud is lossless (measured: 42 of 42 VGA images, about 93 KB/s).
pub const BAUD: u32 = 1_500_000;

/// Bytes of received packets the link holds: a command packet is 15 bytes.
const RX_BUFFER: usize = 64;

/// The host link: framed packets on a UART.
pub struct Link<'d> {
    /// UART0, wired to the USB-serial bridge.
    uart: Uart<'d, Blocking>,
    /// Received bytes not yet parsed.
    rx: [u8; RX_BUFFER],
    /// Bytes in use in `rx`.
    rx_len: usize,
}

impl<'d> Link<'d> {
    /// Wraps a configured UART.
    pub fn new(uart: Uart<'d, Blocking>) -> Self {
        Self {
            uart,
            rx: [0; RX_BUFFER],
            rx_len: 0,
        }
    }

    /// Reads what the host sent and returns the first complete command, if any. Never
    /// blocks.
    pub fn poll_command(&mut self) -> Option<Command> {
        if let Ok(n) = self.uart.read_buffered(&mut self.rx[self.rx_len..]) {
            self.rx_len += n;
        }

        loop {
            match parse(&self.rx[..self.rx_len]) {
                Parse::NeedMore if self.rx_len == RX_BUFFER => self.consume(1),
                Parse::NeedMore => return None,
                Parse::Skip(n) => self.consume(n),
                Parse::Packet { kind, payload, len } => {
                    let command = (kind == Kind::Command)
                        .then(|| Command::decode(payload))
                        .flatten();
                    self.consume(len);
                    if command.is_some() {
                        return command;
                    }
                }
            }
        }
    }

    /// Drops the first `n` received bytes.
    fn consume(&mut self, n: usize) {
        self.rx.copy_within(n..self.rx_len, 0);
        self.rx_len -= n;
    }

    /// Sends one packet; blocks until the UART has taken every byte.
    pub fn send(&mut self, kind: Kind, payload: &[u8]) {
        self.send_parts(kind, &[payload]);
    }

    /// Sends one packet whose payload is `parts`, one after the other, without copying
    /// them together.
    pub fn send_parts(&mut self, kind: Kind, parts: &[&[u8]]) {
        let len: usize = parts.iter().map(|part| part.len()).sum();
        let header = encode_header(kind, len as u32);
        self.write_all(&header);
        // The CRC covers kind, length and payload: the header after the magic.
        let mut crc = Crc32::new().update(&header[MAGIC.len()..]);
        for part in parts {
            self.write_all(part);
            crc = crc.update(part);
        }

        self.write_all(&crc.finish().to_le_bytes());
    }

    /// Sends a line of log text, cut at 256 bytes.
    pub fn log(&mut self, args: core::fmt::Arguments<'_>) {
        let mut line = heapless_line::Line::default();
        let _ = line.write_fmt(args);
        self.send(Kind::Log, line.as_bytes());
    }

    /// Writes all of `bytes`.
    fn write_all(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            match self.uart.write(bytes) {
                Ok(n) => bytes = &bytes[n..],
                Err(_) => continue,
            }
        }
    }
}

/// A fixed-size line buffer for log text, without an allocator.
mod heapless_line {
    /// Up to 256 bytes of text; longer text is cut.
    pub struct Line {
        /// The text bytes.
        bytes: [u8; 256],
        /// Bytes in use.
        len: usize,
    }

    impl Default for Line {
        fn default() -> Self {
            Self {
                bytes: [0; 256],
                len: 0,
            }
        }
    }

    impl Line {
        /// Returns the text.
        pub fn as_bytes(&self) -> &[u8] {
            &self.bytes[..self.len]
        }
    }

    impl core::fmt::Write for Line {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            let room = self.bytes.len() - self.len;
            let n = s.len().min(room);
            self.bytes[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
            self.len += n;
            Ok(())
        }
    }
}
