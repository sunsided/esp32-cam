//! The serial link to the board: a reader thread that finds packets, decodes images, and
//! reports to the UI over a channel.

use std::io::{ErrorKind, Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cam_protocol::control::{self, Settings};
use cam_protocol::{Kind, Parse, RawHeader, encode_header, encode_trailer, parse};
use cam_protocol::{flow, motion};
use eframe::egui::{self, ColorImage};
use serialport::SerialPort;

/// The baud rate of the firmware; see `firmware/src/link.rs`.
pub const BAUD: u32 = 1_500_000;

/// How often the reader tells the device that someone receives its images.
const HEARTBEAT: Duration = Duration::from_secs(1);

/// How long one serial read waits for data.
const READ_TIMEOUT: Duration = Duration::from_millis(50);

/// The longest console line the reader collects before it emits it anyway.
const MAX_CONSOLE_LINE: usize = 160;

/// One decoded image.
pub struct Frame {
    /// The pixels, ready for a texture.
    pub image: ColorImage,
    /// The JPEG as received, for snapshots; `None` for an uncompressed frame.
    pub jpeg: Option<Vec<u8>>,
    /// The payload size on the wire, in bytes.
    pub wire_size: usize,
}

/// What the reader thread reports.
pub enum Event {
    /// A complete, decoded image.
    Frame(Frame),
    /// An image packet with a valid CRC that did not decode.
    DecodeFailed,
    /// A log line from the firmware.
    DeviceLog(String),
    /// Readable text outside packets: boot messages, panics.
    Console(String),
    /// The camera settings the device reported.
    Settings(Settings),
    /// The motion the device found in the JPEG image before.
    Motion(motion::Report),
    /// The optical flow the device found in the uncompressed frame before.
    Flow(Box<flow::Report>),
    /// Bytes outside packets, counted, since the last report.
    Skipped(usize),
    /// The port closed, with the reason if it failed.
    Closed(Option<String>),
}

/// A request to the reader thread.
pub enum Command {
    /// Pulses `RTS`, which the carrier board wires to `EN`, to restart the ESP32.
    ResetBoard,
    /// Sends a camera command to the firmware.
    Camera(control::Command),
}

/// An open link. Dropping it stops the reader thread and closes the port.
pub struct Link {
    /// Reports from the reader thread.
    events: Receiver<Event>,
    /// Requests to the reader thread.
    commands: Sender<Command>,
    /// Set to stop the reader thread.
    stop: Arc<AtomicBool>,
    /// The reader thread; `None` after it was joined.
    thread: Option<JoinHandle<()>>,
}

impl Link {
    /// Opens `port` and starts the reader thread, which wakes `ctx` on every event.
    ///
    /// # Errors
    ///
    /// Returns the error of the serial port if it cannot be opened or configured.
    pub fn open(port: &str, ctx: egui::Context) -> serialport::Result<Self> {
        let mut serial = serialport::new(port, BAUD).timeout(READ_TIMEOUT).open()?;
        // The carrier board's auto-reset circuit holds the ESP32 in reset or in the
        // bootloader for some DTR and RTS combinations: release both.
        serial.write_data_terminal_ready(false)?;
        serial.write_request_to_send(false)?;

        let (event_tx, events) = channel();
        let (commands, command_rx) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let reader = Reader {
            serial,
            events: event_tx,
            commands: command_rx,
            ctx,
            stop: stop.clone(),
        };
        let thread = std::thread::Builder::new()
            .name("serial-reader".into())
            .spawn(move || reader.run())
            .map_err(|e| {
                serialport::Error::new(serialport::ErrorKind::Io(e.kind()), e.to_string())
            })?;

        Ok(Self {
            events,
            commands,
            stop,
            thread: Some(thread),
        })
    }

    /// Returns the next event, if one is waiting.
    pub fn try_event(&self) -> Option<Event> {
        match self.events.try_recv() {
            Ok(event) => Some(event),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Event::Closed(None)),
        }
    }

    /// Sends a request to the reader thread. Ignored if the thread has ended.
    pub fn send(&self, command: Command) {
        let _ = self.commands.send(command);
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The state of the reader thread.
struct Reader {
    /// The open port.
    serial: Box<dyn SerialPort>,
    /// Where events go.
    events: Sender<Event>,
    /// Where requests come from.
    commands: Receiver<Command>,
    /// Woken after every event.
    ctx: egui::Context,
    /// Set by [`Link`] to end the thread.
    stop: Arc<AtomicBool>,
}

impl Reader {
    /// Reads until stopped or the port fails, then reports [`Event::Closed`].
    fn run(mut self) {
        let mut stream = Vec::with_capacity(256 * 1024);
        let mut console = Vec::new();
        let mut chunk = vec![0; 64 * 1024];
        let mut last_heartbeat: Option<Instant> = None;
        let reason = loop {
            if self.stop.load(Ordering::Relaxed) {
                break None;
            }

            if last_heartbeat.is_none_or(|at| at.elapsed() >= HEARTBEAT) {
                self.send_packet(Kind::Command, &control::Command::Heartbeat.encode());
                last_heartbeat = Some(Instant::now());
            }

            self.handle_commands();
            match self.serial.read(&mut chunk) {
                Ok(n) => stream.extend_from_slice(chunk.get(..n).unwrap_or_default()),
                Err(e) if e.kind() == ErrorKind::TimedOut => {}
                Err(e) => break Some(e.to_string()),
            }

            self.drain(&mut stream, &mut console);
        };
        self.emit(Event::Closed(reason));
    }

    /// Carries out pending requests.
    fn handle_commands(&mut self) {
        while let Ok(command) = self.commands.try_recv() {
            match command {
                Command::ResetBoard => self.reset_board(),
                Command::Camera(camera) => self.send_packet(Kind::Command, &camera.encode()),
            }
        }
    }

    /// Holds `EN` low for 100 ms through `RTS`.
    fn reset_board(&mut self) {
        let _ = self.serial.write_request_to_send(true);
        std::thread::sleep(Duration::from_millis(100));
        let _ = self.serial.write_request_to_send(false);
    }

    /// Writes one packet; a failed write shows up as a missing settings answer.
    fn send_packet(&mut self, kind: Kind, payload: &[u8]) {
        let len = u32::try_from(payload.len()).unwrap_or(u32::MAX);
        let mut packet = encode_header(kind, len).to_vec();
        packet.extend_from_slice(payload);
        packet.extend_from_slice(&encode_trailer(kind, payload));
        let _ = self.serial.write_all(&packet);
    }

    /// Takes every complete packet and all noise off the front of `stream`.
    fn drain(&self, stream: &mut Vec<u8>, console: &mut Vec<u8>) {
        let mut at = 0;
        let mut skipped = 0;
        loop {
            match parse(stream.get(at..).unwrap_or_default()) {
                Parse::NeedMore => break,
                Parse::Skip(n) => {
                    self.collect_console(stream.get(at..at + n).unwrap_or_default(), console);
                    skipped += n;
                    at += n;
                }
                Parse::Packet { kind, payload, len } => {
                    self.handle_packet(kind, payload);
                    at += len;
                }
            }
        }

        stream.drain(..at);
        if skipped > 0 {
            self.emit(Event::Skipped(skipped));
        }
    }

    /// Reports one packet.
    fn handle_packet(&self, kind: Kind, payload: &[u8]) {
        let event = match kind {
            Kind::Log => Event::DeviceLog(String::from_utf8_lossy(payload).into_owned()),
            Kind::Jpeg => decode(payload).map_or(Event::DecodeFailed, Event::Frame),
            Kind::Raw => decode_raw(payload).map_or(Event::DecodeFailed, Event::Frame),
            Kind::Settings => match Settings::decode(payload) {
                Some(settings) => Event::Settings(settings),
                None => return,
            },
            Kind::Flow => match flow::Report::decode(payload) {
                Some(report) => Event::Flow(Box::new(report)),
                None => return,
            },
            Kind::Motion => match motion::Report::decode(payload) {
                Some(report) => Event::Motion(report),
                None => return,
            },
            // Commands go to the device; one coming back is an echo or noise.
            Kind::Command => return,
        };
        self.emit(event);
    }

    /// Collects text outside packets into lines and reports the readable ones.
    fn collect_console(&self, bytes: &[u8], line: &mut Vec<u8>) {
        for &byte in bytes {
            if byte == b'\n' || line.len() >= MAX_CONSOLE_LINE {
                let text = String::from_utf8_lossy(line).trim().to_owned();
                if is_readable(&text) {
                    self.emit(Event::Console(text));
                }

                line.clear();
            }

            if byte != b'\n' {
                line.push(byte);
            }
        }
    }

    /// Sends an event and wakes the UI.
    fn emit(&self, event: Event) {
        let _ = self.events.send(event);
        self.ctx.request_repaint();
    }
}

/// Decodes a JPEG into a texture image, or returns `None` if it is broken.
fn decode(jpeg: &[u8]) -> Option<Frame> {
    let rgba = image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)
        .ok()?
        .to_rgba8();
    let size = [rgba.width() as usize, rgba.height() as usize];
    let image = ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
    Some(Frame {
        image,
        jpeg: Some(jpeg.to_vec()),
        wire_size: jpeg.len(),
    })
}

/// Converts an uncompressed frame, or returns `None` if it is malformed.
fn decode_raw(payload: &[u8]) -> Option<Frame> {
    let (header, pixels) = RawHeader::split(payload)?;
    let image = crate::pixels::to_image(header, pixels)?;
    Some(Frame {
        image,
        jpeg: None,
        wire_size: payload.len(),
    })
}

/// Returns `true` for text worth showing: mostly printable, and not smooth. That rules out
/// line noise at a wrong baud rate, and the pixels of a damaged uncompressed frame: printable,
/// but neighbouring pixels differ by a few levels at most, which text rarely does.
fn is_readable(text: &str) -> bool {
    let chars = text.chars().count();
    let printable = text
        .chars()
        .filter(|c| c.is_ascii_graphic() || *c == ' ')
        .count();
    let bytes = text.as_bytes();
    let smooth = bytes
        .windows(2)
        .filter(|pair| pair[0].abs_diff(pair[1]) <= 2)
        .count();
    chars >= 3 && printable * 10 >= chars * 9 && (chars < 16 || smooth * 2 < bytes.len())
}

/// Lists the serial ports, USB bridges first.
pub fn ports() -> Vec<String> {
    let mut ports = serialport::available_ports().unwrap_or_default();
    ports.sort_by_key(|p| !matches!(p.port_type, serialport::SerialPortType::UsbPort(_)));
    ports.into_iter().map(|p| p.port_name).collect()
}

#[cfg(test)]
mod tests {
    use super::is_readable;

    #[test]
    fn boot_text_is_readable_and_noise_is_not() {
        assert!(
            is_readable("rst:0x1 (POWERON_RESET),boot:0x13"),
            "ROM boot line"
        );
        assert!(
            !is_readable("\u{fffd}\u{fffd}x\u{fffd}\u{fffd}"),
            "wrong-baud noise"
        );
        assert!(
            is_readable("clk_drv:0x00,q_drv:0x00,d_drv:0x00,cs0_drv:0x00,hd_drv:0x00,wp_drv:0x00"),
            "ROM line without spaces"
        );
        assert!(
            is_readable(
                "frames=22 format=Grayscale size=Qvga overflows=0 wait_us=4 flow_us=246220"
            ),
            "status line"
        );
        assert!(
            is_readable("Context { PC: 1074660855, PS: 396336, A0: 2148402654, A1: 1073605072 }"),
            "panic context"
        );
        assert!(
            !is_readable("GDD@4/?KMLLLLNOOOONNNNNNONMMMLKKJJJKKKKMMLLMMMMLJIGEDDECBB@??>=?CDFF"),
            "pixels of a damaged grayscale frame"
        );
    }
}
