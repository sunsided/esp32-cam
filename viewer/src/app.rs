//! The viewer window: connection, live image, statistics and console.

use std::collections::VecDeque;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use eframe::egui::{
    self, Align, Align2, Color32, ColorImage, CornerRadius, FontId, Layout, Margin, Pos2, Rect,
    RichText, Sense, Shape, Stroke, StrokeKind, TextureHandle, TextureOptions, Vec2,
};

use cam_protocol::control::{self, Settings};
use cam_protocol::{MAX_IMAGE, motion};
use ov3660::{FrameSize, PixelFormat};

use crate::calibrate::{Calibrator, Setup};
use crate::link::{self, Command, Event, Link};
use crate::stats::Stats;
use crate::theme;
use crate::tracks::Tracks;

/// Console lines kept.
const CONSOLE_LINES: usize = 400;

/// Where a console line came from, which sets its color.
#[derive(Copy, Clone)]
enum Source {
    /// A log packet from the firmware.
    Device,
    /// Text outside packets: ROM boot messages, panics.
    Raw,
    /// The viewer itself.
    App,
}

/// The last image, kept for a snapshot.
enum Snapshot {
    /// A JPEG as the camera made it.
    Jpeg(Vec<u8>),
    /// An uncompressed frame, converted for display.
    Pixels(ColorImage),
}

impl Snapshot {
    /// Writes the image to `path`: the JPEG bytes, or the pixels as PNG.
    fn write(&self, path: &str) -> std::io::Result<()> {
        match self {
            Self::Jpeg(jpeg) => std::fs::write(path, jpeg),
            Self::Pixels(image) => {
                let [width, height] = image.resolution();
                let rgba: Vec<u8> = image.pixels().iter().flat_map(Color32::to_array).collect();
                let buffer = image::RgbaImage::from_raw(
                    u32::try_from(width).unwrap_or(0),
                    u32::try_from(height).unwrap_or(0),
                    rgba,
                )
                .ok_or_else(|| std::io::Error::other("image size mismatch"))?;
                buffer.save(path).map_err(std::io::Error::other)
            }
        }
    }
}

/// The viewer state.
pub struct Viewer {
    /// The serial ports found at the last refresh.
    ports: Vec<String>,
    /// The port chosen in the selector.
    port: String,
    /// The open link, if connected.
    link: Option<Link>,
    /// The texture of the last image.
    texture: Option<TextureHandle>,
    /// The last image, for snapshots: the JPEG as received, or the converted pixels of an
    /// uncompressed frame.
    last_image: Option<Snapshot>,
    /// When the last image arrived.
    last_frame_at: Option<Instant>,
    /// Stream statistics.
    stats: Stats,
    /// Console lines, oldest first, at most [`CONSOLE_LINES`].
    console: VecDeque<(Source, String)>,
    /// Shows the image at its pixel size instead of fitting it.
    one_to_one: bool,
    /// Mirrors the preview, for a selfie view.
    mirror: bool,
    /// The camera settings as the device last reported them; `None` until it did.
    settings: Option<Settings>,
    /// The motion found in the image on screen; `None` for an uncompressed image, which the
    /// device does not analyze.
    motion: Option<motion::Report>,
    /// The motion report before [`motion`](Self::motion), for regions seen twice.
    previous_motion: Option<motion::Report>,
    /// Which motion regions to draw.
    motion_view: MotionView,
    /// Keypoint tracks of the uncompressed frames.
    tracks: Tracks,
    /// Draws the keypoint tracks over the image.
    show_flow: bool,
    /// Camera calibration from views of a grid board.
    calibrator: Calibrator,
}

/// Which motion regions the viewer draws.
struct MotionView {
    /// Draws the motion regions over the image.
    show: bool,
    /// Hides regions smaller than this many blocks.
    min_blocks: u16,
    /// Shows only regions that overlap a region of the previous report.
    seen_twice: bool,
}

impl Viewer {
    /// Creates the viewer, installs the theme and connects to the first USB serial port.
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::install(&cc.egui_ctx);
        let ports = link::ports();
        let mut viewer = Self {
            port: ports.first().cloned().unwrap_or_default(),
            ports,
            link: None,
            texture: None,
            last_image: None,
            last_frame_at: None,
            stats: Stats::default(),
            console: VecDeque::new(),
            one_to_one: false,
            mirror: false,
            settings: None,
            motion: None,
            previous_motion: None,
            tracks: Tracks::default(),
            show_flow: true,
            calibrator: Calibrator::default(),
            motion_view: MotionView {
                show: true,
                min_blocks: 2,
                seen_twice: false,
            },
        };
        if !viewer.port.is_empty() {
            viewer.connect(&cc.egui_ctx);
        }

        viewer
    }

    /// Opens the chosen port.
    fn connect(&mut self, ctx: &egui::Context) {
        self.link = None;
        match Link::open(&self.port, ctx.clone()) {
            Ok(link) => {
                // The board may not restart on open: ask for its settings.
                link.send(Command::Camera(control::Command::GetSettings));
                self.link = Some(link);
                self.stats = Stats::default();
                self.settings = None;
                self.log(
                    Source::App,
                    format!("connected to {} at {} baud", self.port, link::BAUD),
                );
            }
            Err(e) => self.log(Source::App, format!("cannot open {}: {e}", self.port)),
        }
    }

    /// Appends a console line.
    fn log(&mut self, source: Source, text: String) {
        self.console.push_back((source, text));
        if self.console.len() > CONSOLE_LINES {
            self.console.pop_front();
        }
    }

    /// Applies every event the reader thread reported.
    fn pump_events(&mut self, ctx: &egui::Context) {
        self.calibrator.poll();
        let mut events = Vec::new();
        if let Some(link) = &self.link {
            while let Some(event) = link.try_event() {
                events.push(event);
            }
        }

        for event in events {
            self.apply(event, ctx);
        }

        self.stats.tick();
    }

    /// Applies one event.
    fn apply(&mut self, event: Event, ctx: &egui::Context) {
        match event {
            Event::Frame(frame) => self.show_frame(frame, ctx),
            Event::DecodeFailed => self.stats.decode_failures += 1,
            Event::DeviceLog(text) => self.log(Source::Device, text),
            Event::Console(text) => self.log(Source::Raw, text),
            Event::Settings(settings) => self.settings = Some(settings),
            Event::Motion(report) => self.previous_motion = self.motion.replace(report),
            Event::Flow(report) => self.tracks.update(&report),
            Event::Skipped(n) => self.stats.skipped += n as u64,
            Event::Closed(reason) => {
                self.link = None;
                let why = reason.unwrap_or_else(|| "closed".into());
                self.log(Source::App, format!("disconnected: {why}"));
            }
        }
    }

    /// Uploads a new image to the texture and records it.
    fn show_frame(&mut self, frame: link::Frame, ctx: &egui::Context) {
        self.stats
            .record_frame(frame.wire_size, frame.image.resolution());
        self.calibrator.observe(&frame.image);
        let snapshot = if let Some(jpeg) = frame.jpeg {
            self.tracks.clear();
            Snapshot::Jpeg(jpeg)
        } else {
            self.motion = None;
            self.previous_motion = None;
            Snapshot::Pixels(frame.image.clone())
        };
        match &mut self.texture {
            Some(texture) => texture.set(frame.image, TextureOptions::LINEAR),
            None => {
                self.texture =
                    Some(ctx.load_texture("camera", frame.image, TextureOptions::LINEAR));
            }
        }

        self.last_image = Some(snapshot);
        self.last_frame_at = Some(Instant::now());
    }

    /// Returns the size and sensor orientation of the image on screen, for calibration;
    /// `None` before the first image and the first settings.
    fn calibration_setup(&self) -> Option<Setup> {
        let settings = self.settings.as_ref()?;
        let [width, height] = self.stats.resolution?;
        Some(Setup {
            size: [width, height],
            mirror: settings.mirror,
            flip: settings.flip,
        })
    }

    /// Returns `true` if images arrived within the last second.
    fn is_live(&self) -> bool {
        self.link.is_some()
            && self
                .last_frame_at
                .is_some_and(|t| t.elapsed().as_secs_f32() < 1.0)
    }

    /// Writes the last image to `snapshots/`, JPEG as received or PNG, and logs the path.
    fn save_snapshot(&mut self) {
        let Some(snapshot) = &self.last_image else {
            return;
        };
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        let extension = match snapshot {
            Snapshot::Jpeg(_) => "jpg",
            Snapshot::Pixels(_) => "png",
        };
        let path = format!("snapshots/esp32cam-{stamp}.{extension}");
        let result = std::fs::create_dir_all("snapshots").and_then(|()| snapshot.write(&path));
        let text = match result {
            Ok(()) => format!("saved {path}"),
            Err(e) => format!("cannot save {path}: {e}"),
        };
        self.log(Source::App, text);
    }

    /// Draws the title bar with the live indicator.
    fn header(&self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("◉").size(22.0).color(theme::ACCENT));
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                ui.label(RichText::new("ESP32-CAM").size(18.0).strong());
                ui.label(
                    RichText::new("OV3660 · JPEG over USB serial")
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                );
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                status_pill(ui, self.is_live(), self.link.is_some());
            });
        });
    }

    /// Draws the left column: connection, stream statistics and capture options.
    fn sidebar(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                card(ui, "CONNECTION", |ui| self.connection_controls(ui));
                card(ui, "CAMERA", |ui| self.camera_controls(ui));
                card(ui, "STREAM", |ui| self.stream_stats(ui));
                card(ui, "CAPTURE", |ui| self.capture_controls(ui));
                card(ui, "CALIBRATION", |ui| {
                    let setup = self.calibration_setup();
                    self.calibrator.controls(ui, setup);
                });
            });
    }

    /// Port selector, connect and reset.
    fn connection_controls(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt("port")
                .selected_text(if self.port.is_empty() {
                    "no port"
                } else {
                    &self.port
                })
                .width(ui.available_width() - 40.0)
                .show_ui(ui, |ui| {
                    for port in &self.ports {
                        ui.selectable_value(&mut self.port, port.clone(), port);
                    }
                });
            if ui.button("⟳").on_hover_text("Refresh ports").clicked() {
                self.ports = link::ports();
            }
        });

        ui.horizontal(|ui| {
            let connected = self.link.is_some();
            let label = if connected { "Disconnect" } else { "Connect" };
            if primary_button(ui, label, !connected).clicked() {
                if connected {
                    self.link = None;
                    self.log(Source::App, "disconnected".into());
                } else {
                    self.connect(ui.ctx());
                }
            }

            let reset = ui.add_enabled(connected, egui::Button::new("Reset board"));
            if reset.on_hover_text("Pulse EN through RTS").clicked()
                && let Some(link) = &self.link
            {
                link.send(Command::ResetBoard);
                self.log(Source::App, "reset board".into());
            }
        });
    }

    /// Resolution, quality, switches and flash; disabled until the device reported its
    /// settings.
    fn camera_controls(&mut self, ui: &mut egui::Ui) {
        let Some(mut settings) = self.settings else {
            ui.label(RichText::new("waiting for the device…").color(theme::TEXT_MUTED));
            return;
        };

        let mut commands = Vec::new();
        pixel_format_selector(ui, &mut settings, &mut commands);
        frame_size_selector(ui, &mut settings, &mut commands);
        quality_slider(ui, &mut settings, &mut commands);
        switches(ui, &mut settings, &mut commands);
        flash_slider(ui, &mut settings, &mut commands);

        // Show the change at once; the device's answer replaces it.
        self.settings = Some(settings);
        if let Some(link) = &self.link {
            for command in commands {
                link.send(Command::Camera(command));
            }
        }
    }

    /// Stat tiles, sparklines and error counters.
    fn stream_stats(&self, ui: &mut egui::Ui) {
        let resolution = self
            .stats
            .resolution
            .map_or("—".to_owned(), |[w, h]| format!("{w}×{h}"));
        let tile = (ui.available_width() - 8.0) / 2.0;
        ui.horizontal(|ui| {
            stat_tile(
                ui,
                tile,
                "FPS",
                &format!("{:.1}", self.stats.fps()),
                theme::ACCENT,
            );
            stat_tile(
                ui,
                tile,
                "KB/s",
                &format!("{:.0}", self.stats.kbps()),
                theme::ACCENT_WARM,
            );
        });
        ui.horizontal(|ui| {
            stat_tile(
                ui,
                tile,
                "FRAME",
                &format!("{:.1} KB", kib(self.stats.last_size)),
                theme::TEXT,
            );
            stat_tile(ui, tile, "SIZE", &resolution, theme::TEXT);
        });

        sparkline(ui, "frame rate", &self.stats.fps_history, theme::ACCENT);
        sparkline(
            ui,
            "throughput",
            &self.stats.kbps_history,
            theme::ACCENT_WARM,
        );
        ui.add_space(4.0);
        counter(ui, "images", self.stats.frames, theme::TEXT);
        counter(
            ui,
            "bytes outside packets",
            self.stats.skipped,
            theme::TEXT_MUTED,
        );
        let failures_color = if self.stats.decode_failures > 0 {
            theme::DANGER
        } else {
            theme::TEXT_MUTED
        };
        counter(
            ui,
            "decode failures",
            self.stats.decode_failures,
            failures_color,
        );
    }

    /// Snapshot and view options.
    fn capture_controls(&mut self, ui: &mut egui::Ui) {
        let can_save = self.last_image.is_some();
        if ui
            .add_enabled(can_save, egui::Button::new("📷  Save snapshot"))
            .clicked()
        {
            self.save_snapshot();
        }

        ui.checkbox(&mut self.one_to_one, "Pixel size (1:1)");
        ui.checkbox(&mut self.mirror, "Mirror preview");
        self.motion_controls(ui);
    }

    /// Motion region display and filters. Disabled outside JPEG, where the device does not
    /// detect motion.
    fn motion_controls(&mut self, ui: &mut egui::Ui) {
        let jpeg = self
            .settings
            .is_none_or(|settings| pixel_format(&settings) == PixelFormat::Jpeg);
        ui.add_enabled_ui(jpeg, |ui| {
            ui.checkbox(&mut self.motion_view.show, "Motion regions");
            ui.add_enabled_ui(self.motion_view.show, |ui| {
                ui.add(
                    egui::Slider::new(&mut self.motion_view.min_blocks, 1..=24).text("min. blocks"),
                );
                ui.checkbox(&mut self.motion_view.seen_twice, "Only regions seen twice");
            });
        })
        .response
        .on_disabled_hover_text("motion detection runs on JPEG images only");

        ui.add_enabled_ui(!jpeg, |ui| {
            ui.checkbox(&mut self.show_flow, "Optical flow (tracks)");
        })
        .response
        .on_disabled_hover_text("optical flow runs on uncompressed formats only");
    }

    /// Draws the console with color per source, newest at the bottom.
    fn console(&self, ui: &mut egui::Ui) {
        ui.label(
            RichText::new("CONSOLE")
                .size(11.0)
                .color(theme::TEXT_MUTED)
                .strong(),
        );
        egui::ScrollArea::vertical()
            .stick_to_bottom(true)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (source, text) in &self.console {
                    let (tag, color) = match source {
                        Source::Device => ("dev", theme::ACCENT),
                        Source::Raw => ("raw", theme::TEXT_MUTED),
                        Source::App => ("app", theme::ACCENT_WARM),
                    };
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(tag).monospace().color(color));
                        ui.label(RichText::new(text).monospace().color(theme::TEXT));
                    });
                }
            });
    }

    /// Draws the image, fitted and framed, with a status overlay; or a waiting screen.
    fn stage(&self, ui: &mut egui::Ui) {
        let available = ui.available_rect_before_wrap();
        let Some(texture) = &self.texture else {
            waiting_screen(ui, available, self.link.is_some());
            return;
        };

        let size = texture.resolution_vec2();
        let scale = if self.one_to_one {
            1.0
        } else {
            (available.size() / size).min_elem()
        };
        let rect = Rect::from_center_size(available.center(), size * scale);
        let painter = ui.painter_at(available);
        painter.rect_filled(rect.expand(6.0), CornerRadius::same(14), theme::SURFACE);
        let uv = if self.mirror {
            Rect::from_min_max(Pos2::new(1.0, 0.0), Pos2::new(0.0, 1.0))
        } else {
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0))
        };
        egui::Image::new((texture.id(), rect.size()))
            .uv(uv)
            .corner_radius(CornerRadius::same(10))
            .paint_at(ui, rect);
        let border = if self.is_live() {
            theme::ACCENT.linear_multiply(0.5)
        } else {
            theme::BORDER
        };
        painter.rect_stroke(
            rect,
            CornerRadius::same(10),
            Stroke::new(1.0, border),
            StrokeKind::Outside,
        );
        if self.motion_view.show
            && let Some(report) = &self.motion
            && is_for_image(report, size)
        {
            let previous = self
                .motion_view
                .seen_twice
                .then(|| self.previous_motion.as_ref().map(|p| p.regions.as_slice()))
                .map(Option::unwrap_or_default);
            let regions = motion::filter(
                report.regions.as_slice(),
                self.motion_view.min_blocks,
                previous,
            );
            draw_motion(&painter, rect, size, regions, self.mirror);
        }

        if self.show_flow {
            self.tracks.draw(&painter, rect, size, self.mirror);
        }

        self.calibrator.draw(&painter, rect, size, self.mirror);

        self.hud(&painter, rect);
    }

    /// Draws the overlay in the lower left corner of the image.
    fn hud(&self, painter: &egui::Painter, image: Rect) {
        let resolution = self
            .stats
            .resolution
            .map_or(String::new(), |[w, h]| format!("{w}×{h}"));
        let motion = self.motion.map_or(String::new(), |report| {
            let blocks = f64::from(report.columns) * f64::from(report.rows);
            let share = f64::from(report.changed) * 100.0 / blocks.max(1.0);
            format!(
                "  ·  motion {share:.0} % in {:.0} ms",
                f64::from(report.analysis_us) / 1000.0
            )
        });
        let flow = self
            .tracks
            .summary()
            .map_or(String::new(), |summary| format!("  ·  {summary}"));
        let text = format!(
            "{resolution}  ·  {:.1} fps  ·  {:.1} KB{motion}{flow}",
            self.stats.fps(),
            kib(self.stats.last_size)
        );
        let galley = painter.layout_no_wrap(text, FontId::monospace(12.0), theme::TEXT);
        let pos = image.left_bottom() + Vec2::new(12.0, -12.0 - galley.size().y);
        let backdrop = Rect::from_min_size(pos, galley.size()).expand2(Vec2::new(8.0, 4.0));
        painter.rect_filled(
            backdrop,
            CornerRadius::same(6),
            Color32::from_black_alpha(170),
        );
        painter.galley(pos, galley, theme::TEXT);
    }
}

impl eframe::App for Viewer {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.pump_events(&ctx);

        let bar = egui::Frame::new()
            .fill(theme::SURFACE)
            .inner_margin(Margin::symmetric(16, 10));
        egui::Panel::top("header")
            .frame(bar)
            .show(ui, |ui| self.header(ui));

        let side = egui::Frame::new()
            .fill(theme::BACKGROUND)
            .inner_margin(Margin::same(12));
        egui::Panel::left("sidebar")
            .frame(side)
            .exact_size(300.0)
            .show_separator_line(false)
            .show(ui, |ui| self.sidebar(ui));

        let bottom = egui::Frame::new()
            .fill(theme::SURFACE)
            .inner_margin(Margin::symmetric(16, 10));
        egui::Panel::bottom("console")
            .frame(bottom)
            .resizable(true)
            .default_size(150.0)
            .show(ui, |ui| self.console(ui));

        let center = egui::Frame::new()
            .fill(theme::BACKGROUND)
            .inner_margin(Margin::same(16));
        egui::CentralPanel::default()
            .frame(center)
            .show(ui, |ui| self.stage(ui));

        // Keep the live indicator and the rates moving without new events.
        ctx.request_repaint_after(std::time::Duration::from_millis(250));
    }
}

/// Converts bytes to KiB for display.
#[expect(clippy::cast_precision_loss, reason = "image sizes are far below 2^52")]
fn kib(bytes: usize) -> f32 {
    bytes as f32 / 1024.0
}

/// Draws a titled card with a raised background.
fn card(ui: &mut egui::Ui, title: &str, body: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(theme::SURFACE)
        .stroke(Stroke::new(1.0, theme::BORDER))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(title)
                    .size(11.0)
                    .color(theme::TEXT_MUTED)
                    .strong(),
            );
            ui.add_space(2.0);
            body(ui);
        });
    ui.add_space(10.0);
}

/// Draws a button in the accent color when `emphasized`.
fn primary_button(ui: &mut egui::Ui, label: &str, emphasized: bool) -> egui::Response {
    let button = if emphasized {
        egui::Button::new(RichText::new(label).color(theme::BACKGROUND).strong())
            .fill(theme::ACCENT)
    } else {
        egui::Button::new(label)
    };
    ui.add(button)
}

/// Draws the LIVE / IDLE / OFFLINE pill with a pulsing dot.
fn status_pill(ui: &mut egui::Ui, live: bool, connected: bool) {
    let (label, color) = match (live, connected) {
        (true, _) => ("LIVE", theme::ACCENT),
        (false, true) => ("WAITING", theme::ACCENT_WARM),
        (false, false) => ("OFFLINE", theme::DANGER),
    };
    let (rect, _) = ui.allocate_exact_size(Vec2::new(104.0, 28.0), Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(14), color.linear_multiply(0.15));
    painter.rect_stroke(
        rect,
        CornerRadius::same(14),
        Stroke::new(1.0, color.linear_multiply(0.6)),
        StrokeKind::Inside,
    );
    let pulse = if live { pulse(ui) } else { 1.0 };
    let dot = Pos2::new(rect.left() + 16.0, rect.center().y);
    painter.circle_filled(dot, 4.0 + 2.0 * pulse, color.linear_multiply(0.25 * pulse));
    painter.circle_filled(dot, 4.0, color);
    painter.text(
        Pos2::new(rect.left() + 30.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(12.0),
        color,
    );
}

/// Returns a value that swings between 0 and 1 once a second, and keeps repainting.
fn pulse(ui: &egui::Ui) -> f32 {
    ui.ctx().request_repaint();
    #[expect(clippy::cast_possible_truncation, reason = "a phase in 0..1")]
    let phase = (ui.input(|i| i.time) % 1.0) as f32;
    (phase * std::f32::consts::TAU).sin() * 0.5 + 0.5
}

/// Draws one statistic as a tile `width` points wide: a large value with a small label.
fn stat_tile(ui: &mut egui::Ui, width: f32, label: &str, value: &str, color: Color32) {
    egui::Frame::new()
        .fill(theme::SURFACE_RAISED)
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            // The frame margin is 10 points on each side.
            ui.set_width(width - 20.0);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                ui.label(RichText::new(label).size(10.0).color(theme::TEXT_MUTED));
                ui.label(RichText::new(value).size(20.0).strong().color(color));
            });
        });
}

/// Draws a labeled count on one line.
fn counter(ui: &mut egui::Ui, label: &str, value: u64, color: Color32) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(12.0).color(theme::TEXT_MUTED));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new(value.to_string()).monospace().color(color));
        });
    });
}

/// Draws a small area chart of `values`, scaled to their maximum.
fn sparkline(ui: &mut egui::Ui, label: &str, values: &VecDeque<f32>, color: Color32) {
    ui.label(RichText::new(label).size(10.0).color(theme::TEXT_MUTED));
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 36.0), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(6), theme::SURFACE_RAISED);
    let max = values.iter().copied().fold(0.0_f32, f32::max).max(1.0);
    #[expect(clippy::cast_precision_loss, reason = "at most 120 samples")]
    let step = rect.width() / (values.len().max(2) - 1) as f32;
    #[expect(clippy::cast_precision_loss, reason = "at most 120 samples")]
    let points: Vec<Pos2> = values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            Pos2::new(
                rect.left() + i as f32 * step,
                rect.bottom() - 3.0 - (v / max) * (rect.height() - 8.0),
            )
        })
        .collect();
    if points.len() < 2 {
        return;
    }

    // One convex quad per segment: the area under a line is not convex as a whole.
    for pair in points.windows(2) {
        if let [a, b] = pair {
            let quad = vec![
                *a,
                *b,
                Pos2::new(b.x, rect.bottom()),
                Pos2::new(a.x, rect.bottom()),
            ];
            painter.add(Shape::convex_polygon(
                quad,
                color.linear_multiply(0.12),
                Stroke::NONE,
            ));
        }
    }

    painter.add(Shape::line(points, Stroke::new(1.5, color)));
}

/// Draws the screen shown before the first image: a pulsing ring and a hint.
fn waiting_screen(ui: &mut egui::Ui, rect: Rect, connected: bool) {
    let painter = ui.painter_at(rect);
    let p = pulse(ui);
    let center = rect.center() - Vec2::new(0.0, 20.0);
    painter.circle_stroke(
        center,
        28.0 + 10.0 * p,
        Stroke::new(2.0, theme::ACCENT.linear_multiply(1.0 - p)),
    );
    painter.circle_filled(center, 10.0, theme::ACCENT);
    let hint = if connected {
        "Waiting for images…"
    } else {
        "Not connected: choose the ESP32-CAM port and press Connect"
    };
    painter.text(
        center + Vec2::new(0.0, 56.0),
        Align2::CENTER_CENTER,
        hint,
        FontId::proportional(15.0),
        theme::TEXT_MUTED,
    );
}

/// Returns the short name of a frame size, such as `VGA`.
fn frame_size_name(size: FrameSize) -> String {
    format!("{size:?}").to_uppercase()
}

/// Draws the resolution selector.
fn frame_size_selector(
    ui: &mut egui::Ui,
    settings: &mut Settings,
    commands: &mut Vec<control::Command>,
) {
    let current = FrameSize::ALL
        .get(usize::from(settings.frame_size))
        .copied()
        .unwrap_or_default();
    let label = |size: FrameSize| {
        let (w, h) = size.dimensions();
        format!("{}  ·  {w}×{h}", frame_size_name(size))
    };
    egui::ComboBox::from_id_salt("frame_size")
        .selected_text(label(current))
        .width(ui.available_width())
        .show_ui(ui, |ui| {
            let format = pixel_format(settings);
            for (index, size) in (0u8..).zip(FrameSize::ALL) {
                let fits = fits(format, size);
                let option =
                    ui.add_enabled(fits, egui::Button::selectable(size == current, label(size)));
                if option
                    .on_disabled_hover_text("larger than the 128 KB frame buffer")
                    .clicked()
                    && size != current
                {
                    settings.frame_size = index;
                    commands.push(control::Command::FrameSize(index));
                }
            }
        });
}

/// Draws the JPEG quality slider; sends when the drag ends, not on every step.
fn quality_slider(
    ui: &mut egui::Ui,
    settings: &mut Settings,
    commands: &mut Vec<control::Command>,
) {
    ui.label(
        RichText::new("JPEG quantization (lower is finer)")
            .size(11.0)
            .color(theme::TEXT_MUTED),
    );
    let response = ui.add(egui::Slider::new(&mut settings.quality, 4..=63));
    if response.drag_stopped() || (response.changed() && !response.dragged()) {
        commands.push(control::Command::Quality(settings.quality));
    }
}

/// Draws the switches in two columns.
fn switches(ui: &mut egui::Ui, settings: &mut Settings, commands: &mut Vec<control::Command>) {
    egui::Grid::new("switches")
        .num_columns(2)
        .spacing([16.0, 4.0])
        .show(ui, |ui| {
            toggle(
                ui,
                "Auto exposure",
                &mut settings.auto_exposure,
                commands,
                control::Command::AutoExposure,
            );
            toggle(
                ui,
                "Mirror",
                &mut settings.mirror,
                commands,
                control::Command::Mirror,
            );
            ui.end_row();
            toggle(
                ui,
                "Auto gain",
                &mut settings.auto_gain,
                commands,
                control::Command::AutoGain,
            );
            toggle(
                ui,
                "Flip",
                &mut settings.flip,
                commands,
                control::Command::Flip,
            );
            ui.end_row();
            toggle(
                ui,
                "Auto white bal.",
                &mut settings.auto_white_balance,
                commands,
                control::Command::AutoWhiteBalance,
            );
            toggle(
                ui,
                "Color bars",
                &mut settings.test_pattern,
                commands,
                control::Command::TestPattern,
            );
            ui.end_row();
        });
}

/// Draws one switch and queues `command` with its new state when clicked.
fn toggle(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut bool,
    commands: &mut Vec<control::Command>,
    command: fn(bool) -> control::Command,
) {
    if ui.checkbox(value, label).changed() {
        commands.push(command(*value));
    }
}

/// Draws the flash LED slider. The firmware caps the duty at 50 %.
fn flash_slider(ui: &mut egui::Ui, settings: &mut Settings, commands: &mut Vec<control::Command>) {
    ui.label(
        RichText::new("Flash LED")
            .size(11.0)
            .color(theme::TEXT_MUTED),
    );
    let response = ui.add(egui::Slider::new(&mut settings.flash, 0..=50).suffix(" %"));
    if response.drag_stopped() || (response.changed() && !response.dragged()) {
        commands.push(control::Command::Flash(settings.flash));
    }
}

/// Returns the pixel format of the settings, JPEG if the index is unknown.
fn pixel_format(settings: &Settings) -> PixelFormat {
    PixelFormat::ALL
        .get(usize::from(settings.pixel_format))
        .copied()
        .unwrap_or_default()
}

/// Returns `true` if a frame of `size` in `format` fits the firmware's buffer. JPEG always
/// does; the firmware drops single images that do not.
fn fits(format: PixelFormat, size: FrameSize) -> bool {
    let (width, height) = size.dimensions();
    format
        .bytes_per_pixel()
        .is_none_or(|bpp| usize::from(width) * usize::from(height) * usize::from(bpp) <= MAX_IMAGE)
}

/// Returns the display name of a pixel format.
fn pixel_format_name(format: PixelFormat) -> &'static str {
    match format {
        PixelFormat::Jpeg => "JPEG",
        PixelFormat::Yuv422 => "YUV 4:2:2",
        PixelFormat::Grayscale => "Grayscale",
        PixelFormat::Rgb565 => "RGB565",
        PixelFormat::Raw => "Raw Bayer (as luminance)",
    }
}

/// Draws the pixel format selector. A format whose frame at the current size would not fit
/// the firmware's buffer also switches to the largest size that fits.
fn pixel_format_selector(
    ui: &mut egui::Ui,
    settings: &mut Settings,
    commands: &mut Vec<control::Command>,
) {
    let current = pixel_format(settings);
    let size = FrameSize::ALL
        .get(usize::from(settings.frame_size))
        .copied()
        .unwrap_or_default();
    egui::ComboBox::from_id_salt("pixel_format")
        .selected_text(pixel_format_name(current))
        .width(ui.available_width())
        .show_ui(ui, |ui| {
            for (index, format) in (0u8..).zip(PixelFormat::ALL) {
                let option = ui.selectable_label(format == current, pixel_format_name(format));
                let fitting = largest_fitting(format, size);
                let option = match fitting {
                    Some(smaller) if smaller != size => {
                        option.on_hover_text(format!("switches to {}", frame_size_name(smaller)))
                    }
                    _ => option,
                };
                if !option.clicked() || format == current {
                    continue;
                }

                if let Some(smaller) = fitting.filter(|smaller| *smaller != size) {
                    let size_index = FrameSize::ALL.iter().position(|s| *s == smaller);
                    let size_index = u8::try_from(size_index.unwrap_or(0)).unwrap_or(0);
                    settings.frame_size = size_index;
                    commands.push(control::Command::FrameSize(size_index));
                }

                settings.pixel_format = index;
                commands.push(control::Command::PixelFormat(index));
            }
        });
}

/// Returns `size` if a frame of it in `format` fits the firmware's buffer, otherwise the
/// largest size below it that does; `None` if none does.
fn largest_fitting(format: PixelFormat, size: FrameSize) -> Option<FrameSize> {
    FrameSize::ALL
        .into_iter()
        .filter(|candidate| *candidate <= size && fits(format, *candidate))
        .max()
}

/// Returns `true` if the report's block grid matches an image of `size` pixels. Images
/// larger than the detector holds come without a report, and the last one must not be
/// drawn over them.
fn is_for_image(report: &motion::Report, size: Vec2) -> bool {
    let matches = |blocks: u16, pixels: f32| (f32::from(blocks) * 8.0 - pixels).abs() < 8.0;
    matches(report.columns, size.x) && matches(report.rows, size.y)
}

/// Draws the motion regions over the image at `rect`, which shows `size` pixels. A region
/// counts 8×8 pixel blocks.
fn draw_motion<'a>(
    painter: &egui::Painter,
    rect: Rect,
    size: Vec2,
    regions: impl Iterator<Item = &'a motion::Region>,
    mirror: bool,
) {
    let scale = rect.width() / size.x;
    for region in regions {
        let left = f32::from(region.left) * 8.0 * scale;
        let right = (f32::from(region.right) + 1.0) * 8.0 * scale;
        let (left, right) = if mirror {
            (rect.width() - right, rect.width() - left)
        } else {
            (left, right)
        };
        let top = f32::from(region.top) * 8.0 * scale;
        let bottom = (f32::from(region.bottom) + 1.0) * 8.0 * scale;
        let area = Rect::from_min_max(
            rect.min + Vec2::new(left, top),
            rect.min + Vec2::new(right, bottom),
        )
        .intersect(rect);
        painter.rect_filled(
            area,
            CornerRadius::same(2),
            theme::ACCENT_WARM.linear_multiply(0.12),
        );
        painter.rect_stroke(
            area,
            CornerRadius::same(2),
            Stroke::new(1.5, theme::ACCENT_WARM),
            StrokeKind::Inside,
        );
    }
}
