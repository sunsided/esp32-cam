//! # ESP32-CAM viewer
//!
//! Shows the live JPEG stream of an ESP32-CAM that runs the firmware in `../firmware`, over
//! the USB-serial bridge of its carrier board.
//!
//! ```mermaid
//! flowchart LR
//!     port[serial port] --> reader[reader thread:<br/>find packets, decode JPEG]
//!     reader -->|events| ui[egui: texture, stats, console]
//!     ui -->|reset| reader
//! ```

mod app;
mod calibrate;
mod link;
mod pixels;
mod stats;
mod theme;
mod tracks;

/// Opens the viewer window.
fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("ESP32-CAM viewer")
            .with_inner_size([1180.0, 760.0])
            .with_min_inner_size([760.0, 520.0]),
        ..Default::default()
    };
    eframe::run_native(
        "ESP32-CAM viewer",
        options,
        Box::new(|cc| Ok(Box::new(app::Viewer::new(cc)))),
    )
}
