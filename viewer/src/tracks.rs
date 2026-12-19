//! Keypoint tracks from the firmware's optical flow, kept for drawing.
//!
//! Every flow vector carries a track ID. The viewer chains the positions of each ID into a
//! short trail and forgets a track as soon as a report no longer contains it.

use std::collections::{HashMap, VecDeque};

use cam_protocol::flow;
use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};

use crate::theme;

/// Positions a trail keeps, newest last.
const TRAIL: usize = 12;

/// The tracks of the frames so far.
#[derive(Default)]
pub struct Tracks {
    /// Recent positions of each track, oldest first, in image pixels.
    trails: HashMap<u16, VecDeque<(u16, u16)>>,
    /// The last report, for the overlay text.
    last: Option<flow::Report>,
}

impl Tracks {
    /// Adds a report: extends the trails of its tracks and drops all others.
    pub fn update(&mut self, report: &flow::Report) {
        let mut trails = HashMap::with_capacity(report.vectors().len());
        for v in report.vectors() {
            let mut trail = self.trails.remove(&v.id).unwrap_or_else(|| {
                // A new track starts where the keypoint was in the frame before.
                let from = |now: u16, moved: i16| {
                    u16::try_from(i32::from(now) - i32::from(moved)).unwrap_or(now)
                };
                VecDeque::from([(from(v.x, v.dx), from(v.y, v.dy))])
            });
            trail.push_back((v.x, v.y));
            if trail.len() > TRAIL {
                trail.pop_front();
            }

            trails.insert(v.id, trail);
        }

        self.trails = trails;
        self.last = Some(*report);
    }

    /// Forgets all tracks, for example when the stream switches to JPEG.
    pub fn clear(&mut self) {
        self.trails.clear();
        self.last = None;
    }

    /// Returns the overlay text: matched of detected keypoints and the median motion.
    pub fn summary(&self) -> Option<String> {
        let report = self.last.as_ref()?;
        let median = |values: Vec<i16>| {
            let mut values = values;
            values.sort_unstable();
            values.get(values.len() / 2).copied().unwrap_or(0)
        };
        let dx = median(report.vectors().iter().map(|v| v.dx).collect());
        let dy = median(report.vectors().iter().map(|v| v.dy).collect());
        Some(format!(
            "flow {}/{} · median ({dx:+}, {dy:+}) px · {:.0} ms",
            report.matched,
            report.detected,
            f64::from(report.flow_us) / 1000.0
        ))
    }

    /// Draws the trails over the image at `rect`, which shows `size` pixels: older positions
    /// fainter, a dot at the current one.
    pub fn draw(&self, painter: &egui::Painter, rect: Rect, size: Vec2, mirror: bool) {
        let scale = rect.width() / size.x;
        let place = |(x, y): (u16, u16)| {
            let x = f32::from(x) * scale;
            let x = if mirror { rect.width() - x } else { x };
            rect.min + Vec2::new(x, f32::from(y) * scale)
        };

        for trail in self.trails.values() {
            let points: Vec<Pos2> = trail.iter().copied().map(place).collect();
            let steps = f32::from(u8::try_from(points.len()).unwrap_or(u8::MAX));
            for (age, pair) in (1u8..).zip(points.windows(2)) {
                let strength = f32::from(age) / steps;
                let color = theme::ACCENT.linear_multiply(0.25 + 0.75 * strength);
                painter.line_segment([pair[0], pair[1]], Stroke::new(1.5, color));
            }

            if let Some(&now) = points.last() {
                painter.circle_filled(now, 2.5, theme::ACCENT);
                painter.circle_stroke(now, 2.5, Stroke::new(1.0, Color32::from_black_alpha(160)));
            }
        }
    }
}
