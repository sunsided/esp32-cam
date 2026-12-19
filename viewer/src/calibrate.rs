//! Camera calibration from views of a grid board: collects steady views, solves in the
//! background and saves the result.
//!
//! ```mermaid
//! stateDiagram-v2
//!     [*] --> Detecting: Detect grid
//!     Detecting --> Detecting: frame (crossings)
//!     Detecting --> Collected: Add view (steady)
//!     Collected --> Detecting
//!     Collected --> Solving: Solve (4+ views)
//!     Solving --> Solved
//!     Solved --> [*]: Save
//! ```

use std::thread::JoinHandle;

use cam_calibration::{
    Calibration, Crossing, ESP32_CAM_QVGA, MIN_CROSSINGS, View, calibrate, detect, fit_homography,
    fit_pose,
};
use eframe::egui::{self, Color32, ColorImage, Painter, Rect, RichText, Stroke, Vec2};
use nalgebra::Point2;

use crate::theme;

/// Grid spacing on the board, in millimetres.
const SPACING_MM: f64 = 10.0;

/// Fewest views [`Calibrator::solve`] starts with.
const MIN_VIEWS: usize = 4;

/// Reprojection error, in pixels, above which a fit counts as poor, over the views used or
/// the views held out. A good fit stays below about 0.5 px.
const POOR_RMS_PX: f64 = 1.0;

/// Distance of the principal point from the image centre, as a share of the image size,
/// above which it is implausible for a camera module.
const OFF_CENTRE: f64 = 0.15;

/// With this many views or more, every fourth one is held out to check the result.
const HOLD_OUT_FROM: usize = 8;

/// Largest movement, in pixels, of a crossing between two frames for the view to count as
/// steady. Frames arrive about 0.6 s apart and are exposed for milliseconds, so a board that
/// drifts this far between frames still blurs by a tenth of a pixel; a hand cannot hold
/// much stiller.
const STEADY_PX: f64 = 3.0;

/// Change of the local cell area, as a share, below which two views count as the same pose at
/// a sample point; see [`Pose`].
const SAME_POSE_AREA: f64 = 0.1;

/// Movement of the grid's centre, as a share of the image width, below which two views count
/// as the same pose.
const SAME_POSE_SHIFT: f64 = 0.15;

/// The image a calibration belongs to: size in pixels and the sensor's mirror and flip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Setup {
    /// Width and height in pixels.
    pub size: [usize; 2],
    /// The sensor mirrors the image horizontally.
    pub mirror: bool,
    /// The sensor flips the image vertically.
    pub flip: bool,
}

/// What a finished solve found.
struct Solved {
    /// The calibration of the views used.
    calibration: Calibration,
    /// Root mean square reprojection error of the held-out views, in pixels; `None` with too
    /// few views to hold any out.
    held_out: Option<f64>,
    /// The image the views came from.
    setup: Setup,
}

/// The calibration panel's state.
#[derive(Default)]
pub struct Calibrator {
    /// Detects the grid in every frame.
    pub active: bool,
    /// Adds every steady view of a new pose without a click.
    auto_add: bool,
    /// The crossings of the last frame.
    crossings: Vec<Crossing>,
    /// Whether the last frame's crossings sat where the frame before had them.
    steady: bool,
    /// The image the collected views belong to.
    setup: Option<Setup>,
    /// The collected views.
    views: Vec<View>,
    /// The pose of each collected view, to refuse a second view of one pose.
    poses: Vec<Pose>,
    /// Width and height of the last frame in pixels.
    size: [f64; 2],
    /// The solve running in the background.
    solving: Option<JoinHandle<Result<Solved, String>>>,
    /// The last solve's result, or why it failed.
    result: Option<Result<Solved, String>>,
    /// The last status message, such as where the file went.
    message: Option<String>,
}

impl Calibrator {
    /// Detects the grid in a frame, if active.
    pub fn observe(&mut self, image: &ColorImage) {
        if !self.active {
            return;
        }

        let [width, height] = image.resolution();
        self.size = [width, height].map(|n| f64::from(u32::try_from(n).unwrap_or(0)));
        let luma: Vec<u8> = image
            .pixels()
            .iter()
            .map(|c| {
                let weighted =
                    77 * u16::from(c.r()) + 150 * u16::from(c.g()) + 29 * u16::from(c.b());
                u8::try_from(weighted >> 8).unwrap_or(u8::MAX)
            })
            .collect();
        let crossings = detect(&luma, width, height);
        self.steady = is_steady(&self.crossings, &crossings);
        self.crossings = crossings;
    }

    /// Collects the solve if it finished.
    pub fn poll(&mut self) {
        if self.solving.as_ref().is_some_and(JoinHandle::is_finished)
            && let Some(handle) = self.solving.take()
        {
            self.result = Some(
                handle
                    .join()
                    .unwrap_or_else(|_| Err("the solver panicked".into())),
            );
        }
    }

    /// Shows the panel's controls for frames of `setup`.
    pub fn controls(&mut self, ui: &mut egui::Ui, setup: Option<Setup>) {
        if self.result.is_none() {
            show_default(ui);
        }

        ui.checkbox(&mut self.active, "Detect grid (1 cm)");
        if !self.active {
            ui.label(RichText::new("Grayscale QVGA, board tilted 20–45°").color(theme::TEXT_MUTED));
            return;
        }

        self.detection_status(ui);
        ui.checkbox(&mut self.auto_add, "Auto add steady new poses");
        ui.horizontal(|ui| self.collect_buttons(ui, setup));
        if let Some(message) = &self.message {
            ui.label(RichText::new(message).color(theme::TEXT_MUTED));
        }

        match &self.result {
            Some(Ok(solved)) => {
                show_result(ui, solved);
                for warning in warnings(solved) {
                    ui.label(RichText::new(format!("⚠ {warning}")).color(theme::ACCENT_WARM));
                }

                if ui.button("Save").clicked() {
                    self.message = Some(save(solved));
                }
            }
            Some(Err(why)) => {
                ui.label(RichText::new(why).color(theme::ACCENT_WARM));
            }
            None => {}
        }
    }

    /// Shows how many crossings the last frame had, and whether it was steady.
    fn detection_status(&self, ui: &mut egui::Ui) {
        let (text, colour) = match (self.crossings.len(), self.steady) {
            (0, _) => ("no grid".to_owned(), theme::TEXT_MUTED),
            (n, true) if self.is_last_view() => (
                format!("{n} crossings · move to a new pose"),
                theme::TEXT_MUTED,
            ),
            (n, true) => (format!("{n} crossings · steady"), theme::ACCENT),
            (n, false) => (format!("{n} crossings · moving"), theme::ACCENT_WARM),
        };
        ui.label(RichText::new(text).color(colour));
    }

    /// Add view, Solve and Clear.
    fn collect_buttons(&mut self, ui: &mut egui::Ui, setup: Option<Setup>) {
        let can_add = self.steady
            && self.crossings.len() >= MIN_CROSSINGS
            && setup.is_some()
            && !self.is_last_view();
        let clicked = ui
            .add_enabled(
                can_add,
                egui::Button::new(format!("Add view ({})", self.views.len())),
            )
            .clicked();
        if (clicked || (self.auto_add && can_add))
            && let Some(setup) = setup
        {
            self.add_view(setup);
        }

        let can_solve = self.views.len() >= MIN_VIEWS && self.solving.is_none();
        let label = if self.solving.is_some() {
            "Solving…"
        } else {
            "Solve"
        };
        if ui
            .add_enabled(can_solve, egui::Button::new(label))
            .clicked()
        {
            self.solve();
        }

        if ui
            .add_enabled(!self.views.is_empty(), egui::Button::new("Clear"))
            .clicked()
        {
            self.views.clear();
            self.poses.clear();
            self.result = None;
            self.message = None;
        }
    }

    /// Returns `true` if the last frame shows the board in the pose of a view already added,
    /// so adding it would count one pose twice.
    fn is_last_view(&self) -> bool {
        let Some(now) = Pose::of(&self.view_of_crossings(), self.size) else {
            return true;
        };
        self.poses
            .iter()
            .any(|pose| pose.is_same(&now, self.size[0]))
    }

    /// Returns the last frame's crossings as a view, in board millimetres and pixels.
    fn view_of_crossings(&self) -> View {
        View {
            board: self
                .crossings
                .iter()
                .map(|c| Point2::new(f64::from(c.i) * SPACING_MM, f64::from(c.j) * SPACING_MM))
                .collect(),
            image: self.crossings.iter().map(|c| c.pixel).collect(),
        }
    }

    /// Adds the last frame's crossings as a view; starts over if the image setup changed.
    fn add_view(&mut self, setup: Setup) {
        if self.setup.is_some_and(|s| s != setup) {
            self.views.clear();
            self.poses.clear();
            self.result = None;
            self.message = Some("image size or orientation changed: started over".into());
        }

        self.setup = Some(setup);
        let view = self.view_of_crossings();
        self.poses.extend(Pose::of(&view, self.size));
        self.views.push(view);
    }

    /// Starts solving the collected views in the background.
    fn solve(&mut self) {
        let Some(setup) = self.setup else {
            return;
        };
        let views = self.views.clone();
        self.result = None;
        self.solving = Some(std::thread::spawn(move || solve(&views, setup)));
    }

    /// Draws the last frame's crossings, and the crossings of all collected views faintly,
    /// to show which parts of the image the views cover.
    pub fn draw(&self, painter: &Painter, rect: Rect, size: Vec2, mirror: bool) {
        if !self.active {
            return;
        }

        let scale = rect.width() / size.x;
        #[expect(clippy::cast_possible_truncation, reason = "pixel coordinates")]
        let place = |p: Point2<f64>| {
            let x = p.x as f32 * scale;
            let x = if mirror { rect.width() - x } else { x };
            rect.min + Vec2::new(x, p.y as f32 * scale)
        };
        for view in &self.views {
            for &p in &view.image {
                painter.circle_filled(place(p), 1.5, Color32::from_white_alpha(60));
            }
        }

        let colour = if self.steady {
            theme::ACCENT
        } else {
            theme::ACCENT_WARM
        };
        for c in &self.crossings {
            painter.circle_stroke(place(c.pixel), 2.5, Stroke::new(1.2, colour));
        }
    }
}

/// What tells two poses of the board apart, independent of how the lattice is numbered: the
/// local area of a grid cell at 3 × 3 fixed points across the image, which a tilt or a change
/// of distance changes, and the centre of the crossings, which a shift moves.
struct Pose {
    /// Logarithm of the image area of one square millimetre of board at each sample point.
    log_areas: [f64; 9],
    /// Mean position of the crossings, in pixels.
    centre: Point2<f64>,
}

impl Pose {
    /// Returns the pose of a view in an image `[width, height]` pixels large, or `None` if it
    /// has no usable homography.
    fn of(view: &View, [width, height]: [f64; 2]) -> Option<Self> {
        let h = fit_homography(&view.board, &view.image)?;
        let inverse = h.try_inverse()?;
        let map = |m: &nalgebra::Matrix3<f64>, p: Point2<f64>| {
            let q = m * p.to_homogeneous();
            Point2::new(q.x / q.z, q.y / q.z)
        };
        let mut log_areas = [0.0; 9];
        for (k, area) in log_areas.iter_mut().enumerate() {
            let (fx, fy) = (
                0.2 + 0.3 * f64::from(u8::try_from(k % 3).ok()?),
                0.2 + 0.3 * f64::from(u8::try_from(k / 3).ok()?),
            );
            let sample = Point2::new(fx * width, fy * height);
            let board = map(&inverse, sample);
            let origin = map(&h, board);
            let along = map(&h, board + nalgebra::Vector2::new(1.0, 0.0)) - origin;
            let across = map(&h, board + nalgebra::Vector2::new(0.0, 1.0)) - origin;
            *area = (along.x * across.y - along.y * across.x)
                .abs()
                .max(f64::MIN_POSITIVE)
                .ln();
        }

        let count = f64::from(u32::try_from(view.image.len()).ok()?);
        let centre = Point2::from(
            view.image
                .iter()
                .fold(nalgebra::Vector2::zeros(), |s, p| s + p.coords)
                / count,
        );
        Some(Self { log_areas, centre })
    }

    /// Returns `true` if `other` is the same pose: every cell area within [`SAME_POSE_AREA`]
    /// and the centre within [`SAME_POSE_SHIFT`] of the image `width`.
    fn is_same(&self, other: &Self, width: f64) -> bool {
        let areas = self
            .log_areas
            .iter()
            .zip(&other.log_areas)
            .all(|(a, b)| (a - b).abs() < SAME_POSE_AREA.ln_1p());
        areas && (self.centre - other.centre).norm() < SAME_POSE_SHIFT * width
    }
}

/// Returns `true` if most crossings of `now` lie within [`STEADY_PX`] of one of `before`.
fn is_steady(before: &[Crossing], now: &[Crossing]) -> bool {
    if now.len() < MIN_CROSSINGS || before.len() < MIN_CROSSINGS {
        return false;
    }

    let still = now
        .iter()
        .filter(|c| {
            before
                .iter()
                .any(|b| (b.pixel - c.pixel).norm() <= STEADY_PX)
        })
        .count();
    still * 10 >= now.len() * 8
}

/// Calibrates `views`, holding out every fourth one from [`HOLD_OUT_FROM`] views on to check
/// the result.
fn solve(views: &[View], setup: Setup) -> Result<Solved, String> {
    let [width, height] = setup.size.map(|n| u32::try_from(n).unwrap_or(u32::MAX));
    let check = views.len() >= HOLD_OUT_FROM;
    let (used, kept_back): (Vec<_>, Vec<_>) = views
        .iter()
        .cloned()
        .enumerate()
        .partition(|(index, _)| !check || index % 4 != 3);
    let used: Vec<View> = used.into_iter().map(|(_, view)| view).collect();
    let calibration = calibrate(&used, width, height).map_err(|e| e.to_string())?;
    let errors: Vec<f64> = kept_back
        .iter()
        .filter_map(|(_, view)| fit_pose(&calibration.intrinsics, view))
        .map(|(_, rms)| rms)
        .collect();
    let held_out = (!errors.is_empty()).then(|| {
        let count = f64::from(u32::try_from(errors.len()).unwrap_or(u32::MAX));
        (errors.iter().map(|e| e * e).sum::<f64>() / count).sqrt()
    });
    Ok(Solved {
        calibration,
        held_out,
        setup,
    })
}

/// Shows the built-in calibration, which holds until a solve replaces it.
fn show_default(ui: &mut egui::Ui) {
    let i = ESP32_CAM_QVGA;
    ui.label(RichText::new("Default: this ESP32-CAM at QVGA").color(theme::TEXT_MUTED));
    for line in [
        format!(
            "fx {:.1}  fy {:.1}  cx {:.1}  cy {:.1}",
            i.fx, i.fy, i.cx, i.cy
        ),
        format!("k1 {:+.4}  k2 {:+.4}", i.k1, i.k2),
    ] {
        ui.label(RichText::new(line).monospace().size(11.0));
    }
}

/// Returns what makes a solve doubtful: a high error over the views used or held out, no
/// views held out, or a principal point far from the image centre.
fn warnings(solved: &Solved) -> Vec<String> {
    let c = &solved.calibration;
    let i = c.intrinsics;
    let [width, height] = solved
        .setup
        .size
        .map(|n| f64::from(u32::try_from(n).unwrap_or(0)));
    let mut warnings = Vec::new();
    if c.rms > POOR_RMS_PX {
        warnings.push(format!(
            "error {:.2} px is high (good: below 0.5): crossings are probably misnumbered; \
             clear and collect new views",
            c.rms
        ));
    }

    match solved.held_out {
        Some(held_out) if held_out > POOR_RMS_PX => warnings.push(format!(
            "held-out views miss by {held_out:.2} px: the fit does not carry over to new poses"
        )),
        Some(_) => {}
        None => warnings.push(format!(
            "fewer than {HOLD_OUT_FROM} views: none held out, so nothing checks the fit"
        )),
    }

    let (dx, dy) = (i.cx - (width - 1.0) / 2.0, i.cy - (height - 1.0) / 2.0);
    if dx.abs() > OFF_CENTRE * width || dy.abs() > OFF_CENTRE * height {
        warnings.push(format!(
            "principal point lies {dx:+.0}, {dy:+.0} px from the image centre: implausible"
        ));
    }

    warnings
}

/// Shows the intrinsics with their uncertainty and the errors.
fn show_result(ui: &mut egui::Ui, solved: &Solved) {
    let c = &solved.calibration;
    let (i, s) = (c.intrinsics, c.std_dev);
    let fov = 2.0
        * (f64::from(u32::try_from(solved.setup.size[0]).unwrap_or(0)) / 2.0 / i.fx)
            .atan()
            .to_degrees();
    let lines = [
        format!(
            "fx {:.1} ± {:.1}   fy {:.1} ± {:.1}",
            i.fx, s.fx, i.fy, s.fy
        ),
        format!(
            "cx {:.1} ± {:.1}   cy {:.1} ± {:.1}",
            i.cx, s.cx, i.cy, s.cy
        ),
        format!("k1 {:+.4} ± {:.4}", i.k1, s.k1),
        format!("k2 {:+.4} ± {:.4}", i.k2, s.k2),
        format!("horizontal field of view {fov:.1}°"),
        format!("rms {:.2} px over {} views", c.rms, c.view_rms.len()),
        format!("{} outlying crossings left out", c.dropped),
    ];
    for line in lines {
        ui.label(RichText::new(line).monospace().size(11.0));
    }

    if let Some(held_out) = solved.held_out {
        ui.label(
            RichText::new(format!("held-out views {held_out:.2} px"))
                .monospace()
                .size(11.0),
        );
    }
}

/// Writes the calibration to `calibration-<width>x<height>.toml` in the working directory and
/// returns a message saying where, or why not.
fn save(solved: &Solved) -> String {
    let Setup {
        size: [width, height],
        mirror,
        flip,
    } = solved.setup;
    let c = &solved.calibration;
    let i = c.intrinsics;
    let text = format!(
        "# Camera calibration of the ESP32-CAM's OV3660, from {} views of a 10 mm grid.\n\
         # Pixel coordinates count from the centre of the top left pixel.\n\
         # Valid only for this image size and sensor orientation.\n\
         # Model: x' = x (1 + k1 r² + k2 r⁴) on normalised coordinates, u = fx x' + cx.\n\n\
         width = {width}\nheight = {height}\nmirror = {mirror}\nflip = {flip}\n\n\
         fx = {:.4}\nfy = {:.4}\ncx = {:.4}\ncy = {:.4}\nk1 = {:.6}\nk2 = {:.6}\n\n\
         rms_px = {:.4}\nheld_out_rms_px = {}\n",
        c.view_rms.len(),
        i.fx,
        i.fy,
        i.cx,
        i.cy,
        i.k1,
        i.k2,
        c.rms,
        solved
            .held_out
            .map_or_else(|| "nan".to_owned(), |e| format!("{e:.4}")),
    );
    let mut header = String::new();
    for warning in warnings(solved) {
        header.push_str("# WARNING: ");
        header.push_str(&warning);
        header.push('\n');
    }
    let text = if header.is_empty() {
        text
    } else {
        format!("{header}\n{text}")
    };
    let path = format!("calibration-{width}x{height}.toml");
    match std::fs::write(&path, text) {
        Ok(()) => format!("saved {path}"),
        Err(e) => format!("could not write {path}: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns a view of an 8 × 6 grid seen through the homography `h`, numbered from
    /// `(i0, j0)`, with the board's x axis along `i` or, if `turned`, along `j`.
    fn view(h: &nalgebra::Matrix3<f64>, i0: i32, j0: i32, turned: bool) -> View {
        let mut view = View::default();
        for i in 0..8 {
            for j in 0..6 {
                let board = Point2::new(f64::from(i) * SPACING_MM, f64::from(j) * SPACING_MM);
                let q = h * board.to_homogeneous();
                let (ni, nj) = if turned { (j, -i) } else { (i, j) };
                view.board.push(Point2::new(
                    f64::from(ni + i0) * SPACING_MM,
                    f64::from(nj + j0) * SPACING_MM,
                ));
                view.image.push(Point2::new(q.x / q.z, q.y / q.z));
            }
        }

        view
    }

    #[test]
    fn numbering_does_not_change_the_pose_but_a_tilt_does() {
        let size = [320.0, 240.0];
        let square = nalgebra::Matrix3::new(2.0, 0.0, 90.0, 0.0, 2.0, 60.0, 0.0, 0.0, 1.0);
        let tilted = nalgebra::Matrix3::new(2.0, 0.0, 90.0, 0.0, 2.0, 60.0, 0.003, 0.0, 1.0);
        let pose = Pose::of(&view(&square, 0, 0, false), size).unwrap();
        let renumbered = Pose::of(&view(&square, -3, 5, true), size).unwrap();
        let other = Pose::of(&view(&tilted, 0, 0, false), size).unwrap();
        assert!(pose.is_same(&renumbered, size[0]), "renumbered");
        assert!(!pose.is_same(&other, size[0]), "tilted");
    }
}
