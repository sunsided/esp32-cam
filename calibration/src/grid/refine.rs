//! Sub-pixel crossing positions from the two lines through each crossing.
//!
//! The crossing score peaks where both lines meet only for a square-on board under light
//! smoothing; heavy smoothing of a foreshortened grid pulls the peak towards the denser side.
//! So each crossing is measured again on a lightly smoothed image: short cross-sections of
//! each line on both sides of the crossing give points on the line's centre, a line is fitted
//! through them, and the crossing is where the two lines meet.

use std::collections::HashMap;

use nalgebra::{Matrix2, Point2, Vector2};

use super::{Crossing, gaussian};

/// Smoothing of the image the lines are measured in, in pixels.
const SIGMA: f32 = 1.0;

/// Positions along the line, as shares of the step to the next crossing, where a
/// cross-section is taken; the crossing itself is left out, the other line disturbs it there.
const ALONG: [f32; 8] = [-0.45, -0.35, -0.25, -0.15, 0.15, 0.25, 0.35, 0.45];

/// Half the length of a cross-section, in pixels.
const ACROSS: f32 = 2.5;

/// Spacing of the samples of a cross-section, in pixels.
const SAMPLE: f32 = 0.5;

/// Largest move of a crossing, in pixels; a larger one means the fit went wrong.
const MAX_MOVE: f32 = 1.5;

/// A grayscale image as floats, sampled between pixels.
struct Image {
    /// Width in pixels.
    width: usize,
    /// Height in pixels.
    height: usize,
    /// Brightness, row by row.
    values: Vec<f32>,
}

impl Image {
    /// Returns the bilinear interpolation at `p`, or `None` outside the image.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "coordinates checked to lie inside the image"
    )]
    fn sample(&self, p: Point2<f32>) -> Option<f32> {
        if p.x < 0.0 || p.y < 0.0 {
            return None;
        }

        let (x, y) = (p.x.floor() as usize, p.y.floor() as usize);
        if x + 1 >= self.width || y + 1 >= self.height {
            return None;
        }

        let (fx, fy) = (p.x - p.x.floor(), p.y - p.y.floor());
        let at = |x: usize, y: usize| self.values[y * self.width + x];
        let top = at(x, y) * (1.0 - fx) + at(x + 1, y) * fx;
        let bottom = at(x, y + 1) * (1.0 - fx) + at(x + 1, y + 1) * fx;
        Some(top * (1.0 - fy) + bottom * fy)
    }
}

/// Moves each crossing to the meeting point of its two lines, measured in `pixels`. Crossings
/// without a neighbour on an axis, or whose lines do not fit, stay where they are.
pub(super) fn refine(pixels: &[u8], width: usize, height: usize, lattice: &mut [Crossing]) {
    let image = Image {
        width,
        height,
        values: gaussian(pixels, width, height, SIGMA),
    };
    let positions: HashMap<(i32, i32), Point2<f32>> = lattice
        .iter()
        .map(|c| ((c.i, c.j), to_f32(c.pixel)))
        .collect();
    for crossing in lattice.iter_mut() {
        let here = to_f32(crossing.pixel);
        let step = |di: i32, dj: i32| {
            let ahead = positions.get(&(crossing.i + di, crossing.j + dj));
            let behind = positions.get(&(crossing.i - di, crossing.j - dj));
            match (ahead, behind) {
                (Some(a), Some(b)) => Some((a - b) / 2.0),
                (Some(a), None) => Some(a - here),
                (None, Some(b)) => Some(here - b),
                (None, None) => None,
            }
        };
        let Some((u, v)) = step(1, 0).zip(step(0, 1)) else {
            continue;
        };
        let Some(meeting) = fit_line(&image, here, u)
            .zip(fit_line(&image, here, v))
            .and_then(|(a, b)| intersect(a, b))
        else {
            continue;
        };
        if (meeting - here).norm() <= MAX_MOVE {
            crossing.pixel = Point2::new(f64::from(meeting.x), f64::from(meeting.y));
        }
    }
}

/// Fits the light line through `here` along `step`: returns a point on it and its direction,
/// or `None` if fewer than four cross-sections found its centre.
fn fit_line(
    image: &Image,
    here: Point2<f32>,
    step: Vector2<f32>,
) -> Option<(Point2<f32>, Vector2<f32>)> {
    let length = step.norm();
    let along = step / length;
    let across = Vector2::new(-along.y, along.x);
    let centres: Vec<(Point2<f32>, f32)> = ALONG
        .iter()
        .filter_map(|t| centre(image, here + along * (t * length), across))
        .collect();
    if centres.len() < 4 {
        return None;
    }

    let total: f32 = centres.iter().map(|(_, w)| w).sum();
    let mean = centres
        .iter()
        .fold(Vector2::zeros(), |sum, (p, w)| sum + p.coords * *w)
        / total;
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for (p, w) in &centres {
        let d = p.coords - mean;
        xx += w * d.x * d.x;
        xy += w * d.x * d.y;
        yy += w * d.y * d.y;
    }

    let angle = 0.5 * (2.0 * xy).atan2(xx - yy);
    Some((Point2::from(mean), Vector2::new(angle.cos(), angle.sin())))
}

/// Returns the centre of the light line in the cross-section through `at` along `across`, with
/// its contrast as weight, or `None` if the brightest sample lies at an end.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a handful of sample indices"
)]
fn centre(image: &Image, at: Point2<f32>, across: Vector2<f32>) -> Option<(Point2<f32>, f32)> {
    let count = (2.0 * ACROSS / SAMPLE).round() as usize + 1;
    let offset = |k: usize| -ACROSS + k as f32 * SAMPLE;
    let profile: Vec<f32> = (0..count)
        .map(|k| image.sample(at + across * offset(k)))
        .collect::<Option<_>>()?;
    let (peak, &top) = profile
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    if peak == 0 || peak + 1 == count {
        return None;
    }

    let (before, after) = (profile[peak - 1], profile[peak + 1]);
    let curvature = before - 2.0 * top + after;
    if curvature >= 0.0 {
        return None;
    }

    let shift = (0.5 * (before - after) / curvature).clamp(-0.5, 0.5);
    let bottom = profile.iter().copied().fold(f32::INFINITY, f32::min);
    Some((at + across * (offset(peak) + shift * SAMPLE), top - bottom))
}

/// Returns where two lines, each a point and a direction, meet; `None` if nearly parallel.
fn intersect(
    (p, d): (Point2<f32>, Vector2<f32>),
    (q, e): (Point2<f32>, Vector2<f32>),
) -> Option<Point2<f32>> {
    let system = Matrix2::new(d.x, -e.x, d.y, -e.y);
    let solution = system.try_inverse()? * (q - p);
    Some(p + d * solution.x)
}

/// Converts a pixel position to single precision.
#[expect(clippy::cast_possible_truncation, reason = "pixel coordinates")]
fn to_f32(p: Point2<f64>) -> Point2<f32> {
    Point2::new(p.x as f32, p.y as f32)
}
