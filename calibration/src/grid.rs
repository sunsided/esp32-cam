//! Finds the crossings of a grid of light lines on a darker board, and numbers them.
//!
//! ```mermaid
//! flowchart LR
//!     image[grayscale image] --> smooth[Gaussian,<br/>σ 3.6, 2.6, 1.8 or 1.2]
//!     smooth --> hessian[Hessian per pixel]
//!     hessian --> score[crossing score:<br/>both curvatures negative]
//!     score --> peaks[local maxima,<br/>sub-pixel]
//!     peaks --> grow[grow lattice from seeds,<br/>one cell at a time]
//!     grow --> check[drop crossings off<br/>their row or column]
//!     check --> refine[intersect the two lines<br/>fitted at σ 1]
//! ```
//!
//! A light line has a strong negative second derivative across it and none along it. Where two
//! lines cross, the second derivative is negative in every direction, so the smaller of the two
//! Hessian eigenvalues in magnitude, the larger one in value, scores crossings and ignores
//! plain lines. Numbers, dots and glare score too; the lattice drops them, because they do not
//! sit one cell from their neighbours along a line.
//!
//! Growing the lattice one cell at a time, with a step that follows the last measured one,
//! tolerates perspective and lens distortion, which bend the grid too much for straight-line
//! fits across the image.

mod refine;

use std::collections::{HashMap, VecDeque};

use nalgebra::{Point2, Vector2};

/// Standard deviations of the smoothing tried, in pixels, coarsest first. Coarse smoothing
/// suppresses the board's fine texture, a checker of about 4 px in close-ups; fine smoothing
/// keeps lines apart that are only a few pixels apart on a distant board.
const SIGMAS: [f32; 4] = [3.6, 2.6, 1.8, 1.2];

/// Smallest spacing of a lattice, in multiples of the smoothing's σ: closer lines blur
/// together, and a lattice that close is the texture rather than the grid.
const MIN_SPACING_SIGMAS: f32 = 4.0;

/// Smoothed brightness at or above which a pixel counts as clipped: crossings there are
/// unreliable.
const CLIPPED: f32 = 250.0;

/// Fewest pixels between neighbouring crossings.
const MIN_SPACING: f32 = 5.0;

/// Most pixels between neighbouring crossings.
const MAX_SPACING: f32 = 60.0;

/// How far a crossing may lie from its predicted position, as a share of the step.
const TOLERANCE: f32 = 0.3;

/// Seeds tried; the largest lattice wins.
const SEEDS: usize = 12;

/// Smallest share of crossings with three or four neighbours; see [`fill`].
const MIN_FILL: f32 = 0.8;

/// Fewest crossings a lattice needs to count.
pub const MIN_CROSSINGS: usize = 20;

/// One numbered crossing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Crossing {
    /// Column of the crossing in the lattice; the origin is arbitrary.
    pub i: i32,
    /// Row of the crossing in the lattice. The `i` and `j` directions keep the same handedness
    /// in every image, so the board is never numbered mirrored.
    pub j: i32,
    /// Position in pixels, from the centre of the top left pixel.
    pub pixel: Point2<f64>,
}

/// A candidate crossing: a local maximum of the crossing score.
#[derive(Debug, Clone, Copy)]
struct Peak {
    /// Sub-pixel position.
    position: Point2<f32>,
    /// Crossing score.
    score: f32,
}

/// The image's second derivatives, after smoothing.
struct Curvature {
    /// Image width in pixels.
    width: usize,
    /// Image height in pixels.
    height: usize,
    /// Crossing score per pixel: `max(0, -λ_large)`.
    crossing: Vec<f32>,
    /// Ridge strength per pixel: `max(0, -λ_small)`.
    ridge: Vec<f32>,
}

/// Finds the grid crossings in a grayscale image of `width` × `height` pixels, row by row.
/// Returns the largest consistent lattice, or nothing if it has fewer than
/// [`MIN_CROSSINGS`].
#[must_use]
pub fn detect(pixels: &[u8], width: usize, height: usize) -> Vec<Crossing> {
    if pixels.len() < width * height || width < 8 || height < 8 {
        return Vec::new();
    }

    SIGMAS
        .iter()
        .map(|&sigma| detect_at(pixels, width, height, sigma))
        .find(|lattice| !lattice.is_empty())
        .unwrap_or_default()
}

/// Detects the lattice after smoothing with `sigma`; returns nothing if it is too small or
/// its spacing is too fine for that smoothing.
fn detect_at(pixels: &[u8], width: usize, height: usize, sigma: f32) -> Vec<Crossing> {
    let smooth = gaussian(pixels, width, height, sigma);
    let curvature = Curvature::new(&smooth, width, height);
    let peaks = curvature.peaks(&smooth);
    let (mut lattice, spacing) = largest_lattice(&peaks, &curvature);
    if lattice.len() < MIN_CROSSINGS
        || spacing < MIN_SPACING_SIGMAS * sigma
        || fill(&lattice) < MIN_FILL
    {
        return Vec::new();
    }

    refine::refine(pixels, width, height, &mut lattice);
    lattice
}

impl Curvature {
    /// Computes the Hessian eigenvalues of the smoothed image.
    fn new(smooth: &[f32], width: usize, height: usize) -> Self {
        let mut crossing = vec![0.0; width * height];
        let mut ridge = vec![0.0; width * height];
        for y in 1..height - 1 {
            for x in 1..width - 1 {
                let at = y * width + x;
                let c = smooth[at];
                let xx = smooth[at - 1] - 2.0 * c + smooth[at + 1];
                let yy = smooth[at - width] - 2.0 * c + smooth[at + width];
                let xy = (smooth[at + width + 1] - smooth[at + width - 1] - smooth[at - width + 1]
                    + smooth[at - width - 1])
                    / 4.0;
                let mean = f32::midpoint(xx, yy);
                let spread = ((xx - yy) * (xx - yy) / 4.0 + xy * xy).sqrt();
                crossing[at] = (-(mean + spread)).max(0.0);
                ridge[at] = (-(mean - spread)).max(0.0);
            }
        }

        Self {
            width,
            height,
            crossing,
            ridge,
        }
    }

    /// Returns the local maxima of the crossing score in 5 × 5 windows that are strong enough
    /// and not clipped, strongest first, with sub-pixel positions.
    fn peaks(&self, smooth: &[f32]) -> Vec<Peak> {
        let threshold = 0.08 * percentile(&self.crossing, 0.995);
        let mut peaks = Vec::new();
        for y in 2..self.height - 2 {
            for x in 2..self.width - 2 {
                let at = y * self.width + x;
                let score = self.crossing[at];
                if score <= threshold || smooth[at] >= CLIPPED || !self.is_window_maximum(x, y) {
                    continue;
                }

                peaks.push(Peak {
                    position: self.refine(x, y),
                    score,
                });
            }
        }

        peaks.sort_by(|a, b| b.score.total_cmp(&a.score));
        peaks
    }

    /// Returns `true` if `(x, y)` holds the largest score of its 5 × 5 window; ties go to the
    /// first pixel in row order.
    fn is_window_maximum(&self, x: usize, y: usize) -> bool {
        let at = y * self.width + x;
        let score = self.crossing[at];
        for dy in 0..5 {
            for dx in 0..5 {
                let other = (y + dy - 2) * self.width + (x + dx - 2);
                let value = self.crossing[other];
                if value > score || (value >= score && other < at) {
                    return false;
                }
            }
        }

        true
    }

    /// Returns the sub-pixel position of the maximum at `(x, y)` from a parabola through the
    /// scores of its neighbours on each axis.
    #[expect(
        clippy::cast_precision_loss,
        reason = "pixel coordinates of QVGA-sized images"
    )]
    fn refine(&self, x: usize, y: usize) -> Point2<f32> {
        let at = y * self.width + x;
        let offset = |before: f32, centre: f32, after: f32| {
            let curvature = before - 2.0 * centre + after;
            if curvature >= -f32::EPSILON {
                0.0
            } else {
                (0.5 * (before - after) / curvature).clamp(-0.5, 0.5)
            }
        };
        let c = self.crossing[at];
        let dx = offset(self.crossing[at - 1], c, self.crossing[at + 1]);
        let dy = offset(
            self.crossing[at - self.width],
            c,
            self.crossing[at + self.width],
        );
        Point2::new(x as f32 + dx, y as f32 + dy)
    }

    /// Returns the mean ridge strength sampled on the segment between two points, without the
    /// ends: high if a grid line connects them.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "rounded positions inside the image"
    )]
    fn support(&self, from: Point2<f32>, to: Point2<f32>) -> f32 {
        let samples = 5_u8;
        let mut sum = 0.0;
        for k in 1..=samples {
            let t = f32::from(k) / (f32::from(samples) + 1.0);
            let p = from + (to - from) * t;
            let (x, y) = (p.x.round(), p.y.round());
            if x < 0.0 || y < 0.0 || x as usize >= self.width || y as usize >= self.height {
                return 0.0;
            }

            // The line may sit a pixel off the rounded sample: take the strongest neighbour
            // across it.
            let at = y as usize * self.width + x as usize;
            let around = [
                at,
                at.saturating_sub(1),
                at + 1,
                at.saturating_sub(self.width),
                at + self.width,
            ];
            sum += around
                .iter()
                .filter_map(|&i| self.ridge.get(i))
                .fold(0.0_f32, |m, &v| m.max(v));
        }

        sum / f32::from(samples)
    }
}

/// A crossing of the lattice being grown, with the local steps to its neighbours.
#[derive(Debug, Clone, Copy)]
struct Node {
    /// Index of its peak.
    peak: usize,
    /// Step to the next crossing in `i`, in pixels.
    u: Vector2<f32>,
    /// Step to the next crossing in `j`, in pixels.
    v: Vector2<f32>,
}

/// Grows a lattice from each of the strongest peaks near the image centre and returns the
/// largest, checked, with its median step in pixels.
fn largest_lattice(peaks: &[Peak], curvature: &Curvature) -> (Vec<Crossing>, f32) {
    #[expect(clippy::cast_precision_loss, reason = "image size")]
    let centre = Point2::new(curvature.width as f32 / 2.0, curvature.height as f32 / 2.0);
    let mut seeds: Vec<usize> = (0..peaks.len().min(SEEDS * 8)).collect();
    seeds.sort_by(|&a, &b| {
        let distance = |i: usize| (peaks[i].position - centre).norm();
        distance(a).total_cmp(&distance(b))
    });

    seeds
        .into_iter()
        .take(SEEDS)
        .filter_map(|seed| grow(seed, peaks, curvature))
        .map(|lattice| {
            let lattice = strong(lattice, peaks);
            let steps: Vec<f32> = lattice
                .values()
                .flat_map(|n| [n.u.norm(), n.v.norm()])
                .collect();
            (check(&lattice, peaks), percentile(&steps, 0.5))
        })
        .max_by_key(|(lattice, _)| lattice.len())
        .unwrap_or_default()
}

/// Grows a lattice breadth first from `seed`: from each crossing, predicts its four neighbours
/// with the local steps and takes the peak nearest to each prediction, if it is close enough
/// and a line connects them. Returns `None` if the seed has no two neighbours at an angle.
fn grow(seed: usize, peaks: &[Peak], curvature: &Curvature) -> Option<HashMap<(i32, i32), Node>> {
    let (u, v) = initial_steps(seed, peaks, curvature)?;
    let line = curvature
        .support(peaks[seed].position, peaks[seed].position + u)
        .min(curvature.support(peaks[seed].position, peaks[seed].position + v));
    let mut nodes = HashMap::from([((0, 0), Node { peak: seed, u, v })]);
    let mut used = vec![false; peaks.len()];
    used[seed] = true;
    let mut queue = VecDeque::from([(0, 0)]);
    while let Some(key) = queue.pop_front() {
        let node = nodes[&key];
        let from = peaks[node.peak].position;
        for (di, dj, step) in [
            (1, 0, node.u),
            (-1, 0, -node.u),
            (0, 1, node.v),
            (0, -1, -node.v),
        ] {
            let next = (key.0 + di, key.1 + dj);
            if nodes.contains_key(&next) {
                continue;
            }

            let Some(found) = nearest(peaks, &used, from + step, TOLERANCE * step.norm()) else {
                continue;
            };
            let to = peaks[found].position;
            if curvature.support(from, to) < 0.4 * line {
                continue;
            }

            let measured = to - from;
            let (u, v) = if di == 0 {
                (node.u, measured * f32::from(i8::try_from(dj).unwrap_or(1)))
            } else {
                (measured * f32::from(i8::try_from(di).unwrap_or(1)), node.v)
            };
            used[found] = true;
            nodes.insert(next, Node { peak: found, u, v });
            queue.push_back(next);
        }
    }

    Some(nodes)
}

/// Returns the steps from `seed` to its nearest neighbour and to the nearest one at 45° to
/// 135° from it, both connected by a line, with `u × v > 0` so that the numbering keeps its
/// handedness.
fn initial_steps(
    seed: usize,
    peaks: &[Peak],
    curvature: &Curvature,
) -> Option<(Vector2<f32>, Vector2<f32>)> {
    let origin = peaks[seed].position;
    let mut neighbours: Vec<Vector2<f32>> = peaks
        .iter()
        .map(|p| p.position - origin)
        .filter(|d| (MIN_SPACING..=MAX_SPACING).contains(&d.norm()))
        .filter(|d| curvature.support(origin, origin + d) > 0.0)
        .collect();
    neighbours.sort_by(|a, b| a.norm().total_cmp(&b.norm()));
    let ridge = |d: &Vector2<f32>| curvature.support(origin, origin + d);
    let strongest = neighbours.iter().take(8).map(ridge).fold(0.0_f32, f32::max);
    let connected: Vec<_> = neighbours
        .into_iter()
        .filter(|d| ridge(d) >= 0.4 * strongest)
        .collect();
    let u = *connected.first()?;
    let v = *connected.iter().find(|d| {
        let cos = u.dot(d) / (u.norm() * d.norm());
        cos.abs() < core::f32::consts::FRAC_1_SQRT_2
    })?;
    Some(if u.perp(&v) > 0.0 { (u, v) } else { (u, -v) })
}

/// Returns the unused peak nearest to `target` within `radius`.
fn nearest(peaks: &[Peak], used: &[bool], target: Point2<f32>, radius: f32) -> Option<usize> {
    peaks
        .iter()
        .enumerate()
        .filter(|(index, _)| !used[*index])
        .map(|(index, peak)| (index, (peak.position - target).norm()))
        .filter(|(_, distance)| *distance <= radius)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(index, _)| index)
}

/// Drops crossings scoring below a third of the lattice's median: the board's edge and printed
/// marks one cell beyond the last line score far lower than real crossings.
fn strong(mut nodes: HashMap<(i32, i32), Node>, peaks: &[Peak]) -> HashMap<(i32, i32), Node> {
    let scores: Vec<f32> = nodes.values().map(|n| peaks[n.peak].score).collect();
    let median = percentile(&scores, 0.5);
    nodes.retain(|_, n| peaks[n.peak].score >= median / 3.0);
    nodes
}

/// Drops crossings that bend their row or column, in two rounds, since removing one may expose
/// the next. On each axis a crossing must lie within [`TOLERANCE`] of a step of the midpoint
/// of its two neighbours, or, at the rim of the lattice, of the extrapolation from its next two
/// crossings inwards. A wrongly numbered crossing, or one on a hand or the board's edge, fails
/// that; perspective and distortion bend a row far less.
fn check(nodes: &HashMap<(i32, i32), Node>, peaks: &[Peak]) -> Vec<Crossing> {
    let mut kept = nodes.clone();
    for _ in 0..2 {
        let bent: Vec<(i32, i32)> = kept
            .iter()
            .filter(|&(&key, node)| is_bent(&kept, peaks, key, node))
            .map(|(&key, _)| key)
            .collect();
        for key in bent {
            kept.remove(&key);
        }
    }

    kept.iter()
        .map(|(&(i, j), node)| {
            let p = peaks[node.peak].position;
            Crossing {
                i,
                j,
                pixel: Point2::new(f64::from(p.x), f64::from(p.y)),
            }
        })
        .collect()
}

/// Returns `true` if the crossing at `key` lies off the line its neighbours predict on either
/// axis; see [`check`].
fn is_bent(
    nodes: &HashMap<(i32, i32), Node>,
    peaks: &[Peak],
    (i, j): (i32, i32),
    node: &Node,
) -> bool {
    let position = |key: (i32, i32)| nodes.get(&key).map(|n| peaks[n.peak].position.coords);
    let here = peaks[node.peak].position.coords;
    let off = |di: i32, dj: i32, step: f32| {
        let at = |k: i32| position((i + k * di, j + k * dj));
        let predicted = match (at(-1), at(1), at(-2), at(2)) {
            (Some(a), Some(b), _, _) => (a + b) / 2.0,
            (Some(a), None, Some(a2), _) => a * 2.0 - a2,
            (None, Some(b), _, Some(b2)) => b * 2.0 - b2,
            _ => return false,
        };
        (predicted - here).norm() > TOLERANCE * step
    };
    off(1, 0, node.u.norm()) || off(0, 1, node.v.norm())
}

/// Returns the share of crossings with at least three of their four neighbours: high for a
/// real grid, whose crossings miss neighbours only at the rim, low for a ragged lattice of
/// texture and clutter. Unlike a filled bounding box, it holds for a rotated or foreshortened
/// board.
#[expect(clippy::cast_precision_loss, reason = "counts of a few thousand")]
fn fill(lattice: &[Crossing]) -> f32 {
    let keys: std::collections::HashSet<(i32, i32)> = lattice.iter().map(|c| (c.i, c.j)).collect();
    let inner = lattice
        .iter()
        .filter(|c| {
            [(1, 0), (-1, 0), (0, 1), (0, -1)]
                .iter()
                .filter(|(di, dj)| keys.contains(&(c.i + di, c.j + dj)))
                .count()
                >= 3
        })
        .count();
    if lattice.is_empty() {
        0.0
    } else {
        inner as f32 / lattice.len() as f32
    }
}

/// Returns the value below which a share `q` of `values` lies.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "an index into the sorted values"
)]
fn percentile(values: &[f32], q: f32) -> f32 {
    let mut sorted: Vec<f32> = values.iter().copied().filter(|v| *v > 0.0).collect();
    if sorted.is_empty() {
        return 0.0;
    }

    let index = ((sorted.len() - 1) as f32 * q) as usize;
    let (_, value, _) = sorted.select_nth_unstable_by(index, f32::total_cmp);
    *value
}

/// Smooths the image with a separable Gaussian of `sigma`, clamping at the borders.
#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "image coordinates"
)]
#[expect(clippy::cast_possible_truncation, reason = "a radius of a few pixels")]
fn gaussian(pixels: &[u8], width: usize, height: usize, sigma: f32) -> Vec<f32> {
    let radius = (3.0 * sigma).ceil() as i32;
    let kernel: Vec<f32> = (-radius..=radius)
        .map(|d| {
            #[expect(clippy::cast_precision_loss, reason = "small offsets")]
            let d = d as f32;
            (-d * d / (2.0 * sigma * sigma)).exp()
        })
        .collect();
    let total: f32 = kernel.iter().sum();
    let clamp = |value: i32, len: usize| value.clamp(0, len as i32 - 1) as usize;

    let mut rows = vec![0.0; width * height];
    for y in 0..height {
        for x in 0..width {
            rows[y * width + x] = (-radius..=radius)
                .zip(&kernel)
                .map(|(d, w)| w * f32::from(pixels[y * width + clamp(x as i32 + d, width)]))
                .sum::<f32>()
                / total;
        }
    }

    let mut smooth = vec![0.0; width * height];
    for y in 0..height {
        for x in 0..width {
            smooth[y * width + x] = (-radius..=radius)
                .zip(&kernel)
                .map(|(d, w)| w * rows[clamp(y as i32 + d, height) * width + x])
                .sum::<f32>()
                / total;
        }
    }

    smooth
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Intrinsics;
    use nalgebra::{Isometry3, Point3, UnitQuaternion, Vector3};

    /// A camera like the ESP32-CAM's at QVGA.
    const CAMERA: Intrinsics = Intrinsics {
        fx: 190.0,
        fy: 190.0,
        cx: 149.0,
        cy: 124.0,
        k1: -0.07,
        k2: 0.04,
    };

    /// Grid spacing in millimetres.
    const SPACING: f64 = 10.0;

    /// Returns the pose of a board `distance` mm away, tilted by the rotation vector `tilt`.
    fn pose(distance: f64, tilt: Vector3<f64>) -> Isometry3<f64> {
        let rotation = UnitQuaternion::from_scaled_axis(tilt);
        let centre = Vector3::new(150.0, 110.0, 0.0);
        Isometry3::from_parts(
            (Vector3::new(0.0, 0.0, distance) - rotation * centre).into(),
            rotation,
        )
    }

    /// Returns where the ray through `pixel` meets the board, in board millimetres.
    fn on_board(pose: &Isometry3<f64>, pixel: Point2<f64>) -> Point3<f64> {
        let inverse = pose.inverse();
        let (nx, ny) = CAMERA.unproject(&pixel);
        let origin = inverse * Point3::origin();
        let direction = inverse * Vector3::new(nx, ny, 1.0);
        origin + direction * (-origin.z / direction.z)
    }

    /// Renders a dark board with light lines 1.5 mm wide every 10 mm, seen through
    /// [`CAMERA`] at `pose`, with 4 × 4 supersampling and ±4 levels of noise.
    fn render(pose: &Isometry3<f64>) -> Vec<u8> {
        let (width, height) = (320, 240);
        let mut noise = 0x2545_F491_4F6C_DD1D_u64;
        let mut pixels = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let mut light = 0;
                for sy in 0..4 {
                    for sx in 0..4 {
                        let px = f64::from(u16::try_from(x).unwrap()) + (f64::from(sx) - 1.5) / 4.0;
                        let py = f64::from(u16::try_from(y).unwrap()) + (f64::from(sy) - 1.5) / 4.0;
                        let board = on_board(pose, Point2::new(px, py));
                        let near = |v: f64| (v - (v / SPACING).round() * SPACING).abs() < 0.75;
                        light += u8::from(near(board.x) || near(board.y));
                    }
                }

                noise ^= noise << 13;
                noise ^= noise >> 7;
                noise ^= noise << 17;
                let jitter = i16::try_from(noise % 9).unwrap() - 4;
                let value = 50 + i16::from(light) * 120 / 16 + jitter;
                pixels.push(u8::try_from(value.clamp(0, 255)).unwrap());
            }
        }

        pixels
    }

    /// Returns the detection errors in pixels against the true crossings, and checks that the
    /// numbering is the true one up to a shift and a rotation of the board's axes.
    fn errors(pose: &Isometry3<f64>) -> Vec<f64> {
        let pixels = render(pose);
        let crossings = detect(&pixels, 320, 240);
        assert!(crossings.len() > 100, "found {}", crossings.len());
        let truth = |c: &Crossing| {
            let board = on_board(pose, c.pixel);
            let (i, j) = ((board.x / SPACING).round(), (board.y / SPACING).round());
            let exact = Point3::new(i * SPACING, j * SPACING, 0.0);
            let error = (CAMERA.project(&(pose * exact)).unwrap() - c.pixel).norm();
            #[expect(clippy::cast_possible_truncation, reason = "small grid indices")]
            ((i as i32, j as i32), error)
        };
        let matched: Vec<_> = crossings.iter().map(|c| (c, truth(c))).collect();
        let ((i0, j0), _) = matched[0].1;
        let (c0i, c0j) = (matched[0].0.i, matched[0].0.j);
        for (c, ((i, j), _)) in &matched {
            let (di, dj) = (c.i - c0i, c.j - c0j);
            let (ti, tj) = (i - i0, j - j0);
            let consistent = [(di, dj), (-dj, di), (-di, -dj), (dj, -di)].contains(&(ti, tj));
            assert!(
                consistent,
                "crossing ({}, {}) is truly ({i}, {j})",
                c.i, c.j
            );
        }

        matched.iter().map(|(_, (_, e))| *e).collect()
    }

    /// Returns the value below which a share `q` of `values` lies.
    #[expect(clippy::cast_possible_truncation, reason = "a rounded index")]
    fn quantile(values: &mut [f64], q: f64) -> f64 {
        values.sort_by(f64::total_cmp);
        let index = (f64::from(u32::try_from(values.len() - 1).unwrap()) * q).round();
        values[usize::try_from(index as i64).unwrap()]
    }

    #[test]
    fn finds_square_on_crossings_to_a_fraction_of_a_pixel() {
        let mut e = errors(&pose(180.0, Vector3::new(0.0, 0.0, 0.05)));
        let (median, p90) = (quantile(&mut e, 0.5), quantile(&mut e, 0.9));
        assert!(
            median < 0.1 && p90 < 0.2,
            "median {median:.3}, p90 {p90:.3}"
        );
    }

    #[test]
    fn finds_tilted_crossings_to_a_fraction_of_a_pixel() {
        let mut e = errors(&pose(180.0, Vector3::new(0.35, -0.45, 0.1)));
        let (median, p90) = (quantile(&mut e, 0.5), quantile(&mut e, 0.9));
        assert!(
            median < 0.12 && p90 < 0.3,
            "median {median:.3}, p90 {p90:.3}"
        );
    }

    #[test]
    fn numbers_a_receding_board_correctly() {
        // Lines down to 3 px apart on the far side.
        let mut e = errors(&pose(250.0, Vector3::new(0.35, -0.6, 0.1)));
        let (median, p90) = (quantile(&mut e, 0.5), quantile(&mut e, 0.9));
        assert!(
            median < 0.15 && p90 < 0.35,
            "median {median:.3}, p90 {p90:.3}"
        );
    }
}
