//! Calibration from several views: initial estimates from homographies, then a joint
//! Levenberg-Marquardt refinement of the intrinsics and every view's pose.

use core::fmt;

use nalgebra::{DMatrix, DVector, Isometry3, Matrix3, Point2, Point3, Rotation3, Vector3};

use crate::camera::Intrinsics;
use crate::homography;

/// Fewest views [`calibrate`] accepts.
const MIN_VIEWS: usize = 3;

/// Fewest crossings a view needs for a stable homography.
const MIN_POINTS: usize = 8;

/// How many times the median reprojection error marks a crossing as an outlier.
const OUTLIER_FACTOR: f64 = 4.0;

/// Smallest reprojection error, in pixels, that marks a crossing as an outlier.
const MIN_OUTLIER: f64 = 1.5;

/// Largest relative standard deviation of a focal length that still counts as determined.
const MAX_FOCAL_SPREAD: f64 = 0.05;

/// Largest standard deviation of the principal point that still counts as determined, in
/// pixels.
const MAX_CENTRE_SPREAD: f64 = 10.0;

/// One picture of the board: crossings on the board and where they appear in the image.
#[derive(Debug, Clone, Default)]
pub struct View {
    /// Crossings on the board plane, in millimetres. The board lies at `z = 0`.
    pub board: Vec<Point2<f64>>,
    /// The same crossings in the image, in pixels; same order and length as `board`.
    pub image: Vec<Point2<f64>>,
}

/// The result of [`calibrate`].
#[derive(Debug, Clone)]
pub struct Calibration {
    /// The fitted camera.
    pub intrinsics: Intrinsics,
    /// One standard deviation of each intrinsic parameter, from the fit's covariance.
    pub std_dev: Intrinsics,
    /// Root mean square distance between observed and reprojected crossings, in pixels, over
    /// the crossings kept: see [`dropped`](Self::dropped).
    pub rms: f64,
    /// Crossings left out as misdetections, because they reprojected far off after a first fit.
    pub dropped: usize,
    /// The same per view, in the order of the views.
    pub view_rms: Vec<f64>,
    /// The pose of the board in camera coordinates per view, in millimetres.
    pub poses: Vec<Isometry3<f64>>,
}

/// Why [`calibrate`] found no camera.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// Fewer than three views.
    TooFewViews(usize),
    /// A view has fewer than eight crossings, mismatched lists, or crossings on a line.
    BadView(usize),
    /// The views give no focal length: every board faces the camera squarely. Tilt it.
    NoFocalLength,
    /// The views leave some parameters undetermined, for example when the board was only
    /// ever tilted about one axis. Holds the standard deviations of the fit.
    Degenerate(Intrinsics),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewViews(count) => write!(f, "{count} views; at least {MIN_VIEWS} needed"),
            Self::BadView(index) => write!(f, "view {index} has too few or collinear crossings"),
            Self::NoFocalLength => write!(f, "no focal length: tilt the board in some views"),
            Self::Degenerate(std) => write!(
                f,
                "parameters undetermined (σ fx {:.1}, fy {:.1}, cx {:.1}, cy {:.1} px): \
                 tilt the board about different axes",
                std.fx, std.fy, std.cx, std.cy
            ),
        }
    }
}

impl std::error::Error for Error {}

/// Finds the camera that explains all `views` of an image `width` × `height` pixels.
///
/// # Errors
///
/// [`Error::TooFewViews`] below three views, [`Error::BadView`] for a view without a usable
/// homography, [`Error::NoFocalLength`] if no view is tilted, and [`Error::Degenerate`] if the
/// fit leaves the focal lengths or the principal point loose.
pub fn calibrate(views: &[View], width: u32, height: u32) -> Result<Calibration, Error> {
    if views.len() < MIN_VIEWS {
        return Err(Error::TooFewViews(views.len()));
    }

    let homographies = views
        .iter()
        .enumerate()
        .map(|(index, view)| view_homography(view).ok_or(Error::BadView(index)))
        .collect::<Result<Vec<_>, _>>()?;
    let centre = Point2::new(
        (f64::from(width) - 1.0) / 2.0,
        (f64::from(height) - 1.0) / 2.0,
    );
    let focal = focal_length(&homographies, centre).ok_or(Error::NoFocalLength)?;
    let initial = Intrinsics {
        fx: focal,
        fy: focal,
        cx: centre.x,
        cy: centre.y,
        k1: 0.0,
        k2: 0.0,
    };
    let poses: Vec<_> = homographies
        .iter()
        .map(|h| pose_from_homography(h, &initial))
        .collect();

    let fit = levenberg_marquardt(pack(&initial, &poses), |x| all_residuals(x, views));
    let inliers = without_outliers(views, &fit.x);
    let dropped = views.iter().map(|v| v.board.len()).sum::<usize>()
        - inliers.iter().map(|v| v.board.len()).sum::<usize>();
    let views = inliers.as_slice();
    let fit = levenberg_marquardt(fit.x, |x| all_residuals(x, views));
    let (intrinsics, poses) = unpack(&fit.x, views.len());
    let std_dev = Intrinsics::from_array(fit.std_dev(Intrinsics::LEN).ok_or(Error::Degenerate(
        Intrinsics {
            fx: f64::INFINITY,
            fy: f64::INFINITY,
            cx: f64::INFINITY,
            cy: f64::INFINITY,
            k1: f64::INFINITY,
            k2: f64::INFINITY,
        },
    ))?);
    if std_dev.fx > MAX_FOCAL_SPREAD * intrinsics.fx
        || std_dev.fy > MAX_FOCAL_SPREAD * intrinsics.fy
        || std_dev.cx > MAX_CENTRE_SPREAD
        || std_dev.cy > MAX_CENTRE_SPREAD
    {
        return Err(Error::Degenerate(std_dev));
    }

    let view_rms = views
        .iter()
        .zip(&poses)
        .map(|(view, pose)| rms(&residuals(&intrinsics, pose, view)))
        .collect();
    Ok(Calibration {
        intrinsics,
        std_dev,
        rms: rms(fit.residuals.as_slice()),
        dropped,
        view_rms,
        poses,
    })
}

/// Fits the pose of the board in one view with fixed `intrinsics`, for checking a calibration
/// on views it did not use. Returns the pose and the root mean square reprojection error in
/// pixels, or `None` if the view has no usable homography.
#[must_use]
pub fn fit_pose(intrinsics: &Intrinsics, view: &View) -> Option<(Isometry3<f64>, f64)> {
    let initial = pose_from_homography(&view_homography(view)?, intrinsics);
    let fit = levenberg_marquardt(pose_to_vector(&initial), |x| {
        DVector::from_vec(residuals(intrinsics, &pose_from_slice(x.as_slice()), view))
    });
    Some((
        pose_from_slice(fit.x.as_slice()),
        rms(fit.residuals.as_slice()),
    ))
}

/// Returns the views without crossings that reproject further than [`OUTLIER_FACTOR`] times
/// the median error, at least [`MIN_OUTLIER`] pixels, for the parameters `x`. Those are
/// misdetections: a crossing on a hand, or on the board's edge.
fn without_outliers(views: &[View], x: &DVector<f64>) -> Vec<View> {
    let (intrinsics, poses) = unpack(x, views.len());
    let errors: Vec<Vec<f64>> = views
        .iter()
        .zip(&poses)
        .map(|(view, pose)| {
            residuals(&intrinsics, pose, view)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[x, y]| x.hypot(*y))
                .collect()
        })
        .collect();
    let mut all: Vec<f64> = errors.iter().flatten().copied().collect();
    all.sort_by(f64::total_cmp);
    let median = all.get(all.len() / 2).copied().unwrap_or(0.0);
    let limit = (OUTLIER_FACTOR * median).max(MIN_OUTLIER);
    views
        .iter()
        .zip(&errors)
        .map(|(view, errors)| {
            let keep = |k: &usize| errors[*k] <= limit;
            let indices: Vec<usize> = (0..errors.len()).filter(keep).collect();
            View {
                board: indices.iter().map(|&k| view.board[k]).collect(),
                image: indices.iter().map(|&k| view.image[k]).collect(),
            }
        })
        .collect()
}

/// Returns the homography of a view, or `None` if it has too few or degenerate crossings.
fn view_homography(view: &View) -> Option<Matrix3<f64>> {
    if view.board.len() < MIN_POINTS || view.board.len() != view.image.len() {
        return None;
    }

    homography::fit(&view.board, &view.image)
}

/// Estimates one focal length shared by both axes, with the principal point at `centre` and no
/// skew, from Zhang's two constraints per homography: the images of the board's axes are
/// orthogonal and of equal length. Solves them for `1/f²` by least squares; returns `None` if
/// that is not positive, which happens when no board is tilted.
fn focal_length(homographies: &[Matrix3<f64>], centre: Point2<f64>) -> Option<f64> {
    let shift = Matrix3::new(1.0, 0.0, -centre.x, 0.0, 1.0, -centre.y, 0.0, 0.0, 1.0);
    let (mut aa, mut ab) = (0.0, 0.0);
    for homography in homographies {
        let h = shift * homography;
        let scale = h.fixed_view::<3, 2>(0, 0).norm();
        let h = h / scale;
        let (h1, h2) = (h.column(0), h.column(1));
        let equations = [
            (h1.x * h2.x + h1.y * h2.y, h1.z * h2.z),
            (
                h1.x * h1.x + h1.y * h1.y - h2.x * h2.x - h2.y * h2.y,
                h1.z * h1.z - h2.z * h2.z,
            ),
        ];
        for (a, b) in equations {
            aa += a * a;
            ab += a * b;
        }
    }

    let inverse_square = -ab / aa;
    (inverse_square.is_finite() && inverse_square > 0.0).then(|| inverse_square.recip().sqrt())
}

/// Returns the board's pose from a homography and a camera, ignoring distortion: the first two
/// columns of `K⁻¹ H` are the board's axes, the third its origin. The rotation is the nearest
/// orthonormal matrix; the board is placed in front of the camera.
fn pose_from_homography(homography: &Matrix3<f64>, intrinsics: &Intrinsics) -> Isometry3<f64> {
    let k_inverse = Matrix3::new(
        intrinsics.fx.recip(),
        0.0,
        -intrinsics.cx / intrinsics.fx,
        0.0,
        intrinsics.fy.recip(),
        -intrinsics.cy / intrinsics.fy,
        0.0,
        0.0,
        1.0,
    );
    let m = k_inverse * homography;
    let mut scale = 2.0 / (m.column(0).norm() + m.column(1).norm());
    if m[(2, 2)] * scale < 0.0 {
        scale = -scale;
    }

    let r1 = m.column(0) * scale;
    let r2 = m.column(1) * scale;
    let rotation = Matrix3::from_columns(&[r1, r2, r1.cross(&r2)]);
    let svd = rotation.svd(true, true);
    let (u, v_t) = (svd.u.unwrap_or_default(), svd.v_t.unwrap_or_default());
    let mut nearest = u * v_t;
    if nearest.determinant() < 0.0 {
        nearest = -nearest;
    }

    let rotation = Rotation3::from_matrix_unchecked(nearest);
    let translation = Vector3::from(m.column(2) * scale);
    Isometry3::from_parts(translation.into(), rotation.into())
}

/// Returns the reprojection residuals of one view, `(projected - observed)` per crossing as
/// x then y. A crossing behind the camera counts as 1000 px off.
fn residuals(intrinsics: &Intrinsics, pose: &Isometry3<f64>, view: &View) -> Vec<f64> {
    view.board
        .iter()
        .zip(&view.image)
        .flat_map(|(board, observed)| {
            let camera = pose * Point3::new(board.x, board.y, 0.0);
            intrinsics
                .project(&camera)
                .map_or([1000.0, 1000.0], |p| [p.x - observed.x, p.y - observed.y])
        })
        .collect()
}

/// Returns the residuals of all views for a packed parameter vector.
fn all_residuals(x: &DVector<f64>, views: &[View]) -> DVector<f64> {
    let (intrinsics, poses) = unpack(x, views.len());
    let values = views
        .iter()
        .zip(&poses)
        .flat_map(|(view, pose)| residuals(&intrinsics, pose, view));
    DVector::from_iterator(views.iter().map(|v| 2 * v.board.len()).sum(), values)
}

/// Packs the intrinsics and then six values per pose (rotation vector, translation) into one
/// parameter vector.
fn pack(intrinsics: &Intrinsics, poses: &[Isometry3<f64>]) -> DVector<f64> {
    let values = intrinsics.to_array().into_iter().chain(
        poses
            .iter()
            .flat_map(|p| pose_to_vector(p).data.as_vec().clone()),
    );
    DVector::from_iterator(Intrinsics::LEN + 6 * poses.len(), values)
}

/// Splits a parameter vector of [`pack`] into intrinsics and `count` poses.
fn unpack(x: &DVector<f64>, count: usize) -> (Intrinsics, Vec<Isometry3<f64>>) {
    let values = x.as_slice();
    let mut intrinsics = [0.0; Intrinsics::LEN];
    intrinsics.copy_from_slice(&values[..Intrinsics::LEN]);
    let poses = values[Intrinsics::LEN..]
        .as_chunks::<6>()
        .0
        .iter()
        .take(count)
        .map(|values| pose_from_slice(values))
        .collect();
    (Intrinsics::from_array(intrinsics), poses)
}

/// Returns a pose as rotation vector and translation.
fn pose_to_vector(pose: &Isometry3<f64>) -> DVector<f64> {
    let r = pose.rotation.scaled_axis();
    let t = pose.translation.vector;
    DVector::from_vec(vec![r.x, r.y, r.z, t.x, t.y, t.z])
}

/// Builds a pose from rotation vector and translation, six values.
fn pose_from_slice(values: &[f64]) -> Isometry3<f64> {
    Isometry3::new(
        Vector3::new(values[3], values[4], values[5]),
        Vector3::new(values[0], values[1], values[2]),
    )
}

/// Returns the root mean square of residual pairs, as distances in pixels.
fn rms(residuals: &[f64]) -> f64 {
    let pairs = residuals.len() / 2;
    if pairs == 0 {
        return 0.0;
    }

    (residuals.iter().map(|r| r * r).sum::<f64>() / count(pairs)).sqrt()
}

/// Converts a count to a float.
fn count(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// The outcome of [`levenberg_marquardt`].
struct Fit {
    /// The parameters at the minimum.
    x: DVector<f64>,
    /// The residuals there.
    residuals: DVector<f64>,
    /// `JᵀJ` there, for the covariance.
    normal: DMatrix<f64>,
}

impl Fit {
    /// Returns the standard deviations of the first `n` parameters, from `σ² (JᵀJ)⁻¹` with the
    /// residual variance `σ²`, or `None` if `JᵀJ` is singular.
    fn std_dev<const N: usize>(&self, n: usize) -> Option<[f64; N]> {
        let degrees = self
            .residuals
            .len()
            .checked_sub(self.x.len())
            .filter(|&d| d > 0)?;
        let variance = self.residuals.norm_squared() / count(degrees);
        let covariance = self.normal.clone().try_inverse()?;
        let mut std = [0.0; N];
        for (i, value) in std.iter_mut().enumerate().take(n) {
            *value = (covariance[(i, i)] * variance).max(0.0).sqrt();
        }

        Some(std)
    }
}

/// Minimises the squared `residuals` from `x`, with a forward-difference Jacobian and
/// Marquardt's diagonal damping. Small problems only: the Jacobian is dense.
fn levenberg_marquardt(
    mut x: DVector<f64>,
    residuals: impl Fn(&DVector<f64>) -> DVector<f64>,
) -> Fit {
    let mut r = residuals(&x);
    let mut cost = r.norm_squared();
    let mut damping = 1e-3;
    let mut jacobian = numeric_jacobian(&x, &r, &residuals);
    for _ in 0..200 {
        let normal = jacobian.transpose() * &jacobian;
        let gradient = jacobian.transpose() * &r;
        let mut damped = normal.clone();
        for i in 0..damped.nrows() {
            damped[(i, i)] += damping * normal[(i, i)].max(1e-12);
        }

        let Some(step) = damped.cholesky().map(|c| c.solve(&(-&gradient))) else {
            damping *= 10.0;
            continue;
        };
        let candidate = &x + &step;
        let candidate_r = residuals(&candidate);
        let candidate_cost = candidate_r.norm_squared();
        if candidate_cost < cost {
            let improvement = (cost - candidate_cost) / cost.max(f64::MIN_POSITIVE);
            x = candidate;
            r = candidate_r;
            cost = candidate_cost;
            damping = (damping * 0.3).max(1e-12);
            jacobian = numeric_jacobian(&x, &r, &residuals);
            if improvement < 1e-12 {
                break;
            }
        } else {
            damping *= 10.0;
            if damping > 1e12 {
                break;
            }
        }
    }

    let normal = jacobian.transpose() * &jacobian;
    Fit {
        x,
        residuals: r,
        normal,
    }
}

/// Returns the Jacobian of `residuals` at `x` by forward differences, `r` being the residuals
/// at `x`.
fn numeric_jacobian(
    x: &DVector<f64>,
    r: &DVector<f64>,
    residuals: &impl Fn(&DVector<f64>) -> DVector<f64>,
) -> DMatrix<f64> {
    let mut jacobian = DMatrix::zeros(r.len(), x.len());
    let mut probe = x.clone();
    for column in 0..x.len() {
        let step = 1e-7 * (1.0 + x[column].abs());
        probe[column] = x[column] + step;
        let shifted = residuals(&probe);
        jacobian.set_column(column, &((shifted - r) / step));
        probe[column] = x[column];
    }

    jacobian
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::UnitQuaternion;

    /// A QVGA camera module with barrel distortion.
    const TRUTH: Intrinsics = Intrinsics {
        fx: 255.0,
        fy: 253.0,
        cx: 163.5,
        cy: 117.0,
        k1: -0.28,
        k2: 0.09,
    };

    /// Deterministic uniform numbers in `[-1, 1)`, xorshift.
    struct Noise(u64);

    impl Noise {
        /// Returns the next number.
        #[expect(clippy::cast_precision_loss, reason = "53 random bits")]
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        }
    }

    /// Returns a view of a 24 × 18 grid at 10 mm, seen at 250 mm, tilted by the rotation
    /// vector `tilt`, with uniform pixel noise up to `noise` and only crossings inside QVGA.
    fn view(tilt: Vector3<f64>, shift: Vector3<f64>, noise: f64, random: &mut Noise) -> View {
        let rotation = UnitQuaternion::from_scaled_axis(tilt);
        let centre = Vector3::new(115.0, 85.0, 0.0);
        let pose = Isometry3::from_parts(
            (Vector3::new(0.0, 0.0, 250.0) + shift - rotation * centre).into(),
            rotation,
        );
        let mut result = View::default();
        for i in 0..24 {
            for j in 0..18 {
                let board = Point2::new(f64::from(i) * 10.0, f64::from(j) * 10.0);
                let Some(pixel) = TRUTH.project(&(pose * Point3::new(board.x, board.y, 0.0)))
                else {
                    continue;
                };
                if (0.0..319.0).contains(&pixel.x) && (0.0..239.0).contains(&pixel.y) {
                    result.board.push(board);
                    result
                        .image
                        .push(pixel + Vector3::new(random.next(), random.next(), 0.0).xy() * noise);
                }
            }
        }

        result
    }

    /// Returns `count` views tilted up to about 40° about varying axes.
    fn views(count: usize, noise: f64) -> Vec<View> {
        let mut random = Noise(0x9E37_79B9_7F4A_7C15);
        (0..count)
            .map(|_| {
                let tilt = Vector3::new(
                    0.6 * random.next(),
                    0.6 * random.next(),
                    0.3 * random.next(),
                );
                let shift = Vector3::new(
                    30.0 * random.next(),
                    20.0 * random.next(),
                    60.0 * random.next(),
                );
                view(tilt, shift, noise, &mut random)
            })
            .collect()
    }

    #[test]
    fn recovers_a_known_camera_from_noisy_views() {
        let all = views(15, 0.3);
        let calibration = calibrate(&all, 320, 240).expect("calibrates");
        let found = calibration.intrinsics;
        assert!((found.fx / TRUTH.fx - 1.0).abs() < 0.01, "fx {}", found.fx);
        assert!((found.fy / TRUTH.fy - 1.0).abs() < 0.01, "fy {}", found.fy);
        assert!((found.cx - TRUTH.cx).abs() < 2.0, "cx {}", found.cx);
        assert!((found.cy - TRUTH.cy).abs() < 2.0, "cy {}", found.cy);
        assert!((found.k1 - TRUTH.k1).abs() < 0.03, "k1 {}", found.k1);
        assert!(calibration.rms < 0.3, "rms {}", calibration.rms);
    }

    #[test]
    fn a_held_out_view_fits_the_calibration() {
        let all = views(16, 0.3);
        let calibration = calibrate(&all[..12], 320, 240).expect("calibrates");
        for view in &all[12..] {
            let (_, rms) = fit_pose(&calibration.intrinsics, view).expect("fits");
            assert!(rms < 0.3, "held-out rms {rms}");
        }
    }

    #[test]
    fn square_on_views_have_no_focal_length() {
        let mut random = Noise(7);
        let flat: Vec<_> = (0..5)
            .map(|_| view(Vector3::zeros(), Vector3::zeros(), 0.0, &mut random))
            .collect();
        assert!(matches!(
            calibrate(&flat, 320, 240),
            Err(Error::NoFocalLength | Error::Degenerate(_))
        ));
    }
}
