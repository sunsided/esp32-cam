//! The camera model: a pinhole with two radial distortion terms.

use nalgebra::{Point2, Point3};

/// What a calibration finds: focal lengths and principal point in pixels, and the radial
/// distortion of normalised coordinates, `r' = r (1 + k1 r² + k2 r⁴)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Intrinsics {
    /// Focal length along the image columns, in pixels.
    pub fx: f64,
    /// Focal length along the image rows, in pixels.
    pub fy: f64,
    /// Column of the principal point, in pixels from the centre of the left pixel.
    pub cx: f64,
    /// Row of the principal point, in pixels from the centre of the top pixel.
    pub cy: f64,
    /// Second-order radial distortion; negative for barrel distortion.
    pub k1: f64,
    /// Fourth-order radial distortion.
    pub k2: f64,
}

/// The calibration of this project's AI-Thinker ESP32-CAM (OV3660) at QVGA, 320 × 240, with the
/// sensor's mirror and flip off, and the default. Found on 2026-12-19 with the viewer from 22
/// handheld views of a cutting mat with a 1 cm grid: 0.40 px error over 17 views, 0.69 px over
/// the 5 held out. The focal length is not checked against a measured distance yet. Another
/// module's lens differs, and so does every other image size: calibrate those. The file
/// `calibration-320x240.toml` in the repository holds the same values.
pub const ESP32_CAM_QVGA: Intrinsics = Intrinsics {
    fx: 186.1605,
    fy: 185.8108,
    cx: 151.1522,
    cy: 125.0244,
    k1: -0.053_446,
    k2: 0.026_257,
};

/// The first calibration of the same camera, kept for comparison: 9 handheld snapshots,
/// 0.40 px error, no views held out. Its focal length is 2.5 % above [`ESP32_CAM_QVGA`].
pub const ESP32_CAM_QVGA_SNAPSHOTS: Intrinsics = Intrinsics {
    fx: 190.86,
    fy: 190.15,
    cx: 149.07,
    cy: 125.09,
    k1: -0.0610,
    k2: 0.0360,
};

impl Intrinsics {
    /// Number of parameters, in the order of [`Self::to_array`].
    pub const LEN: usize = 6;

    /// Returns the parameters as `[fx, fy, cx, cy, k1, k2]`.
    #[must_use]
    pub fn to_array(&self) -> [f64; Self::LEN] {
        [self.fx, self.fy, self.cx, self.cy, self.k1, self.k2]
    }

    /// Builds intrinsics from `[fx, fy, cx, cy, k1, k2]`.
    #[must_use]
    pub fn from_array([fx, fy, cx, cy, k1, k2]: [f64; Self::LEN]) -> Self {
        Self {
            fx,
            fy,
            cx,
            cy,
            k1,
            k2,
        }
    }

    /// Returns the pixel where a point in camera coordinates appears, or `None` behind the
    /// camera.
    #[must_use]
    pub fn project(&self, point: &Point3<f64>) -> Option<Point2<f64>> {
        if point.z <= f64::EPSILON {
            return None;
        }

        let (x, y) = self.distort(point.x / point.z, point.y / point.z);
        Some(Point2::new(self.fx * x + self.cx, self.fy * y + self.cy))
    }

    /// Returns the normalised coordinates (`x/z`, `y/z`) that `pixel` shows, undoing the
    /// distortion by fixed-point iteration. Accurate to well below a pixel within the image
    /// for the moderate distortion of camera modules.
    #[must_use]
    pub fn unproject(&self, pixel: &Point2<f64>) -> (f64, f64) {
        let distorted = ((pixel.x - self.cx) / self.fx, (pixel.y - self.cy) / self.fy);
        let mut point = distorted;
        for _ in 0..30 {
            let r2 = point.0 * point.0 + point.1 * point.1;
            let radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2;
            point = (distorted.0 / radial, distorted.1 / radial);
        }

        point
    }

    /// Applies the radial distortion to normalised coordinates.
    fn distort(&self, x: f64, y: f64) -> (f64, f64) {
        let r2 = x * x + y * y;
        let radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2;
        (x * radial, y * radial)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unproject_inverts_project() {
        let camera = Intrinsics {
            fx: 250.0,
            fy: 252.0,
            cx: 161.0,
            cy: 118.0,
            k1: -0.3,
            k2: 0.1,
        };
        let point = Point3::new(-0.5, 0.35, 1.0);
        let pixel = camera.project(&point).expect("in front");
        let (x, y) = camera.unproject(&pixel);
        assert!(
            (x - point.x).abs() < 1e-6 && (y - point.y).abs() < 1e-6,
            "({x}, {y})"
        );
    }
}
