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
