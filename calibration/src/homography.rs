//! Homographies between the board plane and the image, by normalised direct linear transform.

use nalgebra::{DMatrix, Matrix3, Point2, SymmetricEigen};

/// Returns the homography `H` with `image ~ H · (board, 1)`, from at least four pairs, or
/// `None` if the pairs are fewer or degenerate. Both point sets are moved to their centroid
/// and scaled to a mean distance of √2 first (Hartley), which keeps the system well
/// conditioned with millimetres on one side and pixels on the other.
#[must_use]
pub fn fit(board: &[Point2<f64>], image: &[Point2<f64>]) -> Option<Matrix3<f64>> {
    if board.len() != image.len() || board.len() < 4 {
        return None;
    }

    let from = normalisation(board)?;
    let to = normalisation(image)?;
    let mut system = DMatrix::zeros(2 * board.len(), 9);
    for (row, (b, i)) in board.iter().zip(image).enumerate() {
        let b = from.transform_point(b);
        let i = to.transform_point(i);
        let rows = [
            [b.x, b.y, 1.0, 0.0, 0.0, 0.0, -i.x * b.x, -i.x * b.y, -i.x],
            [0.0, 0.0, 0.0, b.x, b.y, 1.0, -i.y * b.x, -i.y * b.y, -i.y],
        ];
        for (offset, values) in rows.iter().enumerate() {
            for (column, value) in values.iter().enumerate() {
                system[(2 * row + offset, column)] = *value;
            }
        }
    }

    let normal = system.transpose() * &system;
    let eigen = SymmetricEigen::new(normal);
    let smallest = eigen.eigenvalues.imin();
    let h = eigen.eigenvectors.column(smallest);
    let normalised = Matrix3::from_row_slice(h.as_slice());
    let homography = to.matrix().try_inverse()? * normalised * from.matrix();
    let scale = homography[(2, 2)];
    (scale.abs() > f64::EPSILON).then(|| homography / scale)
}

/// Applies a homography to a board point.
#[must_use]
pub fn apply(homography: &Matrix3<f64>, point: &Point2<f64>) -> Point2<f64> {
    let p = homography * point.to_homogeneous();
    Point2::new(p.x / p.z, p.y / p.z)
}

/// A similarity that moves points to their centroid and scales them to a mean distance of √2.
struct Normalisation(Matrix3<f64>);

impl Normalisation {
    /// Returns the transformation matrix.
    fn matrix(&self) -> Matrix3<f64> {
        self.0
    }

    /// Applies the transformation.
    fn transform_point(&self, point: &Point2<f64>) -> Point2<f64> {
        apply(&self.0, point)
    }
}

/// Returns the [`Normalisation`] of `points`, or `None` if they all coincide.
fn normalisation(points: &[Point2<f64>]) -> Option<Normalisation> {
    let count = f64::from(u32::try_from(points.len()).ok()?);
    let centroid = points
        .iter()
        .fold(Point2::origin(), |sum, p| sum + p.coords)
        / count;
    let mean = points.iter().map(|p| (p - centroid).norm()).sum::<f64>() / count;
    if mean <= f64::EPSILON {
        return None;
    }

    let scale = core::f64::consts::SQRT_2 / mean;
    Some(Normalisation(Matrix3::new(
        scale,
        0.0,
        -scale * centroid.x,
        0.0,
        scale,
        -scale * centroid.y,
        0.0,
        0.0,
        1.0,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_a_known_homography() {
        let truth = Matrix3::new(2.1, 0.3, 150.0, -0.2, 1.9, 110.0, 0.0008, -0.0005, 1.0);
        let board: Vec<_> = (0..5)
            .flat_map(|i| {
                (0..4).map(move |j| Point2::new(f64::from(i) * 10.0, f64::from(j) * 10.0))
            })
            .collect();
        let image: Vec<_> = board.iter().map(|p| apply(&truth, p)).collect();
        let fitted = fit(&board, &image).expect("fits");
        for (b, i) in board.iter().zip(&image) {
            assert!((apply(&fitted, b) - i).norm() < 1e-6, "maps {b} to {i}");
        }
    }
}
