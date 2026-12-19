//! BRIEF-256 descriptors: 256 brightness comparisons between point pairs around a keypoint,
//! on a slightly smoothed image. Two descriptors compare by Hamming distance.

use crate::luma::Luma;

/// 256 comparison bits.
pub type Descriptor = [u32; 8];

/// Largest offset of a comparison point from the keypoint.
const RADIUS: i32 = 12;

/// Half the side of the smoothing box: 3 × 3 pixels.
const SMOOTH: i32 = 1;

/// Pixels per side of the patch a descriptor reads.
const SIDE: usize = (2 * (RADIUS + SMOOTH) + 1) as usize;

/// The comparison pairs: `(x1, y1, x2, y2)` offsets, fixed pseudo-random within the radius.
const PAIRS: [(i8, i8, i8, i8); 256] = pairs();

/// Builds [`PAIRS`] with a linear congruential generator, so that every build compares the
/// same points.
#[expect(
    clippy::cast_possible_truncation,
    reason = "values are below 2 * RADIUS + 1 = 25; const fn cannot use TryFrom"
)]
const fn pairs() -> [(i8, i8, i8, i8); 256] {
    let mut pairs = [(0, 0, 0, 0); 256];
    let mut state: u32 = 0x2545_F491;
    let mut i = 0;
    while i < 256 {
        let mut values = [0i8; 4];
        let mut j = 0;
        while j < 4 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // 0..=24 from the high bits, then centered.
            values[j] = ((state >> 16) % (2 * RADIUS as u32 + 1)) as i8 - RADIUS as i8;
            j += 1;
        }
        pairs[i] = (values[0], values[1], values[2], values[3]);
        i += 1;
    }

    pairs
}

/// Returns the descriptor of the keypoint at `(x, y)`, or `None` if its patch leaves the
/// frame.
#[must_use]
pub fn describe(image: &impl Luma, x: i32, y: i32) -> Option<Descriptor> {
    let patch = patch(image, x, y)?;
    let smoothed = |dx: i8, dy: i8| {
        let cx = usize::try_from(i32::from(dx) + RADIUS + SMOOTH).unwrap_or(0);
        let cy = usize::try_from(i32::from(dy) + RADIUS + SMOOTH).unwrap_or(0);
        let mut sum = 0u16;
        for row in cy - 1..=cy + 1 {
            for column in cx - 1..=cx + 1 {
                sum += u16::from(patch[row * SIDE + column]);
            }
        }

        sum
    };

    let mut descriptor = [0u32; 8];
    for (bit, &(x1, y1, x2, y2)) in PAIRS.iter().enumerate() {
        if smoothed(x1, y1) < smoothed(x2, y2) {
            descriptor[bit / 32] |= 1 << (bit % 32);
        }
    }

    Some(descriptor)
}

/// Copies the square around `(x, y)` that the comparisons read, or returns `None` if it
/// leaves the frame.
fn patch(image: &impl Luma, x: i32, y: i32) -> Option<[u8; SIDE * SIDE]> {
    let reach = RADIUS + SMOOTH;
    let mut patch = [0u8; SIDE * SIDE];
    for (row, dy) in (-reach..=reach).enumerate() {
        for (column, dx) in (-reach..=reach).enumerate() {
            patch[row * SIDE + column] = image.get(x + dx, y + dy)?;
        }
    }

    Some(patch)
}

/// Returns the number of differing bits.
#[must_use]
pub fn distance(a: &Descriptor, b: &Descriptor) -> u32 {
    a.iter().zip(b).map(|(a, b)| (a ^ b).count_ones()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::luma::Packed;

    /// Returns a 64 × 64 frame of a smooth, non-repeating pattern.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "indices below 4096, values below 251"
    )]
    fn texture() -> [u8; 4096] {
        core::array::from_fn(|i| {
            let (x, y) = ((i % 64) as u32, (i / 64) as u32);
            ((x * x + 3 * y * y + 5 * x * y) / 7 % 251) as u8
        })
    }

    #[test]
    fn the_same_spot_matches_a_shifted_copy() {
        let pixels = texture();
        let shifted: [u8; 4096] =
            core::array::from_fn(|i| if i % 64 >= 3 { pixels[i - 3] } else { 0 });
        let a = describe(&Packed::new(&pixels, 64, 64, 1), 30, 30).unwrap();
        let b = describe(&Packed::new(&shifted, 64, 64, 1), 33, 30).unwrap();
        let other = describe(&Packed::new(&pixels, 64, 64, 1), 20, 40).unwrap();
        assert_eq!(distance(&a, &b), 0, "same pixels, same bits");
        assert!(distance(&a, &other) > 40, "another spot differs");
    }

    #[test]
    fn a_patch_over_the_edge_has_no_descriptor() {
        let pixels = texture();
        assert!(
            describe(&Packed::new(&pixels, 64, 64, 1), 5, 30).is_none(),
            "too close to the edge"
        );
    }
}
