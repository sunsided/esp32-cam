//! FAST-9 corners: a pixel whose ring of 16 neighbors at radius 3 has nine contiguous pixels
//! all brighter or all darker than it by more than a threshold.
//!
//! [`detect`] keeps only the strongest corner of each grid cell. That spreads the corners over
//! the frame, bounds their number, and replaces the non-maximum suppression.

use crate::luma::Luma;

/// The ring of radius 3, clockwise from the top.
const RING: [(i32, i32); 16] = [
    (0, -3),
    (1, -3),
    (2, -2),
    (3, -1),
    (3, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 3),
    (-1, 3),
    (-2, 2),
    (-3, 1),
    (-3, 0),
    (-3, -1),
    (-2, -2),
    (-1, -3),
];

/// Contiguous ring pixels a corner needs.
const ARC: usize = 9;

/// Returns the corner score at `(x, y)`, or `None` if it is no corner or its ring leaves the
/// frame. The score sums how far the ring pixels on the corner's side exceed the threshold.
#[must_use]
pub fn score(image: &impl Luma, x: i32, y: i32, threshold: u8) -> Option<u16> {
    let center = image.get(x, y)?;
    test(center, threshold, |i| {
        image.get(x + RING[i].0, y + RING[i].1)
    })
}

/// The FAST test for a pixel of brightness `center`, with `ring(i)` reading ring pixel `i`.
fn test(center: u8, threshold: u8, ring: impl Fn(usize) -> Option<u8>) -> Option<u16> {
    let center = i16::from(center);
    let threshold = i16::from(threshold);
    let side =
        |value: i16| i8::from(value > center + threshold) - i8::from(value < center - threshold);
    let compass = |i: usize| ring(i).map(|value| side(i16::from(value)));

    // An arc of nine covers at least one of top and bottom, and at least two of the four
    // compass points on one side. Most pixels fail at top and bottom, after three reads.
    let (top, bottom) = (compass(0)?, compass(8)?);
    if top == 0 && bottom == 0 {
        return None;
    }

    let (right, left) = (compass(4)?, compass(12)?);
    let count = |sign: i8| {
        [top, right, bottom, left]
            .iter()
            .filter(|&&s| s == sign)
            .count()
    };
    if count(1) < 2 && count(-1) < 2 {
        return None;
    }

    let mut values = [0i16; 16];
    for (i, value) in values.iter_mut().enumerate() {
        *value = i16::from(ring(i)?);
    }

    [1, -1].into_iter().find_map(|sign| {
        has_arc(&values, |value| side(value) == sign).then(|| {
            let excess = values
                .iter()
                .map(|&value| (value - center) * i16::from(sign) - threshold)
                .filter(|&excess| excess > 0)
                .sum::<i16>();
            u16::try_from(excess).unwrap_or(0)
        })
    })
}

/// Returns `true` if [`ARC`] contiguous ring pixels, wrapping around, satisfy `on_side`.
fn has_arc(ring: &[i16; 16], on_side: impl Fn(i16) -> bool) -> bool {
    let mut run = 0;
    for value in ring.iter().chain(ring.iter().take(ARC - 1)) {
        run = if on_side(*value) { run + 1 } else { 0 };
        if run >= ARC {
            return true;
        }
    }

    false
}

/// Finds the strongest corner in each `cell` × `cell` square of the frame and calls `emit`
/// with its position and score, row by row. Frames stored row by row are read directly.
pub fn detect(image: &impl Luma, threshold: u8, cell: u16, mut emit: impl FnMut(u16, u16, u16)) {
    let cell = cell.max(1);
    let (width, height) = (image.width(), image.height());
    let dense = image.dense().map(|pixels| (pixels, ring_offsets(width)));
    for top in (0..height).step_by(usize::from(cell)) {
        for left in (0..width).step_by(usize::from(cell)) {
            let area = (
                left,
                top,
                left.saturating_add(cell).min(width),
                top.saturating_add(cell).min(height),
            );
            let best = match &dense {
                Some((pixels, offsets)) => strongest(area, |x, y| {
                    score_dense(pixels, width, height, offsets, x, y, threshold)
                }),
                None => strongest(area, |x, y| {
                    score(image, i32::from(x), i32::from(y), threshold)
                }),
            };
            if let Some((x, y, score)) = best {
                emit(x, y, score);
            }
        }
    }
}

/// Returns the index offsets of the ring pixels in a frame `width` pixels wide.
fn ring_offsets(width: u16) -> [isize; 16] {
    let stride = isize::from(i16::try_from(width).unwrap_or(i16::MAX));
    RING.map(|(dx, dy)| dy as isize * stride + dx as isize)
}

/// [`score`] for a frame stored row by row, with precomputed ring offsets.
fn score_dense(
    pixels: &[u8],
    width: u16,
    height: u16,
    offsets: &[isize; 16],
    x: u16,
    y: u16,
    threshold: u8,
) -> Option<u16> {
    if x < 3 || y < 3 || x + 3 >= width || y + 3 >= height {
        return None;
    }

    let at = usize::from(y) * usize::from(width) + usize::from(x);
    let center = *pixels.get(at)?;
    test(center, threshold, |i| {
        pixels.get(at.wrapping_add_signed(offsets[i])).copied()
    })
}

/// Returns the strongest corner in `(left, top, right, bottom)`, scored by `score`.
fn strongest(
    (left, top, right, bottom): (u16, u16, u16, u16),
    score: impl Fn(u16, u16) -> Option<u16>,
) -> Option<(u16, u16, u16)> {
    let mut best = None;
    for y in top..bottom {
        for x in left..right {
            let Some(score) = score(x, y) else {
                continue;
            };
            if best.is_none_or(|(_, _, best)| score > best) {
                best = Some((x, y, score));
            }
        }
    }

    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::luma::Packed;

    /// Returns a 16 × 16 frame, dark with a bright square from (8, 8) on.
    fn square() -> [u8; 256] {
        core::array::from_fn(|i| if i % 16 >= 8 && i / 16 >= 8 { 200 } else { 20 })
    }

    #[test]
    fn the_corner_of_a_square_is_found() {
        let pixels = square();
        let frame = Packed::new(&pixels, 16, 16, 1);
        let mut found = None;
        detect(&frame, 20, 16, |x, y, _| found = Some((x, y)));
        let (x, y) = found.expect("one corner");
        assert!(
            x.abs_diff(8) <= 1 && y.abs_diff(8) <= 1,
            "at the corner, got {x},{y}"
        );
    }

    #[test]
    fn an_edge_is_no_corner() {
        let pixels = square();
        let frame = Packed::new(&pixels, 16, 16, 1);
        assert_eq!(score(&frame, 12, 8, 20), None, "straight edge");
        assert_eq!(score(&frame, 3, 3, 20), None, "flat");
    }
}
