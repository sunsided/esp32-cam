//! Matches the keypoints of each frame with those of the frame before, and keeps track IDs
//! across frames.
//!
//! A matched keypoint inherits the ID of its predecessor, so a host can chain the matches of
//! many frames into tracks, as visual odometry and reconstruction need. A keypoint without a
//! match starts a new track.

use crate::brief::{self, Descriptor};
use crate::fast;
use crate::luma::Luma;

/// A corner with its descriptor and track.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Keypoint {
    /// Column in pixels.
    pub x: u16,
    /// Row in pixels.
    pub y: u16,
    /// Track ID, shared with the matched keypoints of earlier frames. Wraps after 65535.
    pub id: u16,
    /// Frames the track has been matched in a row; 0 for a new track.
    pub age: u16,
    /// The BRIEF descriptor.
    pub descriptor: Descriptor,
}

/// One match: where a track is now and how far it moved since the frame before.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Flow {
    /// Track ID.
    pub id: u16,
    /// Column now, in pixels.
    pub x: u16,
    /// Row now, in pixels.
    pub y: u16,
    /// Columns moved since the frame before.
    pub dx: i16,
    /// Rows moved since the frame before.
    pub dy: i16,
}

/// Tuning of detection and matching.
#[derive(Debug, Clone, Copy)]
pub struct Params {
    /// FAST threshold in grey levels.
    pub threshold: u8,
    /// Side of the cells that each keep their strongest corner, in pixels.
    pub cell: u16,
    /// Farthest a keypoint may move between two frames, in pixels along each axis.
    pub search: u16,
    /// Largest Hamming distance of a match, of 256 bits.
    pub max_distance: u32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            threshold: 20,
            cell: 16,
            search: 32,
            max_distance: 50,
        }
    }
}

/// Counts of one frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Summary {
    /// Keypoints with a descriptor found in the frame.
    pub detected: u16,
    /// Of those, the ones matched with the frame before.
    pub matched: u16,
}

/// Keeps the keypoints of the last frame in caller-provided memory.
#[derive(Debug)]
pub struct Tracker<'a> {
    /// The keypoints of the last frame; the first `len` are valid.
    points: &'a mut [Keypoint],
    /// Number of valid entries in `points`.
    len: usize,
    /// The keypoints of the frame being processed.
    scratch: &'a mut [Keypoint],
    /// ID of the next new track.
    next_id: u16,
}

/// The most keypoints of the last frame that a match can claim; more are matched without
/// checking that two keypoints claim the same predecessor.
const CLAIMABLE: usize = 512;

impl<'a> Tracker<'a> {
    /// Starts without keypoints. A frame yields at most `scratch.len()` keypoints, and at most
    /// `points.len()` of them are kept for the next frame.
    pub fn new(points: &'a mut [Keypoint], scratch: &'a mut [Keypoint]) -> Self {
        Self {
            points,
            len: 0,
            scratch,
            next_id: 0,
        }
    }

    /// Forgets the keypoints, for example after a change of size or format.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Finds the keypoints of the next frame, matches them with the last frame's, and calls
    /// `on_flow` for every match.
    pub fn update(
        &mut self,
        image: &impl Luma,
        params: &Params,
        mut on_flow: impl FnMut(Flow),
    ) -> Summary {
        let found = self.detect(image, params);
        let mut claimed = [0u64; CLAIMABLE / 64];
        let mut matched = 0u16;

        for index in 0..found {
            let new = self.scratch[index];
            if let Some(old) = self.best_match(&new, params, &claimed) {
                claim(&mut claimed, old);
                let previous = self.points[old];
                self.scratch[index].id = previous.id;
                self.scratch[index].age = previous.age.saturating_add(1);
                matched += 1;
                on_flow(Flow {
                    id: previous.id,
                    x: new.x,
                    y: new.y,
                    dx: delta(new.x, previous.x),
                    dy: delta(new.y, previous.y),
                });
            } else {
                self.scratch[index].id = self.next_id;
                self.next_id = self.next_id.wrapping_add(1);
            }
        }

        let kept = found.min(self.points.len());
        self.points[..kept].copy_from_slice(&self.scratch[..kept]);
        self.len = kept;

        Summary {
            detected: u16::try_from(found).unwrap_or(u16::MAX),
            matched,
        }
    }

    /// Fills `scratch` with the frame's keypoints and returns how many there are.
    fn detect(&mut self, image: &impl Luma, params: &Params) -> usize {
        let mut found = 0;
        let scratch = &mut *self.scratch;
        fast::detect(image, params.threshold, params.cell, |x, y, _| {
            if found >= scratch.len() {
                return;
            }

            if let Some(descriptor) = brief::describe(image, i32::from(x), i32::from(y)) {
                scratch[found] = Keypoint {
                    x,
                    y,
                    id: 0,
                    age: 0,
                    descriptor,
                };
                found += 1;
            }
        });

        found
    }

    /// Returns the index of the last frame's keypoint that matches `new`: within the search
    /// distance, not claimed yet, close enough in Hamming distance, and clearly closer than
    /// the runner-up.
    fn best_match(&self, new: &Keypoint, params: &Params, claimed: &[u64]) -> Option<usize> {
        let mut best: Option<(usize, u32)> = None;
        let mut second = u32::MAX;
        for (index, old) in self.points[..self.len].iter().enumerate() {
            if old.x.abs_diff(new.x) > params.search
                || old.y.abs_diff(new.y) > params.search
                || is_claimed(claimed, index)
            {
                continue;
            }

            let distance = brief::distance(&old.descriptor, &new.descriptor);
            match best {
                Some((_, best_distance)) if distance >= best_distance => {
                    second = second.min(distance);
                }
                _ => {
                    if let Some((_, best_distance)) = best {
                        second = second.min(best_distance);
                    }
                    best = Some((index, distance));
                }
            }
        }

        // The ratio test: the best at most 80 % of the runner-up.
        let (index, distance) = best?;
        (distance <= params.max_distance && (second == u32::MAX || distance * 5 <= second * 4))
            .then_some(index)
    }
}

/// Returns `to - from` as a signed pixel offset.
fn delta(to: u16, from: u16) -> i16 {
    i16::try_from(i32::from(to) - i32::from(from)).unwrap_or(0)
}

/// Marks a keypoint of the last frame as matched.
fn claim(claimed: &mut [u64], index: usize) {
    if let Some(word) = claimed.get_mut(index / 64) {
        *word |= 1 << (index % 64);
    }
}

/// Returns `true` if a keypoint of the last frame is matched already.
fn is_claimed(claimed: &[u64], index: usize) -> bool {
    claimed
        .get(index / 64)
        .is_some_and(|word| word & (1 << (index % 64)) != 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::luma::Packed;

    /// Side of the test frames.
    const SIDE: usize = 96;

    /// Returns a textured frame, moved by `(dx, dy)` pixels.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "wrapping test coordinates, values below 250"
    )]
    fn frame(dx: usize, dy: usize) -> [u8; SIDE * SIDE] {
        core::array::from_fn(|i| {
            let x = (i % SIDE).wrapping_sub(dx) as u32;
            let y = (i / SIDE).wrapping_sub(dy) as u32;
            // Blobs on a coarse grid: corners at their edges.
            let blob = ((x / 9).wrapping_mul(7) ^ (y / 11).wrapping_mul(13)) % 5;
            (blob * 50) as u8
        })
    }

    /// Returns the keypoints `detect` finds in `image`, padded with defaults.
    fn keypoints(image: &impl Luma) -> (usize, [Keypoint; 64]) {
        let mut points = [Keypoint::default(); 64];
        let mut scratch = [Keypoint::default(); 64];
        let found = Tracker::new(&mut points, &mut scratch).detect(image, &Params::default());
        (found, scratch)
    }

    #[test]
    #[expect(
        clippy::large_stack_arrays,
        reason = "18 KB on a test thread's stack; the crate has no allocator"
    )]
    fn direct_and_per_pixel_reads_agree() {
        let gray = frame(3, 5);
        // The same brightness as YUYV: Y in every even byte, chroma in between.
        let mut yuyv = [0u8; SIDE * SIDE * 2];
        for (pair, &y) in yuyv.as_chunks_mut::<2>().0.iter_mut().zip(&gray) {
            *pair = [y, 128];
        }

        let direct = Packed::new(&gray, 96, 96, 1);
        let per_pixel = Packed::new(&yuyv, 96, 96, 2);
        assert!(
            direct.dense().is_some() && per_pixel.dense().is_none(),
            "two paths"
        );
        let (found, expected) = keypoints(&direct);
        assert!(found > 10, "corners found: {found}");
        assert_eq!(
            keypoints(&per_pixel),
            (found, expected),
            "same keypoints and descriptors"
        );
    }

    #[test]
    fn a_shifted_frame_yields_its_shift() {
        let mut points = [Keypoint::default(); 64];
        let mut scratch = [Keypoint::default(); 64];
        let mut tracker = Tracker::new(&mut points, &mut scratch);
        let params = Params::default();

        let first = frame(0, 0);
        let summary = tracker.update(&Packed::new(&first, 96, 96, 1), &params, |_| {});
        assert!(summary.detected > 5, "corners found: {summary:?}");
        assert_eq!(summary.matched, 0, "nothing to match yet");

        let second = frame(4, 2);
        let mut flows = [Flow::default(); 64];
        let mut count = 0;
        let summary = tracker.update(&Packed::new(&second, 96, 96, 1), &params, |flow| {
            flows[count] = flow;
            count += 1;
        });
        assert!(summary.matched > 3, "matches: {summary:?}");
        let agreeing = flows[..count]
            .iter()
            .filter(|f| (f.dx, f.dy) == (4, 2))
            .count();
        assert!(
            agreeing * 10 >= count * 8,
            "most moved by (4, 2): {:?}",
            &flows[..count]
        );
    }
}
