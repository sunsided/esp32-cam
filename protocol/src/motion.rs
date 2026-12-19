//! Motion regions found in a JPEG image, and their wire format.
//!
//! The firmware runs a block-wise motion detector over each JPEG image. Every changed 8×8
//! block of the brightness component goes into [`Regions`], which merges it with a region
//! no more than [`GAP`] blocks away. [`Regions::consolidate`] then merges regions that grew
//! into each other, so every motion shows up as one box, not as one per block.

/// Blocks of empty space that still join two changed blocks into one region. 1 joins blocks
/// that touch, diagonals included.
pub const GAP: u8 = 1;

/// The most regions one report holds. More motion merges into the nearest region.
pub const MAX_REGIONS: usize = 16;

/// A rectangle of 8×8 blocks. All sides are inclusive.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct Region {
    /// First column.
    pub left: u8,
    /// First row.
    pub top: u8,
    /// Last column, not below `left`.
    pub right: u8,
    /// Last row, not below `top`.
    pub bottom: u8,
}

impl Region {
    /// A region of one block.
    #[must_use]
    pub const fn block(x: u8, y: u8) -> Self {
        Self {
            left: x,
            top: y,
            right: x,
            bottom: y,
        }
    }

    /// Returns the number of empty blocks between the two regions along the axis where they
    /// are farther apart; 0 if they touch or overlap.
    #[must_use]
    pub const fn distance(&self, other: &Self) -> u8 {
        let dx = gap(self.left, self.right, other.left, other.right);
        let dy = gap(self.top, self.bottom, other.top, other.bottom);
        if dx > dy { dx } else { dy }
    }

    /// Returns the number of blocks the region covers.
    #[must_use]
    pub fn area(&self) -> u16 {
        let width = u16::from(self.right - self.left) + 1;
        let height = u16::from(self.bottom - self.top) + 1;
        width * height
    }

    /// Returns the smallest region that covers both.
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        Self {
            left: self.left.min(other.left),
            top: self.top.min(other.top),
            right: self.right.max(other.right),
            bottom: self.bottom.max(other.bottom),
        }
    }
}

/// Returns the empty cells between the intervals `a0..=a1` and `b0..=b1`.
const fn gap(a0: u8, a1: u8, b0: u8, b1: u8) -> u8 {
    if a1 < b0 {
        b0 - a1 - 1
    } else if b1 < a0 {
        a0 - b1 - 1
    } else {
        0
    }
}

/// Up to [`MAX_REGIONS`] regions, no two of them within [`GAP`] blocks of each other after
/// [`consolidate`](Self::consolidate).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct Regions {
    /// The regions; only the first `len` are valid.
    items: [Region; MAX_REGIONS],
    /// Number of valid regions.
    len: usize,
}

impl Regions {
    /// Returns the regions.
    #[must_use]
    pub fn as_slice(&self) -> &[Region] {
        self.items.get(..self.len).unwrap_or(&[])
    }

    /// Adds a changed block: grows the first region within [`GAP`], or starts a new one. With
    /// every slot taken, the nearest region grows instead.
    pub fn add_block(&mut self, x: u8, y: u8) {
        self.add(Region::block(x, y));
    }

    /// Adds a region the same way as [`add_block`](Self::add_block).
    fn add(&mut self, region: Region) {
        let nearest = (0..self.len).min_by_key(|&i| self.items[i].distance(&region));
        match nearest {
            Some(i) if self.items[i].distance(&region) <= GAP || self.len == MAX_REGIONS => {
                self.items[i] = self.items[i].union(&region);
            }
            _ => {
                self.items[self.len] = region;
                self.len += 1;
            }
        }
    }

    /// Merges regions that grew to within [`GAP`] of each other, until none are.
    pub fn consolidate(&mut self) {
        let mut merged = true;
        while merged {
            merged = false;
            let old = *self;
            self.len = 0;
            for region in old.as_slice() {
                let before = self.len;
                self.add(*region);
                merged |= self.len == before;
            }
        }
    }
}

/// Returns the regions of `current` that cover at least `min_area` blocks and, if
/// `previous` is given, overlap one of its regions: motion seen in two images in a row.
///
/// Small regions are mostly sensor noise. Motion that persists for one image only is
/// mostly noise too, or something that passed quickly.
pub fn filter<'a>(
    current: &'a [Region],
    min_area: u16,
    previous: Option<&'a [Region]>,
) -> impl Iterator<Item = &'a Region> {
    current.iter().filter(move |region| {
        region.area() >= min_area
            && previous.is_none_or(|previous| previous.iter().any(|p| p.distance(region) == 0))
    })
}

/// What the detector found in one JPEG image. [`Kind::Motion`](crate::Kind::Motion) carries
/// it right after the image.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct Report {
    /// Blocks per row of the brightness component.
    pub columns: u16,
    /// Rows of blocks of the brightness component.
    pub rows: u16,
    /// Number of blocks that changed.
    pub changed: u16,
    /// Change of the mean brightness since the last image, in grey levels.
    pub brightness_shift: i16,
    /// Time the analysis took, in microseconds.
    pub analysis_us: u32,
    /// Whether the detector had a reference to compare with. `false` for the first image and
    /// after a change of size.
    pub has_reference: bool,
    /// The merged regions of the changed blocks.
    pub regions: Regions,
}

impl Report {
    /// Bytes on the wire before the regions.
    const HEAD: usize = 14;

    /// The longest encoding, in bytes.
    pub const MAX_LEN: usize = Self::HEAD + 4 * MAX_REGIONS;

    /// Writes the report to `out` and returns the bytes used: columns, rows, changed and
    /// brightness shift as little-endian 16-bit values, the analysis time as a little-endian
    /// 32-bit value, the reference flag, the region count,
    /// then left, top, right and bottom of each region.
    #[must_use]
    pub fn encode(&self, out: &mut [u8; Self::MAX_LEN]) -> usize {
        let regions = self.regions.as_slice();
        let head = [
            self.columns.to_le_bytes(),
            self.rows.to_le_bytes(),
            self.changed.to_le_bytes(),
            self.brightness_shift.to_le_bytes(),
        ];
        for (slot, bytes) in out.as_chunks_mut::<2>().0.iter_mut().zip(head) {
            *slot = bytes;
        }

        out[8..12].copy_from_slice(&self.analysis_us.to_le_bytes());
        out[12] = u8::from(self.has_reference);
        // At most MAX_REGIONS, which fits a byte.
        out[13] = u8::try_from(regions.len()).unwrap_or(u8::MAX);
        for (slot, r) in out[Self::HEAD..]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(regions)
        {
            *slot = [r.left, r.top, r.right, r.bottom];
        }

        Self::HEAD + 4 * regions.len()
    }

    /// Reads a report, or returns `None` if the length does not match the region count.
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let (head, rest) = bytes.split_at_checked(Self::HEAD)?;
        let word = |i: usize| [head[i], head[i + 1]];
        let count = usize::from(head[13]);
        if count > MAX_REGIONS || rest.len() != 4 * count {
            return None;
        }

        let mut regions = Regions::default();
        for (slot, r) in regions.items.iter_mut().zip(rest.as_chunks::<4>().0) {
            let [left, top, right, bottom] = *r;
            *slot = Region {
                left,
                top,
                right,
                bottom,
            };
        }
        regions.len = count;

        Some(Self {
            columns: u16::from_le_bytes(word(0)),
            rows: u16::from_le_bytes(word(2)),
            changed: u16::from_le_bytes(word(4)),
            brightness_shift: i16::from_le_bytes(word(6)),
            analysis_us: u32::from_le_bytes([head[8], head[9], head[10], head[11]]),
            has_reference: head[12] != 0,
            regions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns the regions after adding `blocks` and consolidating.
    fn regions(blocks: &[(u8, u8)]) -> Regions {
        let mut regions = Regions::default();
        for &(x, y) in blocks {
            regions.add_block(x, y);
        }

        regions.consolidate();
        regions
    }

    #[test]
    fn touching_blocks_form_one_region() {
        let found = regions(&[(2, 2), (3, 3), (4, 2), (10, 10)]);
        assert_eq!(
            found.as_slice(),
            [
                Region {
                    left: 2,
                    top: 2,
                    right: 4,
                    bottom: 3
                },
                Region::block(10, 10)
            ],
            "diagonal neighbours join, a distant block stays apart"
        );
    }

    #[test]
    fn regions_that_grow_together_merge() {
        // Two regions start apart, then a block between them bridges the gap.
        let found = regions(&[(0, 0), (4, 0), (2, 0)]);
        assert_eq!(
            found.as_slice(),
            [Region {
                left: 0,
                top: 0,
                right: 4,
                bottom: 0
            }],
            "one region"
        );
    }

    #[test]
    fn a_full_list_grows_the_nearest_region() {
        let blocks: [(u8, u8); MAX_REGIONS + 1] =
            core::array::from_fn(|i| (u8::try_from(i * 3).unwrap(), 0));
        let found = regions(&blocks);
        assert_eq!(found.as_slice().len(), MAX_REGIONS, "capped");
        assert_eq!(
            found.as_slice()[MAX_REGIONS - 1].right,
            u8::try_from(MAX_REGIONS * 3).unwrap(),
            "last block joined"
        );
    }

    #[test]
    fn filter_drops_small_and_fleeting_regions() {
        let current = [
            Region::block(0, 0),
            Region {
                left: 5,
                top: 5,
                right: 6,
                bottom: 6,
            },
            Region {
                left: 20,
                top: 0,
                right: 21,
                bottom: 1,
            },
        ];
        let previous = [Region::block(6, 6)];
        assert!(
            filter(&current, 2, None).eq(&current[1..]),
            "the single block is too small"
        );
        assert!(
            filter(&current, 2, Some(&previous)).eq(&current[1..2]),
            "only the region over the previous one stays"
        );
    }

    #[test]
    fn report_round_trips() {
        let report = Report {
            columns: 80,
            rows: 60,
            changed: 7,
            brightness_shift: -3,
            analysis_us: 97_000,
            has_reference: true,
            regions: regions(&[(1, 1), (20, 30)]),
        };
        let mut wire = [0; Report::MAX_LEN];
        let len = report.encode(&mut wire);
        assert_eq!(len, 22, "head and two regions");
        assert_eq!(Report::decode(&wire[..len]), Some(report), "same report");
        assert_eq!(Report::decode(&wire[..len - 1]), None, "truncated");
    }
}
