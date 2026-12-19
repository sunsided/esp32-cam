//! Optical flow of one uncompressed frame, and its wire format.
//!
//! Each [`Vector`] carries a track ID that the firmware keeps across frames, so the host can
//! chain the matches of many frames into tracks.

/// The most vectors one report holds. The firmware sends the first ones it found.
pub const MAX_VECTORS: usize = 128;

/// One tracked keypoint: where it is and how far it moved since the frame before.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct Vector {
    /// Track ID, shared with the same keypoint in earlier reports. Wraps after 65535.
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

/// What the tracker found in one frame. [`Kind::Flow`](crate::Kind::Flow) carries it right
/// after the frame.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Report {
    /// Keypoints found in the frame.
    pub detected: u16,
    /// Of those, the ones matched with the frame before; can exceed the vectors sent.
    pub matched: u16,
    /// Time detection and matching took, in microseconds.
    pub flow_us: u32,
    /// The matches; only the first `len` are valid.
    vectors: [Vector; MAX_VECTORS],
    /// Number of valid vectors.
    len: usize,
}

impl Default for Report {
    fn default() -> Self {
        Self {
            detected: 0,
            matched: 0,
            flow_us: 0,
            vectors: [Vector::default(); MAX_VECTORS],
            len: 0,
        }
    }
}

impl Report {
    /// Bytes on the wire before the vectors.
    const HEAD: usize = 9;

    /// Bytes per vector on the wire.
    const VECTOR: usize = 10;

    /// The longest encoding, in bytes.
    pub const MAX_LEN: usize = Self::HEAD + Self::VECTOR * MAX_VECTORS;

    /// Returns the vectors.
    #[must_use]
    pub fn vectors(&self) -> &[Vector] {
        self.vectors.get(..self.len).unwrap_or(&[])
    }

    /// Adds a vector; returns `false` if the report is full.
    pub fn push(&mut self, vector: Vector) -> bool {
        let Some(slot) = self.vectors.get_mut(self.len) else {
            return false;
        };

        *slot = vector;
        self.len += 1;
        true
    }

    /// Writes the report to `out` and returns the bytes used: detected and matched as
    /// little-endian 16-bit values, the time as a little-endian 32-bit value, the vector
    /// count, then id, x, y, dx and dy of each vector as little-endian 16-bit values.
    #[must_use]
    pub fn encode(&self, out: &mut [u8; Self::MAX_LEN]) -> usize {
        out[0..2].copy_from_slice(&self.detected.to_le_bytes());
        out[2..4].copy_from_slice(&self.matched.to_le_bytes());
        out[4..8].copy_from_slice(&self.flow_us.to_le_bytes());
        // At most MAX_VECTORS, which fits a byte.
        out[8] = u8::try_from(self.len).unwrap_or(u8::MAX);
        for (slot, v) in out[Self::HEAD..]
            .as_chunks_mut::<{ Self::VECTOR }>()
            .0
            .iter_mut()
            .zip(self.vectors())
        {
            let [id, x, y, dx, dy] = [
                v.id.to_le_bytes(),
                v.x.to_le_bytes(),
                v.y.to_le_bytes(),
                v.dx.to_le_bytes(),
                v.dy.to_le_bytes(),
            ];
            *slot = [
                id[0], id[1], x[0], x[1], y[0], y[1], dx[0], dx[1], dy[0], dy[1],
            ];
        }

        Self::HEAD + Self::VECTOR * self.len
    }

    /// Reads a report, or returns `None` if the length does not match the vector count.
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let (head, rest) = bytes.split_at_checked(Self::HEAD)?;
        let count = usize::from(head[8]);
        if count > MAX_VECTORS || rest.len() != Self::VECTOR * count {
            return None;
        }

        let mut report = Self {
            detected: u16::from_le_bytes([head[0], head[1]]),
            matched: u16::from_le_bytes([head[2], head[3]]),
            flow_us: u32::from_le_bytes([head[4], head[5], head[6], head[7]]),
            ..Self::default()
        };
        for v in rest.as_chunks::<{ Self::VECTOR }>().0 {
            report.push(Vector {
                id: u16::from_le_bytes([v[0], v[1]]),
                x: u16::from_le_bytes([v[2], v[3]]),
                y: u16::from_le_bytes([v[4], v[5]]),
                dx: i16::from_le_bytes([v[6], v[7]]),
                dy: i16::from_le_bytes([v[8], v[9]]),
            });
        }

        Some(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_round_trips() {
        let mut report = Report {
            detected: 40,
            matched: 2,
            flow_us: 12_000,
            ..Report::default()
        };
        report.push(Vector {
            id: 7,
            x: 100,
            y: 50,
            dx: -3,
            dy: 2,
        });
        report.push(Vector {
            id: 9,
            x: 10,
            y: 5,
            dx: 30,
            dy: -31,
        });
        let mut wire = [0; Report::MAX_LEN];
        let len = report.encode(&mut wire);
        assert_eq!(len, 29, "head and two vectors");
        assert_eq!(Report::decode(&wire[..len]), Some(report), "same report");
        assert_eq!(Report::decode(&wire[..len - 1]), None, "truncated");
    }
}
