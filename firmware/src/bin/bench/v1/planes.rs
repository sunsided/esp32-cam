//! Per-pixel plane kernels of the VO front end (`vo-design.md` section 4.2) at 160 x 120:
//! the capture sinks, the band-pass with cell scores, the 2 x 2 pyramid step and the 3 x 3
//! census transform.
//!
//! Band-pass planes are stored as biased `u8`: `clamp(L - box8(L), -127, 127) + 128`, and
//! [`SATURATED`] for a saturated input pixel. The bias lets the SAD read plain bytes; an `i8`
//! plane needs one more `sext` per load on the LX6.

use core::ptr::read_volatile;

/// Width of level 0 in pixels.
pub const W: usize = 160;

/// Height of level 0 in pixels.
pub const H: usize = 120;

/// Band-pass value that marks a saturated input pixel.
pub const SATURATED: u8 = 0;

/// Width of the raw or Y8 QVGA input of the sinks in pixels.
const IN_W: usize = 2 * W;

/// Green plane from raw Bayer QVGA, plain indexing: `(G1 + G2 + 1) / 2` per 2 x 2 cell.
///
/// The greens are taken at (1, 0) and (0, 1) of each cell (GRBG or GBRG). The cost does not
/// depend on the order.
pub fn green_naive(raw: &[u8], out: &mut [u8]) {
    for y in 0..H {
        for x in 0..W {
            let g1 = u16::from(raw[2 * y * IN_W + 2 * x + 1]);
            let g2 = u16::from(raw[(2 * y + 1) * IN_W + 2 * x]);
            out[y * W + x] = byte((g1 + g2 + 1) >> 1);
        }
    }
}

/// Green plane as [`green_naive`], with 32-bit loads that carry two cells each (SWAR).
pub fn green_swar(raw: &[u32], out: &mut [u8]) {
    let words = IN_W / 4;
    for (pair, row) in raw.chunks_exact(2 * words).zip(out.chunks_exact_mut(W)) {
        let (top, bottom) = pair.split_at(words);
        for ((o, &t), &b) in row.chunks_exact_mut(2).zip(top).zip(bottom) {
            // Little endian: byte 1 and 3 of the top row, byte 0 and 2 of the bottom row.
            let sum = ((t >> 8) & 0x00FF_00FF) + (b & 0x00FF_00FF) + 0x0001_0001;
            let half = (sum >> 1) & 0x00FF_00FF;
            o[0] = low_byte(half);
            o[1] = low_byte(half >> 16);
        }
    }
}

/// 2 x 2 average of a Y8 QVGA plane, plain indexing.
pub fn avg_naive(y8: &[u8], out: &mut [u8]) {
    for y in 0..H {
        for x in 0..W {
            let top = 2 * y * IN_W + 2 * x;
            let bottom = top + IN_W;
            let sum = u16::from(y8[top])
                + u16::from(y8[top + 1])
                + u16::from(y8[bottom])
                + u16::from(y8[bottom + 1]);
            out[y * W + x] = byte((sum + 2) >> 2);
        }
    }
}

/// 2 x 2 average as [`avg_naive`], with 32-bit loads (SWAR).
pub fn avg_swar(y8: &[u32], out: &mut [u8]) {
    let words = IN_W / 4;
    for (pair, row) in y8.chunks_exact(2 * words).zip(out.chunks_exact_mut(W)) {
        let (top, bottom) = pair.split_at(words);
        for ((o, &t), &b) in row.chunks_exact_mut(2).zip(top).zip(bottom) {
            let sum = (t & 0x00FF_00FF)
                + ((t >> 8) & 0x00FF_00FF)
                + (b & 0x00FF_00FF)
                + ((b >> 8) & 0x00FF_00FF)
                + 0x0002_0002;
            let quarter = (sum >> 2) & 0x00FF_00FF;
            o[0] = low_byte(quarter);
            o[1] = low_byte(quarter >> 16);
        }
    }
}

/// The real core-0 sink: 2 x 2 average of Y8 straight from I2S DMA words (one camera byte
/// per word, in bits 23:16), with volatile loads as in `camera.rs`.
///
/// `words` holds two QVGA rows; every output row reads the same two rows. The cost per
/// output pixel is the same as with a moving ring.
pub fn avg_dma_words(words: &[u32], out: &mut [u8]) {
    let (top, bottom) = words.split_at(IN_W);
    for row in out.chunks_exact_mut(W) {
        for (x, o) in row.iter_mut().enumerate() {
            let sum = dma_byte(top, 2 * x)
                + dma_byte(top, 2 * x + 1)
                + dma_byte(bottom, 2 * x)
                + dma_byte(bottom, 2 * x + 1);
            *o = byte((sum + 2) >> 2);
        }
    }
}

/// Green plane straight from I2S DMA words of raw Bayer, as [`avg_dma_words`]: reads 2 of
/// the 4 words of each cell.
pub fn green_dma_words(words: &[u32], out: &mut [u8]) {
    let (top, bottom) = words.split_at(IN_W);
    for row in out.chunks_exact_mut(W) {
        for (x, o) in row.iter_mut().enumerate() {
            let sum = dma_byte(top, 2 * x + 1) + dma_byte(bottom, 2 * x);
            *o = byte((sum + 1) >> 1);
        }
    }
}

/// Reads camera byte `i` of a DMA word slice with a volatile load.
fn dma_byte(words: &[u32], i: usize) -> u16 {
    let word: &u32 = &words[i];
    // SAFETY: `word` is a valid reference; the load is volatile as for DMA memory.
    let value = unsafe { read_volatile(word) };
    u16::from(low_byte(value >> 16))
}

/// Band-pass `B = clamp(L - box8(L), -127, 127) + 128` of a `w` x `h` plane with running
/// column sums, plain indexing. Adds `|B - 128|` of every pixel to its 8 x 8 cell in `cells`
/// (row-major, `w / 8` cells per row). Rows and columns outside the plane repeat the edge.
///
/// `w` is a multiple of 8 and at most [`W`].
pub fn bandpass_naive(l: &[u8], w: usize, h: usize, out: &mut [u8], cells: &mut [u32]) {
    let mut colsum = [0_u16; W + 8];
    init_colsum(l, w, h, &mut colsum);
    let cell_columns = w / 8;
    for y in 0..h {
        if y > 0 {
            slide_colsum(l, w, h, y, &mut colsum);
        }

        pad_colsum(w, &mut colsum);
        let mut sum: i32 = colsum[..8].iter().map(|&c| i32::from(c)).sum();
        for x in 0..w {
            let luma = l[y * w + x];
            let value = (i32::from(luma) - (sum >> 6)).clamp(-127, 127);
            out[y * w + x] = if luma == 255 {
                SATURATED
            } else {
                low_byte_i32(value + 128)
            };
            cells[(y / 8) * cell_columns + x / 8] += value.unsigned_abs();
            sum += i32::from(colsum[x + 8]) - i32::from(colsum[x]);
        }
    }
}

/// Band-pass as [`bandpass_naive`], one 8-pixel cell at a time with iterators: no bounds
/// checks in the pixel loop, and the cell score stays in a register.
pub fn bandpass_cells(l: &[u8], w: usize, h: usize, out: &mut [u8], cells: &mut [u32]) {
    let mut colsum = [0_u16; W + 8];
    init_colsum(l, w, h, &mut colsum);
    let cell_columns = w / 8;
    let rows = l.chunks_exact(w).zip(out.chunks_exact_mut(w));
    for (y, (row, out_row)) in rows.take(h).enumerate() {
        if y > 0 {
            slide_colsum(l, w, h, y, &mut colsum);
        }

        pad_colsum(w, &mut colsum);
        let cell_row = &mut cells[(y / 8) * cell_columns..][..cell_columns];
        bandpass_row(row, out_row, &colsum[..w + 8], cell_row);
    }
}

/// One row of [`bandpass_cells`].
fn bandpass_row(row: &[u8], out: &mut [u8], colsum: &[u16], cells: &mut [u32]) {
    let mut sum: i32 = colsum[..8].iter().map(|&c| i32::from(c)).sum();
    let mut entering = colsum[8..].iter();
    let mut leaving = colsum.iter();
    for ((pixels, outs), cell) in row.chunks_exact(8).zip(out.chunks_exact_mut(8)).zip(cells) {
        let mut score = 0;
        for (&luma, o) in pixels.iter().zip(outs) {
            let value = (i32::from(luma) - (sum >> 6)).clamp(-127, 127);
            *o = if luma == 255 {
                SATURATED
            } else {
                low_byte_i32(value + 128)
            };
            score += value.unsigned_abs();
            let (Some(&add), Some(&sub)) = (entering.next(), leaving.next()) else {
                break;
            };
            sum += i32::from(add) - i32::from(sub);
        }

        *cell += score;
    }
}

/// Sums rows -4 to 3 (edge repeated) into `colsum[4..4 + w]`.
fn init_colsum(l: &[u8], w: usize, h: usize, colsum: &mut [u16]) {
    colsum.fill(0);
    for r in -4..4 {
        let row = clamped_row(l, w, h, r);
        for (c, &p) in colsum[4..4 + w].iter_mut().zip(row) {
            *c += u16::from(p);
        }
    }
}

/// Moves the column-sum window from rows `y - 5 ..= y + 2` to `y - 4 ..= y + 3`.
fn slide_colsum(l: &[u8], w: usize, h: usize, y: usize, colsum: &mut [u16]) {
    let y = isize::try_from(y).expect("y < 120 fits isize");
    let add = clamped_row(l, w, h, y + 3);
    let sub = clamped_row(l, w, h, y - 5);
    for ((c, &a), &s) in colsum[4..4 + w].iter_mut().zip(add).zip(sub) {
        *c = *c + u16::from(a) - u16::from(s);
    }
}

/// Repeats the edge column sums into the four pad entries on each side.
fn pad_colsum(w: usize, colsum: &mut [u16]) {
    let (first, last) = (colsum[4], colsum[3 + w]);
    colsum[..4].fill(first);
    colsum[4 + w..8 + w].fill(last);
}

/// Returns row `r` of a `w` x `h` plane, with `r` clamped to the plane.
fn clamped_row(l: &[u8], w: usize, h: usize, r: isize) -> &[u8] {
    let r = r.clamp(0, isize::try_from(h - 1).expect("h fits isize")).unsigned_abs();
    &l[r * w..][..w]
}

/// 2 x 2 box average of a `w` x `h` plane into a `w / 2` x `h / 2` plane: one pyramid step.
pub fn down2(src: &[u8], w: usize, out: &mut [u8]) {
    let half = w / 2;
    for (pair, row) in src.chunks_exact(2 * w).zip(out.chunks_exact_mut(half)) {
        let (top, bottom) = pair.split_at(w);
        for ((o, t), b) in row.iter_mut().zip(top.chunks_exact(2)).zip(bottom.chunks_exact(2)) {
            let sum = u16::from(t[0]) + u16::from(t[1]) + u16::from(b[0]) + u16::from(b[1]);
            *o = byte((sum + 2) >> 2);
        }
    }
}

/// 3 x 3 census of level 0: bit `k` is set when neighbour `k` is darker than the centre.
/// The one-pixel border stays 0.
pub fn census3(l: &[u8], out: &mut [u8]) {
    for y in 1..H - 1 {
        let (above, row, below) = (&l[(y - 1) * W..][..W], &l[y * W..][..W], &l[(y + 1) * W..][..W]);
        let out_row = &mut out[y * W..][..W];
        let windows = above.windows(3).zip(row.windows(3)).zip(below.windows(3));
        for (o, ((a, m), b)) in out_row[1..W - 1].iter_mut().zip(windows) {
            let c = m[1];
            *o = u8::from(a[0] < c)
                | u8::from(a[1] < c) << 1
                | u8::from(a[2] < c) << 2
                | u8::from(m[0] < c) << 3
                | u8::from(m[2] < c) << 4
                | u8::from(b[0] < c) << 5
                | u8::from(b[1] < c) << 6
                | u8::from(b[2] < c) << 7;
        }
    }
}

/// Returns the low byte of a value below 256.
#[expect(clippy::cast_possible_truncation, reason = "callers pass sums divided below 256")]
const fn byte(value: u16) -> u8 {
    value as u8
}

/// Returns the low 8 bits of `value`.
#[expect(clippy::cast_possible_truncation, reason = "the truncation is the extraction")]
const fn low_byte(value: u32) -> u8 {
    value as u8
}

/// Returns `value`, which lies in 1 to 255, as a byte.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "callers pass clamp(v, -127, 127) + 128, in 1 to 255"
)]
const fn low_byte_i32(value: i32) -> u8 {
    value as u8
}
