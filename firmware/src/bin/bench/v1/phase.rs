//! 32 x 32 phase correlation in `f32` (`vo-design.md` section 5, comparator for the
//! recovery prior): Hann window, 2-D FFT of both patches, normalized cross-power spectrum,
//! inverse 2-D FFT, peak search.
//!
//! Two variants: [`correlate_naive`] runs three 2-D FFTs. [`correlate_packed`] puts both real
//! patches into one complex FFT (`a + i b`) and separates the spectra, so it runs two.

use super::estimation::rsqrt;

/// Side of the correlation window.
pub const N: usize = 32;

/// Elements of one window.
pub const AREA: usize = N * N;

/// One complex plane: real and imaginary parts, row by row.
#[derive(Clone, Copy)]
pub struct Complex {
    /// Real parts.
    pub re: [f32; AREA],
    /// Imaginary parts.
    pub im: [f32; AREA],
}

/// `cos(2πk/N)` for `k < N / 2`.
static COS: [f32; N / 2] = twiddles(0.0);

/// `sin(2πk/N)` for `k < N / 2`.
static SIN: [f32; N / 2] = twiddles(1.0);

/// The 1-D Hann window.
static HANN: [f32; N] = hann();

/// Bit-reversed index of `k < N`.
static BITREV: [u8; N] = bitrev();

/// Returns `cos` (`phase` 0) or `sin` (`phase` 1) of `2πk/N` for each `k < N / 2`.
const fn twiddles(phase: f32) -> [f32; N / 2] {
    let mut table = [0.0; N / 2];
    let mut k = 0;
    while k < N / 2 {
        let angle = 2.0 * core::f32::consts::PI * index_f32(k) / index_f32(N);
        table[k] = cos_taylor(angle - phase * core::f32::consts::FRAC_PI_2);
        k += 1;
    }

    table
}

/// Returns `0.5 - 0.5 cos(2πk/N)` for each `k < N`.
const fn hann() -> [f32; N] {
    let mut table = [0.0; N];
    let mut k = 0;
    while k < N {
        let angle = 2.0 * core::f32::consts::PI * index_f32(k) / index_f32(N);
        table[k] = 0.5 - 0.5 * cos_taylor(angle);
        k += 1;
    }

    table
}

/// `cos(x)` for `-π <= x <= 2π`, by reduction to `[-π, π]` and a 14-term Taylor series.
const fn cos_taylor(x: f32) -> f32 {
    let x = if x > core::f32::consts::PI {
        x - 2.0 * core::f32::consts::PI
    } else {
        x
    };
    let mut sum = 0.0;
    let mut term = 1.0;
    let mut n = 0;
    while n < 14 {
        sum += term;
        term *= -x * x / (index_f32(2 * n + 1) * index_f32(2 * n + 2));
        n += 1;
    }

    sum
}

/// Builds [`BITREV`].
const fn bitrev() -> [u8; N] {
    let mut table = [0; N];
    let mut k = 0;
    while k < N {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "k < 32, so the reversed 5 bits fit a byte"
        )]
        {
            table[k] = ((k as u8).reverse_bits()) >> 3;
        }
        k += 1;
    }

    table
}

/// Converts a small index to `f32`.
#[expect(clippy::cast_precision_loss, reason = "callers pass values below 64, exact in f32")]
const fn index_f32(k: usize) -> f32 {
    k as f32
}

/// In-place radix-2 FFT of length [`N`]. `sign` is -1 for the forward and +1 for the
/// inverse transform (unscaled).
fn fft(re: &mut [f32; N], im: &mut [f32; N], sign: f32) {
    for (k, &j) in BITREV.iter().enumerate() {
        let j = usize::from(j);
        if j > k {
            re.swap(k, j);
            im.swap(k, j);
        }
    }

    let mut len = 2;
    while len <= N {
        let half = len / 2;
        let step = N / len;
        for start in (0..N).step_by(len) {
            for k in 0..half {
                let (wr, wi) = (COS[k * step], sign * SIN[k * step]);
                let (a, b) = (start + k, start + k + half);
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                (re[b], im[b]) = (re[a] - tr, im[a] - ti);
                re[a] += tr;
                im[a] += ti;
            }
        }

        len *= 2;
    }
}

/// In-place 2-D FFT: rows, then columns through a copy.
fn fft2(plane: &mut Complex, sign: f32) {
    for (re, im) in plane.re.chunks_exact_mut(N).zip(plane.im.chunks_exact_mut(N)) {
        let re: &mut [f32; N] = re.try_into().expect("chunks are N long");
        let im: &mut [f32; N] = im.try_into().expect("chunks are N long");
        fft(re, im, sign);
    }

    let (mut re, mut im) = ([0.0; N], [0.0; N]);
    for column in 0..N {
        for row in 0..N {
            re[row] = plane.re[row * N + column];
            im[row] = plane.im[row * N + column];
        }

        fft(&mut re, &mut im, sign);
        for row in 0..N {
            plane.re[row * N + column] = re[row];
            plane.im[row * N + column] = im[row];
        }
    }
}

/// Writes a Hann-windowed `u8` patch (row-major, [`N`] x [`N`]) into `out`.
fn windowed(patch: &[u8], out: &mut [f32; AREA]) {
    for (row, (src, dst)) in patch.chunks_exact(N).zip(out.chunks_exact_mut(N)).enumerate() {
        for (column, (&p, o)) in src.iter().zip(dst).enumerate() {
            *o = f32::from(p) * HANN[row] * HANN[column];
        }
    }
}

/// Normalizes `x · conj(y)` to unit magnitude.
fn cross_power(xr: f32, xi: f32, yr: f32, yi: f32) -> (f32, f32) {
    let re = xr * yr + xi * yi;
    let im = xi * yr - xr * yi;
    let norm = rsqrt(re * re + im * im + 1e-6);
    (re * norm, im * norm)
}

/// Returns the index of the largest real part.
fn peak(plane: &Complex) -> usize {
    let mut best = 0;
    for (i, &v) in plane.re.iter().enumerate() {
        if v > plane.re[best] {
            best = i;
        }
    }

    best
}

/// Phase correlation with three 2-D FFTs. Returns the peak index: `dy * N + dx`, modulo
/// [`N`], of `b` relative to `a`.
pub fn correlate_naive(a: &[u8], b: &[u8], x: &mut Complex, y: &mut Complex) -> usize {
    windowed(a, &mut x.re);
    x.im.fill(0.0);
    windowed(b, &mut y.re);
    y.im.fill(0.0);
    fft2(x, -1.0);
    fft2(y, -1.0);
    for k in 0..AREA {
        let (re, im) = cross_power(y.re[k], y.im[k], x.re[k], x.im[k]);
        (x.re[k], x.im[k]) = (re, im);
    }

    fft2(x, 1.0);
    peak(x)
}

/// Phase correlation with two 2-D FFTs: `z = a + i b` in one transform, then
/// `A_k = (Z_k + conj Z_-k) / 2` and `B_k = (Z_k - conj Z_-k) / 2i`. Same result as
/// [`correlate_naive`].
pub fn correlate_packed(a: &[u8], b: &[u8], z: &mut Complex, out: &mut Complex) -> usize {
    windowed(a, &mut z.re);
    windowed(b, &mut z.im);
    fft2(z, -1.0);
    for row in 0..N {
        for column in 0..N {
            let k = row * N + column;
            let m = ((N - row) % N) * N + (N - column) % N;
            let (zr, zi, mr, mi) = (z.re[k], z.im[k], z.re[m], -z.im[m]);
            let (ar, ai) = (0.5 * (zr + mr), 0.5 * (zi + mi));
            let (br, bi) = (0.5 * (zi - mi), -0.5 * (zr - mr));
            let (re, im) = cross_power(br, bi, ar, ai);
            (out.re[k], out.im[k]) = (re, im);
        }
    }

    fft2(out, 1.0);
    peak(out)
}
