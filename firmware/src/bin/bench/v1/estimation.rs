//! Core-1 estimation kernels of `vo-design.md` section 4.3: one pooled Lucas-Kanade step over
//! all patches (step 5) and one 2-point RANSAC hypothesis with scoring (step 4).
//!
//! The motion model of the LK step is a small-angle SE(2) in pixels: the patch with centre
//! `(xc, yc)` (relative to the image centre) moves by `(tx - θ yc, ty + θ xc)`. That is the
//! 2 x 3 matrix `M_i` of the design. The pixel loop is fixed point; the per-patch sums and
//! the 3 x 3 solve are `f32`.

use super::planes::{H, W};

/// Patches in the pooled step.
pub const PATCHES: usize = 64;

/// One keyframe patch with what the refinement precomputes at keyframe creation.
#[derive(Clone, Copy)]
pub struct Patch {
    /// The 8 x 8 band-pass template, row by row.
    pub t: [u8; 64],
    /// Horizontal central difference of the template, `B(x + 1) - B(x - 1)`.
    pub gx: [i16; 64],
    /// Vertical central difference of the template.
    pub gy: [i16; 64],
    /// Template top-left in the keyframe, in pixels.
    pub x: f32,
    /// Template top-left in the keyframe, in pixels.
    pub y: f32,
    /// Patch centre relative to the image centre, in pixels.
    pub xc: f32,
    /// Patch centre relative to the image centre, in pixels.
    pub yc: f32,
    /// `Σ gx²`, `Σ gx gy`, `Σ gy²` of the template.
    pub h: [i32; 3],
}

impl Patch {
    /// An all-zero patch, to fill static memory.
    pub const EMPTY: Self = Self {
        t: [0; 64],
        gx: [0; 64],
        gy: [0; 64],
        x: 0.0,
        y: 0.0,
        xc: 0.0,
        yc: 0.0,
        h: [0; 3],
    };

    /// Builds the patch with top-left `(x, y)` from a keyframe band-pass plane. The patch and
    /// a one-pixel border must lie inside the plane.
    pub fn new(plane: &[u8], x: usize, y: usize) -> Self {
        let mut patch = Self::EMPTY;
        let mut h = [0_i32; 3];
        for r in 0..8 {
            for c in 0..8 {
                let at = (y + r) * W + x + c;
                let gx = i16::from(plane[at + 1]) - i16::from(plane[at - 1]);
                let gy = i16::from(plane[at + W]) - i16::from(plane[at - W]);
                let k = r * 8 + c;
                (patch.t[k], patch.gx[k], patch.gy[k]) = (plane[at], gx, gy);
                h[0] += i32::from(gx) * i32::from(gx);
                h[1] += i32::from(gx) * i32::from(gy);
                h[2] += i32::from(gy) * i32::from(gy);
            }
        }

        patch.x = small_f32(x);
        patch.y = small_f32(y);
        patch.xc = small_f32(x) + 3.5 - small_f32(W) / 2.0;
        patch.yc = small_f32(y) + 3.5 - small_f32(H) / 2.0;
        patch.h = h;
        patch
    }
}

/// The motion `(tx, ty, θ)` in pixels and radians.
pub type Motion = [f32; 3];

/// One Gauss-Newton step of the pooled refinement over `patches` against the current
/// band-pass plane. Returns the updated motion and the sum of the patch residuals.
///
/// Per pixel: bilinear sample with weights that are constant over the patch, residual,
/// two products into `b_i`, one square into the residual. Per patch: `M_iᵀ H_i M_i` and
/// `M_iᵀ b_i` into the 3 x 3 system.
pub fn lk_step(patches: &[Patch], plane: &[u8], motion: Motion) -> (Motion, u32) {
    let mut normal = [0.0_f32; 6];
    let mut rhs = [0.0_f32; 3];
    let mut residual = 0_u32;
    for patch in patches {
        let shift = [
            motion[0] - motion[2] * patch.yc,
            motion[1] + motion[2] * patch.xc,
        ];
        let Some((b, ss)) = patch_sums(patch, plane, shift) else {
            continue;
        };

        residual = residual.saturating_add(ss);
        accumulate(patch, b, &mut normal, &mut rhs);
    }

    let delta = solve(&normal, &rhs);
    let next = [motion[0] - delta[0], motion[1] - delta[1], motion[2] - delta[2]];
    (next, residual)
}

/// The pixel loop of one patch at a sub-pixel shift. Returns `Σ g r` (in pixels times
/// gradient units) and `Σ (r / 16)²`, or `None` if the patch leaves the plane.
fn patch_sums(patch: &Patch, plane: &[u8], shift: [f32; 2]) -> Option<([f32; 2], u32)> {
    let fx = q8(patch.x + shift[0])?;
    let fy = q8(patch.y + shift[1])?;
    let (ix, iy) = (usize::try_from(fx >> 8).ok()?, usize::try_from(fy >> 8).ok()?);
    if ix + 9 > W || iy + 9 > H {
        return None;
    }

    let (ax, ay) = (fx & 255, fy & 255);
    let weights = [(256 - ax) * (256 - ay), ax * (256 - ay), (256 - ax) * ay, ax * ay];
    let (mut bx, mut by, mut ss) = (0_i32, 0_i32, 0_u32);
    for r in 0..8 {
        let top = &plane[(iy + r) * W + ix..][..9];
        let bottom = &plane[(iy + r + 1) * W + ix..][..9];
        let k = r * 8;
        let rows = patch.t[k..k + 8].iter().zip(&patch.gx[k..k + 8]).zip(&patch.gy[k..k + 8]);
        for (c, ((&t, &gx), &gy)) in rows.enumerate() {
            let sample = weights[0] * i32::from(top[c])
                + weights[1] * i32::from(top[c + 1])
                + weights[2] * i32::from(bottom[c])
                + weights[3] * i32::from(bottom[c + 1]);
            // Q8 residual: sample is Q16.
            let res = (sample >> 8) - (i32::from(t) << 8);
            bx += i32::from(gx) * res;
            by += i32::from(gy) * res;
            let small = res >> 4;
            ss = ss.wrapping_add((small * small).unsigned_abs());
        }
    }

    // gx is twice the gradient, the residual is Q8.
    let scale = 1.0 / 512.0;
    Some(([small_i32(bx) * scale, small_i32(by) * scale], ss))
}

/// Adds `M_iᵀ H_i M_i` (upper triangle of the 3 x 3 matrix) and `M_iᵀ b_i` of one patch.
fn accumulate(patch: &Patch, b: [f32; 2], normal: &mut [f32; 6], rhs: &mut [f32; 3]) {
    // gx is twice the gradient: H_i scales by 4.
    let hxx = small_i32(patch.h[0]) * 0.25;
    let hxy = small_i32(patch.h[1]) * 0.25;
    let hyy = small_i32(patch.h[2]) * 0.25;
    // M_i = [[1, 0, -yc], [0, 1, xc]].
    let (xc, yc) = (patch.xc, patch.yc);
    let ht = -yc * hxx + xc * hxy;
    let hu = -yc * hxy + xc * hyy;
    normal[0] += hxx;
    normal[1] += hxy;
    normal[2] += ht;
    normal[3] += hyy;
    normal[4] += hu;
    normal[5] += -yc * ht + xc * hu;
    rhs[0] += b[0];
    rhs[1] += b[1];
    rhs[2] += -yc * b[0] + xc * b[1];
}

/// Solves the symmetric 3 x 3 system (upper triangle `a b c / d e / f`) by Cramer's rule.
/// Returns 0 for a singular matrix.
fn solve(n: &[f32; 6], r: &[f32; 3]) -> [f32; 3] {
    let [a, b, c, d, e, f] = *n;
    let co = [d * f - e * e, c * e - b * f, b * e - c * d, a * f - c * c, b * c - a * e, a * d - b * b];
    let det = a * co[0] + b * co[1] + c * co[2];
    if det.abs() < 1e-12 {
        return [0.0; 3];
    }

    let inv = 1.0 / det;
    [
        (co[0] * r[0] + co[1] * r[1] + co[2] * r[2]) * inv,
        (co[1] * r[0] + co[3] * r[1] + co[4] * r[2]) * inv,
        (co[2] * r[0] + co[4] * r[1] + co[5] * r[2]) * inv,
    ]
}

/// Returns `v` in Q8 fixed point, or `None` outside 0 to 4096 px.
fn q8(v: f32) -> Option<i32> {
    if !(0.0..4096.0).contains(&v) {
        return None;
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "0 <= v < 4096, checked above, so v * 256 fits i32"
    )]
    Some((v * 256.0) as i32)
}

/// Converts a small count to `f32`.
#[expect(
    clippy::cast_precision_loss,
    reason = "callers pass plane coordinates below 2^24, exact in f32"
)]
const fn small_f32(v: usize) -> f32 {
    v as f32
}

/// Converts an `i32` sum to `f32`; rounding above 2^24 is accepted for these sums.
#[expect(clippy::cast_precision_loss, reason = "a relative error of 2^-24 is irrelevant here")]
const fn small_i32(v: i32) -> f32 {
    v as f32
}

/// Floor points per frame in the RANSAC.
pub const POINTS: usize = 64;

/// An SE(2) model: `cos θ`, `sin θ`, `tx`, `ty`.
pub type Model = [f32; 4];

/// Builds the SE(2) model from correspondences `i` and `j`, then counts the points within
/// `gate` of it. One RANSAC hypothesis of `vo-design.md` section 4.3 step 4.
pub fn hypothesis(p: &[[f32; 2]], q: &[[f32; 2]], i: usize, j: usize, gate: f32) -> (u32, Model) {
    let a = [p[j][0] - p[i][0], p[j][1] - p[i][1]];
    let b = [q[j][0] - q[i][0], q[j][1] - q[i][1]];
    let dot = a[0] * b[0] + a[1] * b[1];
    let cross = a[0] * b[1] - a[1] * b[0];
    let norm = rsqrt(dot * dot + cross * cross);
    let (cos, sin) = (dot * norm, cross * norm);
    let tx = q[i][0] - (cos * p[i][0] - sin * p[i][1]);
    let ty = q[i][1] - (sin * p[i][0] + cos * p[i][1]);
    let gate2 = gate * gate;
    let mut inliers = 0;
    for (pk, qk) in p.iter().zip(q) {
        let ex = qk[0] - (cos * pk[0] - sin * pk[1] + tx);
        let ey = qk[1] - (sin * pk[0] + cos * pk[1] + ty);
        if ex * ex + ey * ey < gate2 {
            inliers += 1;
        }
    }

    (inliers, [cos, sin, tx, ty])
}

/// `1 / sqrt(x)` for `x > 0`: bit-level first guess, two Newton steps (relative error below
/// 5e-6). `core` has no `sqrt` without `std`.
pub fn rsqrt(x: f32) -> f32 {
    let guess = f32::from_bits(0x5f37_59df - (x.to_bits() >> 1));
    let half = 0.5 * x;
    let once = guess * (1.5 - half * guess * guess);
    once * (1.5 - half * once * once)
}
