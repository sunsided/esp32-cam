//! Camera calibration from views of a flat grid with known spacing.
//!
//! Each [`View`] pairs grid crossings on the board, in millimetres, with where they appear in
//! the image, in pixels. Pixel coordinates count from the centre of the top left pixel, so the
//! pixel at column 3 covers 2.5 to 3.5. [`calibrate`] finds the [`Intrinsics`] that explain all
//! views together:
//!
//! ```mermaid
//! flowchart LR
//!     views[views] --> h[homography per view<br/>normalised DLT]
//!     h --> f[focal length<br/>centre fixed, no skew]
//!     h --> pose[pose per view]
//!     f --> pose
//!     pose --> lm[Levenberg-Marquardt<br/>all parameters]
//!     f --> lm
//!     lm --> check[uncertainty check]
//! ```
//!
//! The model is a pinhole camera with two radial distortion terms: tangential distortion and
//! skew are left out, which suits the small fixed lenses of camera modules.

mod camera;
mod grid;
mod homography;
mod solve;

pub use camera::{ESP32_CAM_QVGA, ESP32_CAM_QVGA_SNAPSHOTS, Intrinsics};
pub use grid::{Crossing, MIN_CROSSINGS, detect};
pub use homography::fit as fit_homography;
pub use solve::{Calibration, Error, View, calibrate, fit_pose};
