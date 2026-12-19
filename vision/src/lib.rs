//! Sparse optical flow for small cameras: FAST-9 corners, BRIEF-256 descriptors, and a
//! tracker that matches them from frame to frame.
//!
//! Everything is integer arithmetic on borrowed memory: no heap, no floating point. The
//! pixels come through [`Luma`], which reads grayscale, YUV 4:2:2 and RGB565 frames in place.
//!
//! ```mermaid
//! flowchart LR
//!     frame[Luma] --> fast[FAST-9, best corner per cell]
//!     fast --> brief[BRIEF-256]
//!     brief --> tracker[Tracker: match by Hamming distance]
//!     tracker --> flow[flow vectors]
//! ```

#![no_std]
#![forbid(unsafe_code)]

pub mod brief;
pub mod fast;
pub mod luma;
pub mod tracker;

pub use brief::Descriptor;
pub use luma::{Luma, Packed, Rgb565};
pub use tracker::{Flow, Keypoint, Params, Summary, Tracker};
