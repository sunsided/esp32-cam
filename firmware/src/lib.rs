//! ESP32-CAM firmware: streams JPEG images from the OV3660 to the host over the USB-serial
//! bridge of the carrier board.

#![no_std]

pub mod analysis;
pub mod bench;
pub mod camera;
pub mod flash;
pub mod link;
