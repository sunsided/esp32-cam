//! Detects the grid in grayscale snapshots, draws the lattice next to them, and calibrates.
//!
//! `cargo run --release -p cam-calibration --example detect -- OUT_DIR SNAPSHOT...`

use cam_calibration::{View, calibrate, detect};
use image::{Rgb, RgbImage};
use nalgebra::Point2;

/// Grid spacing on the board, in millimetres.
const SPACING: f64 = 10.0;

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "a development tool on QVGA images"
)]
fn main() {
    let mut args = std::env::args().skip(1);
    let out = args.next().expect("output directory");
    let mut views = Vec::new();
    let mut names = Vec::new();
    let mut overlays = Vec::new();
    let mut size = (0, 0);
    for path in args {
        let gray = image::open(&path).expect("readable image").to_luma8();
        let (width, height) = gray.dimensions();
        size = (width, height);
        let crossings = detect(gray.as_raw(), width as usize, height as usize);
        println!("{path}: {} crossings", crossings.len());

        let mut overlay = image::DynamicImage::ImageLuma8(gray).to_rgb8();
        for c in &crossings {
            let colour = if (c.i + c.j).rem_euclid(2) == 0 {
                Rgb([255, 60, 60])
            } else {
                Rgb([60, 200, 255])
            };
            let colour = if c.i == 0 && c.j == 0 {
                Rgb([255, 255, 0])
            } else {
                colour
            };
            mark(&mut overlay, c.pixel, colour);
        }
        let name = std::path::Path::new(&path)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        overlay
            .save(format!("{out}/{name}-grid.png"))
            .expect("writable");

        if !crossings.is_empty() {
            names.push(name.clone());
            overlays.push(overlay.clone());
            views.push(View {
                board: crossings
                    .iter()
                    .map(|c| Point2::new(f64::from(c.i) * SPACING, f64::from(c.j) * SPACING))
                    .collect(),
                image: crossings.iter().map(|c| c.pixel).collect(),
            });
        }
    }

    match calibrate(&views, size.0, size.1) {
        Ok(c) => {
            println!(
                "{:#?}\nσ {:#?}\nrms {:.3} px",
                c.intrinsics, c.std_dev, c.rms
            );
            println!("per view {:.3?}", c.view_rms);
            for (((view, pose), name), overlay) in
                views.iter().zip(&c.poses).zip(&names).zip(&mut overlays)
            {
                let mut errors: Vec<f64> = Vec::new();
                for (b, i) in view.board.iter().zip(&view.image) {
                    let p = c
                        .intrinsics
                        .project(&(pose * nalgebra::Point3::new(b.x, b.y, 0.0)))
                        .unwrap();
                    let e = p - i;
                    errors.push(e.norm());
                    for k in 0..=20 {
                        let q = i + e * (f64::from(k) / 20.0) * 5.0;
                        if q.x >= 0.0 && q.y >= 0.0 && q.x < 319.0 && q.y < 239.0 {
                            overlay.put_pixel(
                                q.x.round() as u32,
                                q.y.round() as u32,
                                Rgb([255, 255, 0]),
                            );
                        }
                    }
                }
                errors.sort_by(f64::total_cmp);
                let q = |f: f64| errors[((errors.len() - 1) as f64 * f) as usize];
                println!(
                    "{name}: median {:.2} p90 {:.2} max {:.2}",
                    q(0.5),
                    q(0.9),
                    q(1.0)
                );
                overlay.save(format!("{out}/{name}-error.png")).unwrap();
            }
        }
        Err(e) => println!("calibration failed: {e}"),
    }
}

/// Draws a small cross at `pixel`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "pixel coordinates"
)]
fn mark(image: &mut RgbImage, pixel: Point2<f64>, colour: Rgb<u8>) {
    let (x, y) = (pixel.x.round() as i64, pixel.y.round() as i64);
    for d in -1..=1 {
        for (px, py) in [(x + d, y), (x, y + d)] {
            if px >= 0 && py >= 0 && (px as u32) < image.width() && (py as u32) < image.height() {
                image.put_pixel(px as u32, py as u32, colour);
            }
        }
    }
}
