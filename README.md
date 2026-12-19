# ESP32-CAM live viewer

Streams JPEG images from the OV3660 of an AI-Thinker ESP32-CAM over the CH340 USB-serial bridge
of the ESP32-CAM-MB carrier board, and shows them in an egui viewer.

![The viewer streaming VGA JPEG at 6 fps, with motion regions the firmware found in the JPEG's DCT coefficients](docs/viewer.png)

*Motion regions found straight from the MJPEG stream's DCT coefficients, on the ESP32's second
core, without decoding pixels: the waving hand, the moving head, and a few smaller changes. See
[Motion regions](#motion-regions).*

```mermaid
flowchart LR
    sensor[OV3660] -->|SCCB: ov3660| fw[firmware<br/>ESP32, esp-hal]
    sensor -->|DVP 8-bit, PCLK 10 MHz| i2s[I2S0 camera mode<br/>DMA ring]
    i2s --> fw
    fw -->|framed JPEG, 1.5 Mbaud| ch340[CH340 USB serial]
    ch340 --> viewer[cam-viewer<br/>egui]
```

| Directory   | What                                                                                   |
|-------------|----------------------------------------------------------------------------------------|
| `firmware/` | `no_std` firmware on esp-hal 1.2 (Xtensa, `esp` toolchain). Own workspace.            |
| `protocol/` | `cam-protocol`: packet framing with CRC-32, and the JPEG assembler. `no_std`, shared. |
| `calibration/` | `cam-calibration`: grid detection and camera calibration (Zhang, Levenberg-Marquardt). |
| `vision/`   | `cam-vision`: FAST-9 corners, BRIEF-256 descriptors and a keypoint tracker. `no_std`. |
| `viewer/`   | `cam-viewer`: the egui viewer.                                                         |

The sensor driver is [`ov3660`](https://crates.io/crates/ov3660) from crates.io.

## Run

```sh
# Firmware (needs `espup install` and `source ~/export-esp.sh`)
cd firmware && cargo run --release        # flashes and opens the monitor; quit it before the viewer

# Viewer
cargo run --release -p cam-viewer
```

The viewer opens the first USB serial port on start. *Reset board* pulses `RTS`, which the
carrier wires to `EN`.

## Heartbeat

The viewer sends a heartbeat command every second. The firmware streams images, and breathes
the flash LED, only while the last heartbeat or other command is at most 3 s old. Without a
host it stops the capture, turns the flash LED off and sets its brightness back to 0 %, and
sends nothing but its status line every 2 s. Scripts that read
the stream have to send heartbeats too (packet kind 3, payload `0C 00`).

## Camera controls

The CAMERA card changes the sensor while it streams: pixel format, frame size (QQVGA to
QXGA), JPEG quantization, auto exposure, auto gain, auto white balance, mirror, flip, color bars, and
the flash LED brightness. The viewer sends a command packet; the firmware applies it and
answers with the settings it reads back from the sensor, so the card shows what the sensor
does. The firmware caps the flash LED at 50 % duty, because the LED has no thermal protection.
At 0 % the LED breathes faintly (up to about 0.1 % duty, a 3 s cycle) while a host receives
the images; the LEDC fades it in hardware. The breathing uses a 250 Hz PWM: at the 5 kHz of the
flash setting, pulses that short stay dark, because the LED driver does not switch them.

Images above 128 KB are dropped (the firmware's buffer). At large frame sizes, raise the
quantization value.

Besides JPEG, the sensor sends YUV 4:2:2, grayscale, RGB565 (high byte first) and raw Bayer
data. For these, the firmware waits for the end of the `VSYNC` pulse and sends exactly one
frame as a raw packet; the viewer converts it to RGB (raw Bayer shows as luminance, without
demosaicing). An uncompressed frame must fit the 128 KB buffer, so the viewer offers only the
sizes that do: up to QQVGA for the 2-byte formats, up to CIF for the 1-byte formats. The link
limits these to a few frames per second. The color-bar test pattern rolls by design: its
stripe moves from frame to frame.

## Motion regions

The firmware runs the motion detector of [`mjpeg-vision`](https://crates.io/crates/mjpeg-vision)
over every JPEG image, on the second core of the ESP32 while the first one sends the image. The
detector reads the DCT coefficients and never decodes pixels; it reports the 8×8 blocks that
provably changed. The firmware merges blocks within one block of each other into regions,
up to 16, and sends them in a motion packet after the image. The viewer draws them over the
image (CAPTURE card: *Motion regions*) and shows the share of changed blocks and the analysis
time in the overlay.

- The analysis of a VGA image takes about 95 ms; sending it takes longer, so the frame rate
  stays at about 5.5 fps. The console shows `wait_us`, the time the first core still waited.
- The detector holds 80 × 60 blocks (48 KB in the RAM the bootloader frees). Images above VGA
  and uncompressed formats are not analyzed; the console shows `motion_error=OutOfMemory`.
  At QXGA with quantization 12 the images exceed 128 KB and are dropped altogether.
- The viewer hides regions below *min. blocks* (2 by default) and, with *Only regions seen
  twice*, regions that overlap no region of the previous report. "Previous" means the previous
  sent image, about 180 ms earlier: the frames in between are never captured, because there is
  one image buffer and the first core is busy sending.
- Single blocks of sensor noise show up as small regions. A moving camera is untested; it
  should change most blocks, which would merge into one region over most of the image.

## Optical flow

For the uncompressed formats (grayscale, raw Bayer, YUV 4:2:2, RGB565) the second core tracks
keypoints instead, over the whole frame, with `cam-vision`:

- FAST-9 finds the strongest corner in each 16×16 cell (threshold 20).
- BRIEF-256 describes it: 256 brightness comparisons in a 25×25 patch, after 3×3 smoothing.
- Each keypoint is matched to the keypoints of the previous frame within 32 px, by Hamming
  distance (at most 50, and at most 0.8 × the second best). A predecessor matches only once.
- A matched keypoint keeps the track ID of its predecessor; a new one gets a new ID. A flow
  packet after the frame lists up to 128 matches as ID, position and motion, so the host can
  chain them into tracks, for example for visual odometry.

The viewer draws the last 12 positions of each track (CAPTURE card: *Optical flow (tracks)*) and
shows matched/detected keypoints, the median motion and the time in the overlay. Changing the
size or format starts over with new IDs.

| Format, size       | Keypoints | Flow time | Frame rate (link-bound) |
|--------------------|-----------|-----------|-------------------------|
| Grayscale CIF      | ~136      | ~306 ms   | 1.0 fps                 |
| Grayscale QVGA     | ~100      | ~240 ms   | 1.6 fps                 |
| RGB565, YUV QQVGA  | ~28       | 90–125 ms | 3.0 fps                 |
| Raw Bayer QVGA     | ~68       | ~870 ms   | about 1 fps             |

Grayscale and raw frames are read in place; RGB565 and YUV go through a slower per-pixel path.
The flow time overlaps sending the frame, which takes longer, so it costs no frame rate
(`wait_us` stays at a few µs), except for raw Bayer: its colour checkerboard passes the quick
corner test almost everywhere, and the first core waits about 350 ms per frame. The flow packet
holds the first 128 matches in row order, so busy CIF frames lose matches at the bottom. The
tracker's 640 keypoints (25 KB) and the APP core's 16 KB stack share the bootloader's RAM with
the motion detector. JPEG images get no flow: their pixels would need a full decode.

## Camera calibration

The CALIBRATION card calibrates the lens from views of a board with a 1 cm grid of light lines,
such as a cutting mat. Use grayscale at QVGA, with the flash at about 10 % if the room is dark.

1. Tick *Detect grid*. The crossings found in each frame are circled: teal when they moved less
   than 3 px since the frame before, amber when the board moved more.
2. Hold the board steady and press *Add view* while the circles are teal, or tick *Auto add* to
   collect every steady pose that differs from the last one. Collect about 15 views:
   tilted 20–45° towards each side and diagonally, and some close enough that the grid reaches
   the image corners. Collected crossings stay as grey dots, to show the coverage.
3. Press *Solve*. From 8 views on, every fourth one is held out and checked against the result.
4. *Save* writes `calibration-<width>x<height>.toml` to the working directory.

The model is a pinhole with two radial distortion terms, `x' = x (1 + k1 r² + k2 r⁴)`; pixel
coordinates count from the centre of the top left pixel. A calibration holds only for its image
size and sensor orientation (mirror, flip), which the file records. The detector finds crossings
by their Hessian (both curvatures negative), grows the lattice cell by cell from the centre, and
drops crossings off their row or column; it tries coarse smoothing (σ 3.6, then 2.6, 1.8, 1.2)
first, because close-ups show the mat's fine texture. A square-on board alone leaves the focal length open and is refused.

The detector refines each crossing by fitting the two lines through it at light smoothing; on
synthetic boards rendered through a known camera it is off by 0.05–0.09 px (median) and keeps
the numbering right even where the lines recede to 3 px apart. *Add view* stays disabled while
the board is in the pose of a view already added, so one pose cannot count twice: a new pose
changes the size of a grid cell somewhere in the image by 10 % (a tilt or a new distance), or
moves the grid's centre by 15 % of the image width.

From 8 handheld snapshots the solver found fx ≈ fy ≈ 190 px at QVGA, an 80° horizontal field of
view, the principal point at about (149, 125) and mild barrel distortion (k1 ≈ −0.06), with
0.4 px error over the crossings kept (outliers, such as crossings on a hand, are dropped and
counted). The ± values the panel shows come from the fit's covariance and understate the real
uncertainty: two disjoint halves of the views differ by about 1 px in focal length and 3 px in
cx, so read the result as ±1–2 px. A handheld mat also bends a little.

A second run in the viewer, 22 views with 5 held out, found fx 186.16, fy 185.81, cx 151.15,
cy 125.02, k1 −0.0534, k2 0.0263: 0.40 px error, 0.69 px on the held-out views, an 81° × 66° field
of view. That is the default, `cam_calibration::ESP32_CAM_QVGA`, also in
`calibration-320x240.toml`; the CALIBRATION card shows it until a solve replaces it. The
snapshot calibration stays as `ESP32_CAM_QVGA_SNAPSHOTS`; the two differ by 2.5 % in focal
length. Both hold for this module at QVGA with mirror and flip off; with mirror on, the
principal point becomes `cx' = 319 − cx`, and with flip on, `cy' = 239 − cy`.
`cargo run --release -p cam-calibration --example detect -- OUT_DIR snapshots/*.png` runs the
same on saved snapshots and draws the lattice and the errors.

## Performance

VGA (640×480) JPEG at quality 12 is about 16 KB per image, which gives about 5.5 images per
second. The link is the limit; a 60 s capture had 1 damaged packet in 361. The CH340 drops bytes at 2 Mbaud (about 60 % of packets fail
their CRC), so the firmware runs at 1.5 Mbaud. That is lossless at about 93 KB/s. Smaller frame
sizes or a higher quality number give more images per second.

## Pins

From the AI-Thinker `camera_pins.h`, and checked on this board: the sensor answers with ID
`0x3660` at `0x3C`.

| GPIO | Use                                 | GPIO | Use                                  |
|------|-------------------------------------|------|--------------------------------------|
| 0    | `XCLK` (20 MHz, LEDC); boot strap   | 22   | `PCLK`                               |
| 1, 3 | UART0 to the CH340 (the stream)     | 23   | `HREF`                               |
| 4    | white flash LED; SD `DATA1`         | 25   | `VSYNC`                              |
| 5, 18, 19, 21, 36, 39, 34, 35 | `D0`..`D7` | 26, 27 | SCCB `SIOD`, `SIOC`                |
| 16   | PSRAM chip select                   | 32   | sensor `PWDN` (low: on)              |
| 33   | red LED, active low, on the back    |      |                                      |

### Free pins

The camera, the UART and the LEDs leave only the SD-card pins on the header. Without an SD card,
they are free:

| GPIO | Caveat                                                                                 |
|------|----------------------------------------------------------------------------------------|
| 13   | none: the best choice                                                                  |
| 14   | none at runtime; it toggles during boot                                                |
| 15   | strapping pin: low at boot silences the ROM log; free after boot                       |
| 2    | strapping pin: must be low or floating to enter the bootloader; has the SD pull-up     |
| 12   | strapping pin: high at boot selects 1.8 V flash and the board does not boot. Pull-down only |

GPIO4 works as an output if you accept the flash LED flashing with it. GPIO16 is free only on
modules without PSRAM. This firmware does not use PSRAM; whether this module has PSRAM is not checked.
