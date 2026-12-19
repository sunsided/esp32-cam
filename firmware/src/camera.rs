//! Parallel camera capture with I2S0 in camera mode, for the original ESP32.
//!
//! esp-hal has no camera receiver for the ESP32; its `LCD_CAM` driver is for the ESP32-S3.
//! The ESP32 captures DVP data with I2S0 in LCD/camera slave mode: `PCLK` clocks the
//! receiver through the word-select input, `HREF` gates it, and the eight data lines land
//! in the RX FIFO. The register setup follows `target/esp32/ll_cam.c` of Espressif's
//! `esp32-camera`.
//!
//! In sampling mode `0A00_0B00`, each camera byte becomes one 32-bit DMA word with the byte
//! in bits 23:16. The DMA fills a ring of descriptors; [`Capture::poll`] hands every
//! finished descriptor's bytes to a JPEG assembler and gives the descriptor back to the DMA.
//!
//! ```text
//! sensor ─D0..D7,PCLK,HREF,VSYNC─▶ I2S0 RX FIFO ─DMA─▶ ring[0] → ring[1] → … → ring[N-1] ─┐
//!                                                        ▲                                  │
//!                                                        └──────────────────────────────────┘
//! ```

use core::ptr::{addr_of_mut, read_volatile};
use core::sync::atomic::{Ordering, compiler_fence};

use esp_hal::dma::DmaDescriptor;
use esp_hal::gpio::{Input, InputSignal, Level};
use esp_hal::peripherals::{DPORT, I2S0};

/// Bytes per DMA descriptor: the largest multiple of 4 below the 4095-byte limit.
const CHUNK: usize = 4092;

/// Descriptors in the ring. 8 × 4092 bytes hold 8184 camera bytes.
const CHUNKS: usize = 8;

/// The DMA ring. Only [`Capture`] touches it, after [`Capture::new`] took it once.
static mut RING: [u32; CHUNK * CHUNKS / 4] = [0; CHUNK * CHUNKS / 4];

/// The descriptors of [`RING`], linked in a circle.
static mut DESCRIPTORS: [DmaDescriptor; CHUNKS] = [DmaDescriptor::EMPTY; CHUNKS];

/// The DVP inputs from the sensor.
pub struct Pins<'d> {
    /// `D0` to `D7` (`Y2` to `Y9` on the ESP32-CAM silk screen).
    pub data: [Input<'d>; 8],
    /// Pixel clock.
    pub pclk: Input<'d>,
    /// Line valid.
    pub href: Input<'d>,
    /// Frame sync.
    pub vsync: Input<'d>,
}

/// The I2S0 camera receiver and its DMA ring.
pub struct Capture<'d> {
    /// The inputs, kept so their pin configuration stays.
    pins: Pins<'d>,
    /// The descriptor that the DMA finishes next.
    next: usize,
    /// Camera bytes taken out of the ring since [`start`](Self::start).
    pub bytes: u32,
}

impl<'d> Capture<'d> {
    /// Routes the DVP pins to I2S0, configures camera mode and links the DMA ring.
    ///
    /// Call once: the ring is a static buffer.
    pub fn new(_i2s: I2S0<'d>, pins: Pins<'d>) -> Self {
        route_pins(&pins);
        enable_i2s0();
        configure_camera_mode();
        link_ring();
        Self {
            pins,
            next: 0,
            bytes: 0,
        }
    }

    /// Gives every descriptor to the DMA and starts receiving at the first one.
    pub fn start(&mut self) {
        let regs = I2S0::regs();
        regs.conf().modify(|_, w| w.rx_start().clear_bit());
        reset_receiver();
        for index in 0..CHUNKS {
            descriptor(index).reset_for_rx();
        }

        compiler_fence(Ordering::SeqCst);
        let first = descriptor_address(0);
        regs.rxeof_num()
            // SAFETY: `bits` is unsafe because the PAC does not range-check; every value fits its field.
            .write(|w| unsafe { w.rx_eof_num().bits((CHUNK / 4) as u32) });
        regs.in_link()
            // SAFETY: `bits` is unsafe because the PAC does not range-check; every value fits its field.
            .write(|w| unsafe { w.inlink_addr().bits(first & 0xF_FFFF) });
        regs.in_link().modify(|_, w| w.inlink_start().set_bit());
        regs.conf().modify(|_, w| w.rx_start().set_bit());
        self.next = 0;
        self.bytes = 0;
    }

    /// Stops the receiver.
    pub fn stop(&mut self) {
        let regs = I2S0::regs();
        regs.conf().modify(|_, w| w.rx_start().clear_bit());
        regs.in_link().modify(|_, w| w.inlink_stop().set_bit());
    }

    /// Hands the camera bytes of every finished descriptor to `sink`, in order, and gives
    /// the descriptors back to the DMA. Stops early when `sink` returns `true`.
    ///
    /// Returns `true` if `sink` did.
    pub fn poll(&mut self, mut sink: impl FnMut(&[u8]) -> bool) -> bool {
        let mut bytes = [0u8; CHUNK / 4];
        while !descriptor_owned_by_dma(self.next) {
            compiler_fence(Ordering::SeqCst);
            let count = extract(self.next, &mut bytes);
            descriptor(self.next).reset_for_rx();
            self.next = (self.next + 1) % CHUNKS;
            self.bytes = self.bytes.wrapping_add(count as u32);
            if sink(&bytes[..count]) {
                return true;
            }
        }

        false
    }

    /// Returns `true` while `VSYNC` is high: the sensor marks a frame start with a high
    /// pulse (`POLARITY_CTRL` = 0x21 in the vendor defaults).
    pub fn vsync(&self) -> bool {
        self.pins.vsync.is_high()
    }

    /// Returns the raw interrupt flags of I2S0, for diagnostics.
    pub fn raw_status(&self) -> u32 {
        I2S0::regs().int_raw().read().bits()
    }
}

/// Connects the DVP signals to the I2S0 inputs through the GPIO matrix.
fn route_pins(pins: &Pins<'_>) {
    const DATA: [InputSignal; 8] = [
        InputSignal::I2S0I_DATA_0,
        InputSignal::I2S0I_DATA_1,
        InputSignal::I2S0I_DATA_2,
        InputSignal::I2S0I_DATA_3,
        InputSignal::I2S0I_DATA_4,
        InputSignal::I2S0I_DATA_5,
        InputSignal::I2S0I_DATA_6,
        InputSignal::I2S0I_DATA_7,
    ];

    for (signal, pin) in DATA.into_iter().zip(&pins.data) {
        signal.connect_to(pin);
    }

    InputSignal::I2S0I_WS.connect_to(&pins.pclk);
    InputSignal::I2S0I_V_SYNC.connect_to(&pins.vsync);
    InputSignal::I2S0I_H_SYNC.connect_to(&pins.href);
    InputSignal::I2S0I_H_ENABLE.connect_to(&Level::High);
}

/// Turns on the clock of I2S0 and takes it out of reset.
fn enable_i2s0() {
    let dport = DPORT::regs();
    dport
        .perip_clk_en()
        .modify(|_, w| w.i2s0_clk_en().set_bit());
    dport.perip_rst_en().modify(|_, w| w.i2s0_rst().clear_bit());
}

/// Puts I2S0 into LCD/camera slave mode with one camera byte per 32-bit DMA word.
fn configure_camera_mode() {
    let regs = I2S0::regs();
    reset_receiver();
    regs.conf().modify(|_, w| {
        w.rx_slave_mod().set_bit();
        w.rx_right_first().clear_bit();
        w.rx_msb_right().clear_bit();
        w.rx_msb_shift().clear_bit();
        w.rx_mono().clear_bit();
        w.rx_short_sync().clear_bit()
    });
    regs.conf2()
        .modify(|_, w| w.lcd_en().set_bit().camera_en().set_bit());
    // SAFETY: `bits` is unsafe because the PAC does not range-check; every value fits its field.
    regs.clkm_conf().modify(|_, w| unsafe {
        w.clkm_div_a().bits(0);
        w.clkm_div_b().bits(0);
        w.clkm_div_num().bits(2)
    });
    // Sampling mode 3, SM_0A00_0B00: one byte per word, in bits 23:16.
    // SAFETY: `bits` is unsafe because the PAC does not range-check; every value fits its field.
    regs.fifo_conf().modify(|_, w| unsafe {
        w.dscr_en().set_bit();
        w.rx_fifo_mod().bits(3);
        w.rx_fifo_mod_force_en().set_bit()
    });
    regs.conf_chan()
        // SAFETY: `bits` is unsafe because the PAC does not range-check; every value fits its field.
        .modify(|_, w| unsafe { w.rx_chan_mod().bits(1) });
    regs.sample_rate_conf()
        // SAFETY: `bits` is unsafe because the PAC does not range-check; every value fits its field.
        .modify(|_, w| unsafe { w.rx_bits_mod().bits(0) });
    regs.timing().write(|w| w.rx_dsync_sw().set_bit());
}

/// Resets the receiver, its FIFO and the DMA engine.
fn reset_receiver() {
    let regs = I2S0::regs();
    regs.conf()
        .modify(|_, w| w.rx_reset().set_bit().rx_fifo_reset().set_bit());
    regs.conf()
        .modify(|_, w| w.rx_reset().clear_bit().rx_fifo_reset().clear_bit());
    regs.lc_conf().modify(|_, w| {
        w.in_rst()
            .set_bit()
            .ahbm_fifo_rst()
            .set_bit()
            .ahbm_rst()
            .set_bit()
    });
    regs.lc_conf().modify(|_, w| {
        w.in_rst()
            .clear_bit()
            .ahbm_fifo_rst()
            .clear_bit()
            .ahbm_rst()
            .clear_bit()
    });
}

/// Points every descriptor at its chunk of [`RING`] and links them in a circle.
fn link_ring() {
    for index in 0..CHUNKS {
        let desc = descriptor(index);
        // SAFETY: the ring is a static buffer of CHUNKS chunks; index < CHUNKS.
        // SAFETY: index < CHUNKS, so the offset stays inside RING.
        desc.buffer = unsafe { addr_of_mut!(RING).cast::<u8>().add(index * CHUNK) };
        desc.set_size(CHUNK);
        desc.next = descriptor((index + 1) % CHUNKS);
        desc.reset_for_rx();
    }
}

/// Returns descriptor `index` of the ring.
fn descriptor(index: usize) -> &'static mut DmaDescriptor {
    // SAFETY: only the single Capture accesses DESCRIPTORS, one descriptor at a time, and
    // index < CHUNKS. The DMA writes it concurrently, which the volatile reads account for.
    unsafe { &mut (*addr_of_mut!(DESCRIPTORS))[index] }
}

/// Returns the bus address of descriptor `index`.
fn descriptor_address(index: usize) -> u32 {
    core::ptr::from_mut(descriptor(index)) as u32
}

/// Returns `true` while the DMA has not finished descriptor `index`.
fn descriptor_owned_by_dma(index: usize) -> bool {
    // SAFETY: the descriptor is a valid static; the DMA clears the owner bit when done.
    let flags = unsafe { read_volatile(&raw const descriptor(index).flags) };
    flags.owner()
}

/// Copies the camera bytes of finished descriptor `index` into `out` and returns how many.
fn extract(index: usize, out: &mut [u8; CHUNK / 4]) -> usize {
    let desc = descriptor(index);
    let length = usize::from(desc.flags.length()).min(CHUNK);
    let words = desc.buffer.cast::<u32>();
    let count = length / 4;
    for (i, slot) in out.iter_mut().take(count).enumerate() {
        // SAFETY: i < length / 4 ≤ CHUNK / 4, inside this descriptor's chunk of RING.
        let word = unsafe { read_volatile(words.add(i)) };
        *slot = (word >> 16) as u8;
    }

    count
}
