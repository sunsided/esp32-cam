//! Stream statistics: frame rate, throughput and their recent history.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// The window over which rates are averaged.
const WINDOW: Duration = Duration::from_secs(2);

/// How often a history sample is taken.
const SAMPLE_EVERY: Duration = Duration::from_millis(250);

/// History samples kept: 30 seconds.
const HISTORY: usize = 120;

/// Counters and rates of the image stream.
#[derive(Default)]
pub struct Stats {
    /// Arrival time and size in bytes of the images inside [`WINDOW`].
    recent: VecDeque<(Instant, usize)>,
    /// Frame rate samples, oldest first, at most [`HISTORY`].
    pub fps_history: VecDeque<f32>,
    /// Throughput samples in KB/s, oldest first, at most [`HISTORY`].
    pub kbps_history: VecDeque<f32>,
    /// When the last history sample was taken.
    last_sample: Option<Instant>,
    /// Images received since connecting.
    pub frames: u64,
    /// Size of the last image in bytes.
    pub last_size: usize,
    /// Width and height of the last image.
    pub resolution: Option<[usize; 2]>,
    /// Bytes outside packets: noise, boot text and damaged packets.
    pub skipped: u64,
    /// Packets with a valid CRC that did not decode.
    pub decode_failures: u64,
}

impl Stats {
    /// Records an image of `size` bytes and `resolution` that arrived now.
    pub fn record_frame(&mut self, size: usize, resolution: [usize; 2]) {
        self.recent.push_back((Instant::now(), size));
        self.frames += 1;
        self.last_size = size;
        self.resolution = Some(resolution);
    }

    /// Drops old images from the window and takes a history sample when one is due.
    pub fn tick(&mut self) {
        let now = Instant::now();
        while self
            .recent
            .front()
            .is_some_and(|(t, _)| now.duration_since(*t) > WINDOW)
        {
            self.recent.pop_front();
        }

        if self
            .last_sample
            .is_none_or(|t| now.duration_since(t) >= SAMPLE_EVERY)
        {
            self.last_sample = Some(now);
            let (fps, kbps) = (self.fps(), self.kbps());
            push_bounded(&mut self.fps_history, fps);
            push_bounded(&mut self.kbps_history, kbps);
        }
    }

    /// Returns the frame rate over the last two seconds.
    #[expect(clippy::cast_precision_loss, reason = "a few dozen frames")]
    pub fn fps(&self) -> f32 {
        self.recent.len() as f32 / WINDOW.as_secs_f32()
    }

    /// Returns the throughput in KB/s over the last two seconds.
    #[expect(clippy::cast_precision_loss, reason = "a few megabytes at most")]
    pub fn kbps(&self) -> f32 {
        let bytes: usize = self.recent.iter().map(|(_, size)| size).sum();
        bytes as f32 / 1024.0 / WINDOW.as_secs_f32()
    }
}

/// Appends `value` and drops the oldest sample beyond [`HISTORY`].
fn push_bounded(history: &mut VecDeque<f32>, value: f32) {
    history.push_back(value);
    if history.len() > HISTORY {
        history.pop_front();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_count_the_window() {
        let mut stats = Stats::default();
        for _ in 0..4 {
            stats.record_frame(2048, [640, 480]);
        }

        stats.tick();
        assert!((stats.fps() - 2.0).abs() < f32::EPSILON, "4 frames in 2 s");
        assert!((stats.kbps() - 4.0).abs() < f32::EPSILON, "8 KB in 2 s");
        assert_eq!(stats.fps_history.len(), 1, "one sample taken");
    }
}
