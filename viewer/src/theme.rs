//! Colors and widget style of the viewer: a dark, low-glare theme with one teal accent.

use eframe::egui::{self, Color32, CornerRadius, Stroke, Visuals};

/// The window background.
pub const BACKGROUND: Color32 = Color32::from_rgb(0x0D, 0x10, 0x15);

/// Panels and cards.
pub const SURFACE: Color32 = Color32::from_rgb(0x15, 0x1A, 0x22);

/// Raised elements inside cards.
pub const SURFACE_RAISED: Color32 = Color32::from_rgb(0x1D, 0x24, 0x2E);

/// Hairlines between surfaces.
pub const BORDER: Color32 = Color32::from_rgb(0x27, 0x30, 0x3C);

/// The accent: live state, plots, primary buttons.
pub const ACCENT: Color32 = Color32::from_rgb(0x2D, 0xD4, 0xBF);

/// Secondary accent for the throughput plot.
pub const ACCENT_WARM: Color32 = Color32::from_rgb(0xF5, 0x9E, 0x0B);

/// Errors and the offline state.
pub const DANGER: Color32 = Color32::from_rgb(0xF4, 0x3F, 0x5E);

/// Body text.
pub const TEXT: Color32 = Color32::from_rgb(0xE2, 0xE8, 0xF0);

/// Labels and secondary text.
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x8B, 0x97, 0xA8);

/// Installs the theme on `ctx`.
pub fn install(ctx: &egui::Context) {
    let mut visuals = Visuals::dark();
    visuals.panel_fill = SURFACE;
    visuals.window_fill = SURFACE;
    visuals.extreme_bg_color = BACKGROUND;
    visuals.faint_bg_color = SURFACE_RAISED;
    visuals.override_text_color = Some(TEXT);
    visuals.selection.bg_fill = ACCENT.linear_multiply(0.35);
    visuals.selection.stroke = Stroke::new(1.0, ACCENT);
    visuals.hyperlink_color = ACCENT;

    let radius = CornerRadius::same(8);
    for widget in [
        &mut visuals.widgets.noninteractive,
        &mut visuals.widgets.inactive,
        &mut visuals.widgets.hovered,
        &mut visuals.widgets.active,
        &mut visuals.widgets.open,
    ] {
        widget.corner_radius = radius;
    }

    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    visuals.widgets.inactive.weak_bg_fill = SURFACE_RAISED;
    visuals.widgets.inactive.bg_fill = SURFACE_RAISED;
    visuals.widgets.hovered.weak_bg_fill = BORDER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT.linear_multiply(0.6));
    ctx.set_visuals(visuals);

    ctx.global_style_mut(|style| {
        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        style.spacing.button_padding = egui::vec2(12.0, 6.0);
    });
}
