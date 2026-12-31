//! The side-panel card of an NB-IoT VFO, in the GMR-2+ card's layout.

use decsat_engine::VfoStatus;
use decsat_engine::nbiot::VFO_BW;
use eframe::egui::{self, Color32, CornerRadius, RichText, Sense, Ui, pos2, vec2};

use crate::side_panel::{RIGHT_PAD, margin_colour, title_bar};

/// NB-IoT's colour (the title bar, the network's name).
const NBIOT: Color32 = Color32::from_rgb(245, 178, 107);
/// Es/N0 (dB) about which one repetition of the system information stops
/// decoding alone (QPSK, rate about 1/11).
const LEAST_ES_N0: f32 = -5.0;

/// The title bar, the network big with the Es/N0 beside it and its bar, then
/// the cell, the satellite (from SIB31-NB), the blocks decoded.
pub fn show(ui: &mut Ui, st: &VfoStatus, vfo_rf: Option<f64>) {
    let grey = ui.visuals().weak_text_color();
    let strong = ui.visuals().strong_text_color();
    let Some(n) = &st.nbiot else {
        title_bar(ui, "NB-IoT", grey, None, Some(VFO_BW), vfo_rf, false);
        ui.label(RichText::new("starting…").weak());
        return;
    };
    let colour = match (n.searching, n.locked) {
        (false, true) => NBIOT,
        (false, false) => NBIOT.gamma_multiply(0.55),
        _ => grey,
    };
    // A satellite cell gives its position or its access for NTN terminals.
    let ntn = n.sib31.is_some() || n.sib1.as_ref().is_some_and(|s| s.ntn_barred.is_some());
    title_bar(
        ui,
        if ntn { "NB-IoT · SATELLITE" } else { "NB-IoT" },
        colour,
        None,
        Some(VFO_BW),
        vfo_rf.map(|f| f + if n.searching { 0.0 } else { n.carrier_hz }),
        !n.searching,
    );
    if n.too_narrow || n.searching {
        ui.label(RichText::new(&n.message).size(12.0).weak());
        return;
    }

    // ---- the network and the Es/N0
    let plmn = n.sib1.as_ref().and_then(|s| s.plmns.first());
    let name = plmn.map(|p| match p.operator() {
        Some(o) => format!("{p} {o}"),
        None => p.to_string(),
    });
    let db = n.locked.then_some(n.es_n0_db);
    let db_colour = margin_colour(db.map(|d| d - LEAST_ES_N0));
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(name.as_deref().unwrap_or("–"))
                .monospace()
                .size(22.0)
                .color(if name.is_some() { colour } else { grey }),
        );
        if let Some(d) = db {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_space(RIGHT_PAD);
                ui.label(
                    RichText::new(format!("{d:+5.1} dB"))
                        .monospace()
                        .size(16.0)
                        .color(db_colour),
                );
            });
        }
    })
    .response
    .on_hover_text(
        "The network (MCC-MNC) from SIB1-NB, and the Es/N0 of a resource element from the \
         reference signals.",
    );
    let (rect, _) =
        ui.allocate_exact_size(vec2(ui.available_width() - RIGHT_PAD, 8.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(2), ui.visuals().extreme_bg_color);
    if let Some(d) = db {
        // −10 to +20 dB
        let x = rect.left() + rect.width() * ((d + 10.0) / 30.0).clamp(0.0, 1.0);
        p.rect_filled(
            egui::Rect::from_min_max(rect.min, pos2(x, rect.max.y)),
            CornerRadius::same(2),
            db_colour,
        );
    }

    let row = |ui: &mut Ui, key: &str, value: String| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(key).monospace().size(12.0).color(grey));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_space(RIGHT_PAD);
                ui.label(RichText::new(value).monospace().size(12.0).color(strong));
            });
        });
    };
    let number = |x: Option<u16>| x.map_or_else(|| "–".to_string(), |x| x.to_string());
    ui.add_space(4.0);
    // ---- the cell
    row(
        ui,
        "cell",
        match &n.sib1 {
            Some(s) => format!(
                "PCI {} · TAC {:04X} · {:07X}",
                number(n.pci),
                s.tac,
                s.cell_id
            ),
            None => format!("PCI {}", number(n.pci)),
        },
    );
    if let Some(m) = &n.mib {
        let band = n
            .sib1
            .as_ref()
            .map_or_else(String::new, |s| format!(" · band {}", s.band));
        row(ui, "carrier", format!("{}{band}", m.deployment.label()));
        if m.deployment.in_lte() {
            ui.label(
                RichText::new("inside an LTE carrier: only the MIB is decoded")
                    .size(12.0)
                    .weak(),
            );
        }
    }
    row(
        ui,
        "frame",
        format!("SFN {} · HSFN {}", number(n.sfn), number(n.hsfn)),
    );
    // ---- the satellite
    if let Some(s) = &n.sib31 {
        if let Some((lon, lat, _)) = s.sub_satellite() {
            row(
                ui,
                "satellite",
                format!(
                    "{:.2}°{} {:.2}°{}",
                    lon.abs(),
                    if lon < 0.0 { "W" } else { "E" },
                    lat.abs(),
                    if lat < 0.0 { "S" } else { "N" }
                ),
            );
        }
        if let (Some(ms), Some(km)) = (s.common_ta_ms, s.feeder_km()) {
            row(ui, "common TA", format!("{ms:.2} ms · {km:.0} km"));
        }
    }
    if let Some(l) = n.load {
        row(
            ui,
            "in use",
            format!("{:.1} % of free subframes", 100.0 * l),
        );
    }
    row(
        ui,
        "MIB / SIB1 / SI",
        format!(
            "{}/{} · {}/{} · {}/{}",
            n.mib_good,
            n.mib_good + n.mib_bad,
            n.sib1_good,
            n.sib1_good + n.sib1_bad,
            n.si_good,
            n.si_good + n.si_bad
        ),
    );
    ui.add_space(2.0);
    ui.separator();
    let seen: Vec<&str> = [
        ("MIB", n.mib.is_some()),
        ("SIB1", n.sib1.is_some()),
        ("SIB2", n.sib2.is_some()),
        ("SIB16", n.utc_ms.is_some()),
        ("SIB31", n.sib31.is_some()),
    ]
    .into_iter()
    .filter_map(|(k, seen)| seen.then_some(k))
    .collect();
    ui.label(
        RichText::new(if seen.is_empty() {
            "no system information yet".into()
        } else {
            seen.join(" · ")
        })
        .monospace()
        .size(12.0)
        .color(if seen.is_empty() { grey } else { strong }),
    )
    .on_hover_text(
        n.lines
            .iter()
            .rev()
            .take(12)
            .map(|l| format!("{} {}", l.title, l.text))
            .collect::<Vec<_>>()
            .join("\n"),
    );
}
