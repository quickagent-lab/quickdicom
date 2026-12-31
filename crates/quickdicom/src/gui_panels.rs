//! QuickDICOM Clinical Studio — Obsidian Graphite + Surgical Emerald Right Inspector Drawer.
//!
//! Unified 3-tab right drawer (`病灶检出` | `解剖分层` | `AI 助手`), completely replacing
//! legacy navy/amber sidebars with QuickAgent Lab's original graphite + emerald design language.

use std::collections::HashSet;

use iced::mouse;
use iced::widget::{button, column, container, image, mouse_area, row, scrollable, slider, space, text};
use iced::{Alignment, Background, Border, Color, Element, Length, Padding};
use qa_med_core::anatomy::{AnatomyLayer, AnatomyPartInfo, BodyRegion, DetectedNodule, LayerControls};
use qa_med_renderer::AnatomyColorPalette;

use crate::gui::{InspectorTab, LayerQuickPreset, Msg};
use crate::gui_ai::{MiniAiUiState, view_ai_drawer_body};

// ── QuickAgent Obsidian Graphite + Surgical Emerald Design Tokens ────────────
pub const BG_CANVAS: Color = Color::from_rgb(11.0 / 255.0, 13.0 / 255.0, 16.0 / 255.0);
pub const BG_RAIL: Color = Color::from_rgb(18.0 / 255.0, 20.0 / 255.0, 25.0 / 255.0);
pub const BG_CARD: Color = Color::from_rgb(25.0 / 255.0, 28.0 / 255.0, 35.0 / 255.0);
pub const BG_CONTROL: Color = Color::from_rgb(33.0 / 255.0, 37.0 / 255.0, 46.0 / 255.0);
pub const EMERALD: Color = Color::from_rgb(16.0 / 255.0, 185.0 / 255.0, 129.0 / 255.0);
pub const EMERALD_SOFT: Color = Color::from_rgb(110.0 / 255.0, 231.0 / 255.0, 183.0 / 255.0);
pub const FG_PRIMARY: Color = Color::from_rgb(241.0 / 255.0, 244.0 / 255.0, 248.0 / 255.0);
pub const FG_MUTED: Color = Color::from_rgb(142.0 / 255.0, 150.0 / 255.0, 164.0 / 255.0);

/// Pure-Paper horizontal drag splitter matching QuickAgent's `panel_resizer`.
/// Drag to resize right inspector / AI chat width; double-click to reset to default width.
pub fn view_right_drawer_resizer<'a>(active: bool, hovered: bool) -> Element<'a, Msg> {
    let pill_color = if active {
        Color::from_rgba8(0x29, 0xBE, 0x8F, 0.90)
    } else if hovered {
        Color::from_rgba8(0x29, 0xBE, 0x8F, 0.55)
    } else {
        Color::from_rgba(1.0, 1.0, 1.0, 0.14)
    };
    let handle_pill = container(space())
        .width(Length::Fixed(if active {
            3.5
        } else if hovered {
            3.0
        } else {
            2.0
        }))
        .height(Length::Fixed(if active {
            96.0
        } else if hovered {
            64.0
        } else {
            36.0
        }))
        .style(move |_| container::Style {
            background: Some(Background::Color(pill_color)),
            border: Border {
                radius: 999.0.into(),
                ..Default::default()
            },
            ..Default::default()
        });

    mouse_area(
        container(handle_pill)
            .width(Length::Fixed(6.0))
            .height(Length::Fill)
            .align_x(Alignment::Center)
            .align_y(Alignment::Center)
            .style(|_| container::Style {
                background: Some(Background::Color(BG_CANVAS)),
                ..Default::default()
            }),
    )
    .interaction(mouse::Interaction::ResizingHorizontally)
    .on_press(Msg::StartRightDrawerResize)
    .on_double_click(Msg::ResetRightDrawerWidth)
    .on_enter(Msg::HoverRightResizer(true))
    .on_exit(Msg::HoverRightResizer(false))
    .into()
}

/// Unified right-side Smart Inspector Drawer switching cleanly between
/// `病灶检出` (Findings + Closeup), `解剖分层` (6-Layer Opacity + Focus Presets), and `AI 助手` (Mini QuickAgent).
#[allow(clippy::too_many_arguments)]
pub fn view_right_inspector_drawer<'a>(
    active_tab: InspectorTab,
    drawer_width: f32,
    nodules: &'a [DetectedNodule],
    selected_nodule: Option<usize>,
    nodule_zoom: Option<&'a image::Handle>,
    layers: LayerControls,
    solo_layer: Option<usize>,
    solo_part: Option<(u8, usize)>,
    body_region: BodyRegion,
    anatomy_parts: &'a [AnatomyPartInfo],
    part_scales: &'a [f32; 64],
    expanded_layer_groups: &'a HashSet<usize>,
    sidecar_model_summary: &'a str,
    palette: AnatomyColorPalette,
    volume_dims_label: &'a str,
    ai_state: MiniAiUiState<'a>,
) -> Element<'a, Msg> {
    let tab_btn = |label: &'static str, tab: InspectorTab| {
        let active = active_tab == tab;
        button(
            text(label)
                .size(11.8)
                .color(if active { Color::from_rgb8(9, 16, 14) } else { FG_MUTED })
                .width(Length::Fill)
                .align_x(Alignment::Center),
        )
        .width(Length::Fill)
        .padding([6, 8])
        .style(move |_, _| button::Style {
            background: Some(Background::Color(if active {
                EMERALD
            } else {
                Color::TRANSPARENT
            })),
            text_color: if active { Color::from_rgb8(9, 16, 14) } else { FG_MUTED },
            border: Border {
                radius: 7.0.into(),
                ..Default::default()
            },
            ..Default::default()
        })
        .on_press(Msg::SelectInspectorTab(tab))
    };

    let tab_bar = container(
        row![
            tab_btn("病灶检出", InspectorTab::Findings),
            tab_btn("解剖分层", InspectorTab::Layers),
            tab_btn("AI 助手", InspectorTab::Assistant),
        ]
        .spacing(4)
        .width(Length::Fill),
    )
    .padding(4)
    .width(Length::Fill)
    .style(|_| container::Style {
        background: Some(Background::Color(BG_CANVAS)),
        border: Border {
            radius: 9.0.into(),
            width: 1.0,
            color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
        },
        ..Default::default()
    });

    let body: Element<'a, Msg> = match active_tab {
        InspectorTab::Findings => view_findings_tab(
            nodules,
            selected_nodule,
            nodule_zoom,
            palette,
            volume_dims_label,
        ),
        InspectorTab::Layers => view_layers_tab(
            layers,
            solo_layer,
            solo_part,
            body_region,
            anatomy_parts,
            part_scales,
            expanded_layer_groups,
            sidecar_model_summary,
            palette,
        ),
        InspectorTab::Assistant => view_ai_drawer_body(ai_state),
    };

    container(
        column![container(tab_bar).padding([10, 10]), body]
            .width(Length::Fill)
            .height(Length::Fill),
    )
    .width(Length::Fixed(drawer_width))
    .height(Length::Fill)
    .style(|_| container::Style {
        background: Some(Background::Color(BG_RAIL)),
        border: Border {
            color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
            width: 1.0,
            radius: 0.0.into(),
        },
        ..Default::default()
    })
    .into()
}

fn view_findings_tab<'a>(
    nodules: &'a [DetectedNodule],
    selected_nodule: Option<usize>,
    nodule_zoom: Option<&'a image::Handle>,
    palette: AnatomyColorPalette,
    volume_dims_label: &'a str,
) -> Element<'a, Msg> {
    let ([pr, pg, pb], [hr, hg, hb]) = palette.callout_accent();
    let accent = Color::from_rgb8(pr, pg, pb);
    let accent_hi = Color::from_rgb8(hr, hg, hb);

    let summary_banner = container(
        row![
            column![
                text("自动检出肺部病灶").size(12.2).color(FG_PRIMARY),
                text(volume_dims_label).size(10.5).color(FG_MUTED),
            ]
            .spacing(2),
            space::horizontal(),
            container(
                text(format!("{:02} 处", nodules.len()))
                    .size(11.5)
                    .color(accent_hi),
            )
            .padding([3, 8])
            .style(move |_| container::Style {
                background: Some(Background::Color(Color::from_rgba8(pr, pg, pb, 0.16))),
                border: Border {
                    radius: 6.0.into(),
                    width: 1.0,
                    color: Color::from_rgba8(pr, pg, pb, 0.36),
                },
                ..Default::default()
            }),
        ]
        .align_y(Alignment::Center)
        .width(Length::Fill),
    )
    .padding([9, 10])
    .width(Length::Fill)
    .style(|_| container::Style {
        background: Some(Background::Color(BG_CARD)),
        border: Border {
            radius: 9.0.into(),
            width: 1.0,
            color: Color::from_rgba(1.0, 1.0, 1.0, 0.07),
        },
        ..Default::default()
    });

    let mut list_col = column![].spacing(6).width(Length::Fill);
    if nodules.is_empty() {
        list_col = list_col.push(
            container(
                text("当前序列未检出独立孤立肺结节；可切换至「解剖分层」查看血管树与气道。")
                    .size(11.2)
                    .line_height(1.45)
                    .color(FG_MUTED),
            )
            .padding(12)
            .width(Length::Fill)
            .style(|_| container::Style {
                background: Some(Background::Color(BG_CARD)),
                border: Border {
                    radius: 8.0.into(),
                    ..Default::default()
                },
                ..Default::default()
            }),
        );
    } else {
        for (idx, n) in nodules.iter().enumerate() {
            let is_sel = selected_nodule == Some(idx);
            let density_tag = if n.max_hu >= 180.0 {
                "钙化倾向"
            } else if n.mean_hu >= -160.0 {
                "实性"
            } else {
                "磨玻璃"
            };
            let badge_bg = if is_sel {
                accent
            } else {
                Color::from_rgba8(pr, pg, pb, 0.18)
            };
            let badge_fg = if is_sel {
                Color::from_rgb8(9, 15, 13)
            } else {
                accent_hi
            };

            let card_btn = button(
                row![
                    container(text(&n.id).size(10.8).color(badge_fg))
                        .padding([3, 7])
                        .style(move |_| container::Style {
                            background: Some(Background::Color(badge_bg)),
                            border: Border {
                                radius: 5.0.into(),
                                ..Default::default()
                            },
                            ..Default::default()
                        }),
                    column![
                        text(&n.lobe).size(11.8).color(FG_PRIMARY),
                        text(format!("{density_tag} · {:.0} HU", n.mean_hu))
                            .size(10.2)
                            .color(FG_MUTED),
                    ]
                    .spacing(1),
                    space::horizontal(),
                    column![
                        text(format!("{:.1} mm", n.diameter_mm))
                            .size(12)
                            .color(if is_sel { accent_hi } else { FG_PRIMARY }),
                        text(format!("{:.0} mm³", n.volume_mm3))
                            .size(10)
                            .color(FG_MUTED),
                    ]
                    .align_x(Alignment::End)
                    .spacing(1),
                ]
                .spacing(8)
                .align_y(Alignment::Center)
                .width(Length::Fill),
            )
            .width(Length::Fill)
            .padding([8, 10])
            .style(move |_, _| button::Style {
                background: Some(Background::Color(if is_sel {
                    Color::from_rgba8(pr, pg, pb, 0.14)
                } else {
                    BG_CARD
                })),
                text_color: FG_PRIMARY,
                border: Border {
                    radius: 9.0.into(),
                    width: 1.0,
                    color: if is_sel {
                        Color::from_rgba8(pr, pg, pb, 0.72)
                    } else {
                        Color::from_rgba(1.0, 1.0, 1.0, 0.06)
                    },
                },
                ..Default::default()
            })
            .on_press(Msg::SelectNodule(idx));

            list_col = list_col.push(card_btn);
        }
    }

    let selected = selected_nodule.and_then(|i| nodules.get(i));
    let closeup = view_nodule_closeup_card(selected, nodule_zoom, palette);

    column![
        container(summary_banner).padding(Padding {
            top: 0.0,
            right: 10.0,
            bottom: 8.0,
            left: 10.0,
        }),
        scrollable(container(list_col).padding([0, 10]))
            .width(Length::Fill)
            .height(Length::Fill),
        container(closeup).padding(10),
    ]
    .width(Length::Fill)
    .height(Length::Fill)
    .into()
}

#[allow(clippy::too_many_arguments)]
fn view_layers_tab<'a>(
    layers: LayerControls,
    solo_layer: Option<usize>,
    solo_part: Option<(u8, usize)>,
    body_region: BodyRegion,
    anatomy_parts: &'a [AnatomyPartInfo],
    part_scales: &'a [f32; 64],
    expanded_layer_groups: &'a HashSet<usize>,
    sidecar_model_summary: &'a str,
    palette: AnatomyColorPalette,
) -> Element<'a, Msg> {
    let swatches = palette.layer_swatches();
    let all_expanded = expanded_layer_groups.len() >= 5;

    let region_banner = container(
        row![
            column![
                text(format!("{} · 动态解剖树", body_region.label_cn()))
                    .size(12.0)
                    .color(FG_PRIMARY),
                text(format!("当前扫描范围检出 {} 项细分器官/结构", anatomy_parts.len()))
                    .size(10.2)
                    .color(FG_MUTED),
            ]
            .spacing(2),
            space::horizontal(),
            button(
                text(if all_expanded { "收起分部" } else { "全部展开" })
                    .size(10.4)
                    .color(EMERALD_SOFT),
            )
            .padding([3, 8])
            .style(|_, _| button::Style {
                background: Some(Background::Color(Color::from_rgba8(16, 185, 129, 0.14))),
                text_color: EMERALD_SOFT,
                border: Border {
                    radius: 6.0.into(),
                    width: 1.0,
                    color: Color::from_rgba8(16, 185, 129, 0.35),
                },
                ..Default::default()
            })
            .on_press(Msg::ToggleAllLayerGroups),
        ]
        .align_y(Alignment::Center)
        .width(Length::Fill),
    )
    .padding([8, 10])
    .width(Length::Fill)
    .style(|_| container::Style {
        background: Some(Background::Color(BG_CARD)),
        border: Border {
            radius: 9.0.into(),
            width: 1.0,
            color: Color::from_rgba8(16, 185, 129, 0.28),
        },
        ..Default::default()
    });

    let quick_btn = |label: &'static str, preset: LayerQuickPreset| {
        button(
            text(label)
                .size(10.8)
                .color(FG_PRIMARY)
                .width(Length::Fill)
                .align_x(Alignment::Center),
        )
        .width(Length::Fill)
        .padding([5, 6])
        .style(|_, _| button::Style {
            background: Some(Background::Color(BG_CONTROL)),
            text_color: FG_PRIMARY,
            border: Border {
                radius: 6.0.into(),
                width: 1.0,
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
            },
            ..Default::default()
        })
        .on_press(Msg::ApplyLayerQuickPreset(preset))
    };

    let presets_card = container(
        column![
            text("临床解剖组合预设").size(11.2).color(FG_MUTED),
            row![
                quick_btn("完整胸廓", LayerQuickPreset::FullThorax),
                quick_btn("肺叶+气道（图谱）", LayerQuickPreset::LungsAndAirways),
            ]
            .spacing(6),
            row![
                quick_btn("血管+结节", LayerQuickPreset::VesselsAndNodules),
                quick_btn("气道+血管", LayerQuickPreset::AirwaysAndVessels),
            ]
            .spacing(6),
            row![
                quick_btn("仅胸廓骨", LayerQuickPreset::SkeletonOnly),
                space().width(Length::Fill),
            ]
            .spacing(6),
        ]
        .spacing(6),
    )
    .padding(10)
    .width(Length::Fill)
    .style(|_| container::Style {
        background: Some(Background::Color(BG_CARD)),
        border: Border {
            radius: 9.0.into(),
            width: 1.0,
            color: Color::from_rgba(1.0, 1.0, 1.0, 0.07),
        },
        ..Default::default()
    });

    let mut layer_cards = column![region_banner, presets_card]
        .spacing(8)
        .width(Length::Fill);

    for layer in AnatomyLayer::ALL {
        let i = layer.index();
        let [r, g, b] = swatches[i];
        let dot_col = Color::from_rgb8(r, g, b);
        let vis = layers.visible[i];
        let op = layers.opacity[i];
        let is_solo = solo_layer == Some(i);
        let group_parts: Vec<&AnatomyPartInfo> = anatomy_parts
            .iter()
            .filter(|p| p.group == layer)
            .collect();
        let is_expanded = expanded_layer_groups.contains(&i) && !group_parts.is_empty();

        let swatch = container(space().width(10).height(10)).style(move |_| container::Style {
            background: Some(Background::Color(dot_col)),
            border: Border {
                radius: 3.0.into(),
                ..Default::default()
            },
            ..Default::default()
        });

        let solo_btn = button(
            row![
                swatch,
                text(if is_solo {
                    format!("{} · 独显中", layer.label_cn())
                } else {
                    layer.label_cn().to_string()
                })
                .size(12)
                .color(if is_solo {
                    EMERALD_SOFT
                } else if vis {
                    FG_PRIMARY
                } else {
                    FG_MUTED
                }),
            ]
            .spacing(7)
            .align_y(Alignment::Center),
        )
        .padding([2, 5])
        .style(move |_, _| button::Style {
            background: Some(Background::Color(if is_solo {
                Color::from_rgba8(16, 185, 129, 0.16)
            } else {
                Color::TRANSPARENT
            })),
            text_color: FG_PRIMARY,
            border: Border {
                radius: 5.0.into(),
                width: if is_solo { 1.0 } else { 0.0 },
                color: Color::from_rgba8(16, 185, 129, 0.48),
            },
            ..Default::default()
        })
        .on_press(Msg::ToggleSoloLayer(i));

        let expand_el: Element<'a, Msg> = if !group_parts.is_empty() {
            button(
                text(format!(
                    "分部({}) {}",
                    group_parts.len(),
                    if is_expanded { "▴" } else { "▾" }
                ))
                .size(10.0)
                .color(if is_expanded { EMERALD_SOFT } else { FG_MUTED }),
            )
            .padding([2, 6])
            .style(move |_, _| button::Style {
                background: Some(Background::Color(if is_expanded {
                    Color::from_rgba8(16, 185, 129, 0.12)
                } else {
                    BG_CANVAS
                })),
                text_color: FG_MUTED,
                border: Border {
                    radius: 5.0.into(),
                    width: 1.0,
                    color: Color::from_rgba(1.0, 1.0, 1.0, 0.07),
                },
                ..Default::default()
            })
            .on_press(Msg::ToggleLayerGroupExpand(i))
            .into()
        } else {
            text("未检出").size(9.8).color(FG_MUTED).into()
        };

        let muted_by_solo = (solo_layer.is_some() && !is_solo)
            || solo_part.is_some_and(|(_, g)| g != i);
        let toggle_btn = button(
            text(if muted_by_solo {
                "独显屏蔽"
            } else if vis {
                "显示"
            } else {
                "隐藏"
            })
            .size(10.2)
            .color(if muted_by_solo || !vis {
                FG_MUTED
            } else {
                EMERALD_SOFT
            }),
        )
        .padding([2, 8])
        .style(move |_, _| button::Style {
            background: Some(Background::Color(if !muted_by_solo && vis {
                Color::from_rgba8(16, 185, 129, 0.14)
            } else {
                BG_CANVAS
            })),
            text_color: FG_PRIMARY,
            border: Border {
                radius: 5.0.into(),
                width: 1.0,
                color: if !muted_by_solo && vis {
                    Color::from_rgba8(16, 185, 129, 0.35)
                } else {
                    Color::from_rgba(1.0, 1.0, 1.0, 0.07)
                },
            },
            ..Default::default()
        })
        .on_press(Msg::ToggleLayerVisible(i));

        let mut card_col = column![
            row![
                solo_btn,
                expand_el,
                space::horizontal(),
                text(format!("{:.0}%", op * 100.0))
                    .size(10.4)
                    .color(FG_MUTED),
                toggle_btn,
            ]
            .spacing(5)
            .align_y(Alignment::Center)
            .width(Length::Fill),
            slider(0.0_f32..=1.0_f32, op, move |v| Msg::SetLayerOpacity(i, v))
                .step(0.02_f32)
                .width(Length::Fill),
        ]
        .spacing(6);

        // Dynamic fine-grained sub-organ rows inside expanded parent group!
        if is_expanded {
            let mut sub_col = column![].spacing(5).width(Length::Fill);
            for part in group_parts {
                let pid = part.part_id;
                let p_scale = part_scales.get(pid as usize).copied().unwrap_or(1.0);
                let p_vis = p_scale > 0.01;
                let p_solo = solo_part == Some((pid, i));
                let [pr, pg, pb] = part.color_rgb;
                let p_dot = container(space().width(7).height(7)).style(move |_| {
                    container::Style {
                        background: Some(Background::Color(Color::from_rgb8(pr, pg, pb))),
                        border: Border {
                            radius: 999.0.into(),
                            ..Default::default()
                        },
                        ..Default::default()
                    }
                });

                let part_solo_btn = button(
                    row![
                        p_dot,
                        text(if p_solo {
                            format!("{} · 独显", part.name_cn)
                        } else {
                            part.name_cn.clone()
                        })
                        .size(11.0)
                        .color(if p_solo {
                            EMERALD_SOFT
                        } else if p_vis {
                            FG_PRIMARY
                        } else {
                            FG_MUTED
                        }),
                    ]
                    .spacing(6)
                    .align_y(Alignment::Center),
                )
                .padding([2, 5])
                .style(move |_, _| button::Style {
                    background: Some(Background::Color(if p_solo {
                        Color::from_rgba8(16, 185, 129, 0.16)
                    } else {
                        Color::TRANSPARENT
                    })),
                    text_color: FG_PRIMARY,
                    border: Border {
                        radius: 4.0.into(),
                        width: if p_solo { 1.0 } else { 0.0 },
                        color: Color::from_rgba8(16, 185, 129, 0.45),
                    },
                    ..Default::default()
                })
                .on_press(Msg::ToggleSoloPart(pid, i));

                let p_muted = muted_by_solo || (solo_part.is_some() && !p_solo);
                let part_vis_btn = button(
                    text(if p_muted {
                        "蔽"
                    } else if p_vis {
                        "显"
                    } else {
                        "隐"
                    })
                    .size(9.8)
                    .color(if !p_muted && p_vis {
                        EMERALD_SOFT
                    } else {
                        FG_MUTED
                    }),
                )
                .padding([1, 6])
                .style(move |_, _| button::Style {
                    background: Some(Background::Color(if !p_muted && p_vis {
                        Color::from_rgba8(16, 185, 129, 0.12)
                    } else {
                        BG_CANVAS
                    })),
                    text_color: FG_PRIMARY,
                    border: Border {
                        radius: 4.0.into(),
                        width: 1.0,
                        color: Color::from_rgba(1.0, 1.0, 1.0, 0.07),
                    },
                    ..Default::default()
                })
                .on_press(Msg::TogglePartVisible(pid));

                sub_col = sub_col.push(
                    column![
                        row![
                            part_solo_btn,
                            space::horizontal(),
                            text(format!("{:.0}%", p_scale * 100.0))
                                .size(9.8)
                                .color(FG_MUTED),
                            part_vis_btn,
                        ]
                        .spacing(5)
                        .align_y(Alignment::Center)
                        .width(Length::Fill),
                        slider(0.0_f32..=1.0_f32, p_scale, move |v| Msg::SetPartScale(pid, v))
                            .step(0.05_f32)
                            .width(Length::Fill),
                    ]
                    .spacing(3),
                );
            }
            card_col = card_col.push(
                container(sub_col)
                    .padding(Padding {
                        top: 6.0,
                        right: 4.0,
                        bottom: 2.0,
                        left: 10.0,
                    })
                    .width(Length::Fill)
                    .style(|_| container::Style {
                        background: Some(Background::Color(BG_CANVAS)),
                        border: Border {
                            radius: 7.0.into(),
                            width: 1.0,
                            color: Color::from_rgba(1.0, 1.0, 1.0, 0.05),
                        },
                        ..Default::default()
                    }),
            );
        }

        let card = container(card_col)
            .padding([8, 10])
            .width(Length::Fill)
            .style(move |_| container::Style {
                background: Some(Background::Color(BG_CARD)),
                border: Border {
                    radius: 9.0.into(),
                    width: 1.0,
                    color: if is_solo || solo_part.is_some_and(|(_, g)| g == i) {
                        Color::from_rgba8(16, 185, 129, 0.55)
                    } else {
                        Color::from_rgba(1.0, 1.0, 1.0, 0.06)
                    },
                },
                ..Default::default()
            });

        layer_cards = layer_cards.push(card);
    }

    layer_cards = layer_cards.push(
        container(
            column![
                text("外部 AI 分割 / TotalSegmentator").size(11.2).color(FG_PRIMARY),
                text(sidecar_model_summary).size(10.0).color(FG_MUTED),
                button(
                    text("导入 .nii / .nii.gz 精细分割掩码")
                        .size(11.0)
                        .color(EMERALD_SOFT)
                        .width(Length::Fill)
                        .align_x(Alignment::Center),
                )
                .width(Length::Fill)
                .padding([6, 8])
                .style(|_, _| button::Style {
                    background: Some(Background::Color(Color::from_rgba8(16, 185, 129, 0.14))),
                    text_color: EMERALD_SOFT,
                    border: Border {
                        radius: 7.0.into(),
                        width: 1.0,
                        color: Color::from_rgba8(16, 185, 129, 0.42),
                    },
                    ..Default::default()
                })
                .on_press(Msg::PickNiftiMask),
            ]
            .spacing(5),
        )
        .padding(9)
        .width(Length::Fill)
        .style(|_| container::Style {
            background: Some(Background::Color(BG_CARD)),
            border: Border {
                radius: 9.0.into(),
                width: 1.0,
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.07),
            },
            ..Default::default()
        }),
    );

    layer_cards = layer_cards.push(
        button(
            text("恢复全部默认透明度与装配位置（取消独显）")
                .size(11.2)
                .color(FG_PRIMARY)
                .width(Length::Fill)
                .align_x(Alignment::Center),
        )
        .width(Length::Fill)
        .padding([7, 10])
        .style(|_, _| button::Style {
            background: Some(Background::Color(BG_CONTROL)),
            text_color: FG_PRIMARY,
            border: Border {
                radius: 8.0.into(),
                width: 1.0,
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.10),
            },
            ..Default::default()
        })
        .on_press(Msg::ShowAllLayers),
    );

    scrollable(container(layer_cards).padding([0, 10]))
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
}

pub fn view_nodule_closeup_card<'a>(
    nodule: Option<&'a DetectedNodule>,
    zoom_handle: Option<&'a image::Handle>,
    palette: AnatomyColorPalette,
) -> Element<'a, Msg> {
    let ([pr, pg, pb], [hr, hg, hb]) = palette.callout_accent();

    let Some(n) = nodule else {
        return container(
            text("选中任意病灶可查看局部肺窗特写、体积定量及一键 AI 解读")
                .size(11)
                .color(FG_MUTED),
        )
        .padding(10)
        .width(Length::Fill)
        .style(|_| container::Style {
            background: Some(Background::Color(BG_CARD)),
            border: Border {
                radius: 9.0.into(),
                width: 1.0,
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.07),
            },
            ..Default::default()
        })
        .into();
    };

    let thumb: Element<'a, Msg> = if let Some(h) = zoom_handle {
        button(
            container(
                image(h.clone())
                    .width(Length::Fixed(78.0))
                    .height(Length::Fixed(78.0))
                    .content_fit(iced::ContentFit::Cover),
            )
            .style(move |_| container::Style {
                border: Border {
                    radius: 7.0.into(),
                    width: 1.2,
                    color: Color::from_rgba8(pr, pg, pb, 0.65),
                },
                ..Default::default()
            }),
        )
        .padding(0)
        .style(|_, _| button::Style {
            background: None,
            ..Default::default()
        })
        .on_press(Msg::RefocusSelectedNodule)
        .into()
    } else {
        container(space().width(78).height(78)).into()
    };

    let stats = column![
        row![
            text(&n.id).size(13).color(Color::from_rgb8(hr, hg, hb)),
            text(&n.lobe).size(12).color(FG_PRIMARY),
        ]
        .spacing(6),
        row![
            text("等效直径").size(10.8).color(FG_MUTED),
            space::horizontal(),
            text(format!("{:.1} mm", n.diameter_mm)).size(11.5).color(FG_PRIMARY),
        ]
        .width(Length::Fill),
        row![
            text("三维体积").size(10.8).color(FG_MUTED),
            space::horizontal(),
            text(format!("{:.1} mm³", n.volume_mm3)).size(11.5).color(FG_PRIMARY),
        ]
        .width(Length::Fill),
        row![
            text("均值 / 峰值 HU").size(10.8).color(FG_MUTED),
            space::horizontal(),
            text(format!("{:.0} / {:.0}", n.mean_hu, n.max_hu))
                .size(11)
                .color(EMERALD_SOFT),
        ]
        .width(Length::Fill),
    ]
    .spacing(3)
    .width(Length::Fill);

    let ai_explain_btn = button(
        text(format!("✦ 让 Mini QuickAgent 解读 {}", n.id))
            .size(11.2)
            .color(Color::from_rgb8(9, 16, 14))
            .width(Length::Fill)
            .align_x(Alignment::Center),
    )
    .width(Length::Fill)
    .padding([6, 10])
    .style(|_, _| button::Style {
        background: Some(Background::Color(EMERALD)),
        text_color: Color::from_rgb8(9, 16, 14),
        border: Border {
            radius: 7.0.into(),
            ..Default::default()
        },
        ..Default::default()
    })
    .on_press(Msg::ExplainSelectedNodule);

    container(
        column![
            row![thumb, stats]
                .spacing(10)
                .align_y(Alignment::Center)
                .width(Length::Fill),
            ai_explain_btn,
        ]
        .spacing(8),
    )
    .padding(10)
    .width(Length::Fill)
    .style(move |_| container::Style {
        background: Some(Background::Color(BG_CARD)),
        border: Border {
            radius: 10.0.into(),
            width: 1.0,
            color: Color::from_rgba8(pr, pg, pb, 0.35),
        },
        ..Default::default()
    })
    .into()
}
