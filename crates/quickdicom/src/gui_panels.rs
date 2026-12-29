//! Left Anatomy/Nodule Inspector & Right 1-Large-2-Small MPR + Nodule Closeup Card
//! for QuickDICOM's flagship 3-column Thoracic 3D Workbench.

use iced::widget::{button, column, container, image, row, scrollable, slider, space, text};
use iced::{Alignment, Background, Border, Color, Element, Length, Padding};
use qa_med_core::anatomy::{AnatomyLayer, DetectedNodule, LayerControls};

use crate::gui::Msg;

pub fn view_left_anatomy_panel<'a>(
    nodules: &'a [DetectedNodule],
    selected_nodule: Option<usize>,
    layers: LayerControls,
) -> Element<'a, Msg> {
    let bg_panel = Color::from_rgb8(13, 20, 32);
    let bg_card = Color::from_rgb8(19, 28, 44);
    let fg_main = Color::from_rgb8(236, 242, 248);
    let fg_muted = Color::from_rgb8(148, 163, 184);

    // ── Top Card: Nodule Findings List ──────────────────────────────────────
    let mut nod_col = column![
        row![
            text("结节定位").size(13).color(fg_main),
            container(
                text(format!("{:02}", nodules.len()))
                    .size(10.5)
                    .color(Color::from_rgb8(110, 231, 183)),
            )
            .padding([1, 6])
            .style(|_| container::Style {
                background: Some(Background::Color(Color::from_rgba8(16, 185, 129, 0.16))),
                border: Border {
                    radius: 5.0.into(),
                    ..Default::default()
                },
                ..Default::default()
            }),
            space::horizontal(),
            text("等效直径").size(10.5).color(fg_muted),
        ]
        .spacing(6)
        .align_y(Alignment::Center),
    ]
    .spacing(6)
    .width(Length::Fill);

    if nodules.is_empty() {
        nod_col = nod_col.push(
            text("当前序列未检出独立肺结节")
                .size(11)
                .color(fg_muted),
        );
    } else {
        for (idx, n) in nodules.iter().enumerate() {
            let is_sel = selected_nodule == Some(idx);
            let badge_bg = if is_sel {
                Color::from_rgb8(245, 158, 11)
            } else {
                Color::from_rgba8(245, 158, 11, 0.18)
            };
            let badge_fg = if is_sel {
                Color::from_rgb8(15, 23, 42)
            } else {
                Color::from_rgb8(251, 191, 36)
            };
            let row_btn = button(
                row![
                    container(text(&n.id).size(10.5).color(badge_fg))
                        .padding([2, 6])
                        .style(move |_| container::Style {
                            background: Some(Background::Color(badge_bg)),
                            border: Border {
                                radius: 5.0.into(),
                                ..Default::default()
                            },
                            ..Default::default()
                        }),
                    text(&n.lobe).size(11.5).color(fg_main),
                    space::horizontal(),
                    text(format!("{:.1} mm", n.diameter_mm))
                        .size(11.5)
                        .color(if is_sel {
                            Color::from_rgb8(251, 191, 36)
                        } else {
                            fg_main
                        }),
                ]
                .spacing(7)
                .align_y(Alignment::Center)
                .width(Length::Fill),
            )
            .width(Length::Fill)
            .padding([6, 8])
            .style(move |_, _| button::Style {
                background: Some(Background::Color(if is_sel {
                    Color::from_rgba8(245, 158, 11, 0.14)
                } else {
                    Color::from_rgb8(15, 23, 38)
                })),
                text_color: fg_main,
                border: Border {
                    radius: 7.0.into(),
                    width: 1.0,
                    color: if is_sel {
                        Color::from_rgba8(245, 158, 11, 0.72)
                    } else {
                        Color::from_rgba(1.0, 1.0, 1.0, 0.06)
                    },
                },
                ..Default::default()
            })
            .on_press(Msg::SelectNodule(idx));
            nod_col = nod_col.push(row_btn);
        }
    }

    let nod_card = container(nod_col)
        .padding(Padding::from([10, 10]))
        .width(Length::Fill)
        .style(move |_| container::Style {
            background: Some(Background::Color(bg_card)),
            border: Border {
                radius: 10.0.into(),
                width: 1.0,
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
            },
            ..Default::default()
        });

    // ── Bottom Card: 6 Anatomical Layer Sliders & Visibility Toggles ────────
    let mut layer_col = column![
        row![
            text("解剖图层").size(13).color(fg_main),
            space::horizontal(),
            text("透明度").size(10.5).color(fg_muted),
        ]
        .align_y(Alignment::Center),
    ]
    .spacing(8)
    .width(Length::Fill);

    for layer in AnatomyLayer::ALL {
        let i = layer.index();
        let [r, g, b] = layer.color_rgb();
        let dot_col = Color::from_rgb8(r, g, b);
        let vis = layers.visible[i];
        let op = layers.opacity[i];

        let dot = container(space().width(8).height(8)).style(move |_| container::Style {
            background: Some(Background::Color(dot_col)),
            border: Border {
                radius: 4.0.into(),
                ..Default::default()
            },
            ..Default::default()
        });

        let eye_btn = button(
            text(if vis { "显" } else { "隐" })
                .size(10)
                .color(if vis {
                    Color::from_rgb8(110, 231, 183)
                } else {
                    Color::from_rgb8(100, 116, 139)
                }),
        )
        .padding([2, 6])
        .style(move |_, _| button::Style {
            background: Some(Background::Color(if vis {
                Color::from_rgba8(16, 185, 129, 0.14)
            } else {
                Color::from_rgb8(24, 34, 52)
            })),
            text_color: fg_main,
            border: Border {
                radius: 5.0.into(),
                width: 1.0,
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
            },
            ..Default::default()
        })
        .on_press(Msg::ToggleLayerVisible(i));

        layer_col = layer_col.push(
            row![
                dot,
                text(layer.label_cn())
                    .size(11.2)
                    .color(if vis { fg_main } else { fg_muted })
                    .width(Length::Fixed(52.0)),
                slider(0.0_f32..=1.0_f32, op, move |v| Msg::SetLayerOpacity(i, v))
                    .step(0.02_f32)
                    .width(Length::Fill),
                eye_btn,
            ]
            .spacing(6)
            .align_y(Alignment::Center)
            .width(Length::Fill),
        );
    }

    layer_col = layer_col.push(
        button(
            text("显示全部结构")
                .size(11.5)
                .color(Color::from_rgb8(226, 232, 240))
                .width(Length::Fill)
                .align_x(Alignment::Center),
        )
        .width(Length::Fill)
        .padding([6, 10])
        .style(|_, _| button::Style {
            background: Some(Background::Color(Color::from_rgb8(30, 41, 59))),
            text_color: Color::WHITE,
            border: Border {
                radius: 7.0.into(),
                width: 1.0,
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.10),
            },
            ..Default::default()
        })
        .on_press(Msg::ShowAllLayers),
    );

    let layer_card = container(layer_col)
        .padding(Padding::from([10, 10]))
        .width(Length::Fill)
        .style(move |_| container::Style {
            background: Some(Background::Color(bg_card)),
            border: Border {
                radius: 10.0.into(),
                width: 1.0,
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
            },
            ..Default::default()
        });

    container(
        scrollable(column![nod_card, layer_card].spacing(10).padding(8))
            .width(Length::Fill)
            .height(Length::Fill),
    )
    .width(Length::Fixed(232.0))
    .height(Length::Fill)
    .style(move |_| container::Style {
        background: Some(Background::Color(bg_panel)),
        border: Border {
            color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
            width: 1.0,
            radius: 0.0.into(),
        },
        ..Default::default()
    })
    .into()
}

pub fn view_nodule_closeup_card<'a>(
    nodule: Option<&'a DetectedNodule>,
    zoom_handle: Option<&'a image::Handle>,
) -> Element<'a, Msg> {
    let fg_main = Color::from_rgb8(236, 242, 248);
    let fg_muted = Color::from_rgb8(148, 163, 184);

    let Some(n) = nodule else {
        return container(
            text("点击左侧或 3D 结节查看局部特写与体积统计")
                .size(11)
                .color(fg_muted),
        )
        .padding(10)
        .width(Length::Fill)
        .style(|_| container::Style {
            background: Some(Background::Color(Color::from_rgb8(19, 28, 44))),
            border: Border {
                radius: 8.0.into(),
                width: 1.0,
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
            },
            ..Default::default()
        })
        .into();
    };

    let thumb: Element<'a, Msg> = if let Some(h) = zoom_handle {
        container(
            image(h.clone())
                .width(Length::Fixed(74.0))
                .height(Length::Fixed(74.0))
                .content_fit(iced::ContentFit::Cover),
        )
        .style(|_| container::Style {
            border: Border {
                radius: 6.0.into(),
                width: 1.0,
                color: Color::from_rgba8(251, 182, 36, 0.55),
            },
            ..Default::default()
        })
        .into()
    } else {
        container(space().width(74).height(74)).into()
    };

    let stats = column![
        row![
            text(&n.id)
                .size(12.5)
                .color(Color::from_rgb8(251, 191, 36)),
            text(&n.lobe).size(12).color(fg_main),
        ]
        .spacing(6),
        row![
            text("等效直径").size(10.8).color(fg_muted),
            space::horizontal(),
            text(format!("{:.1} mm", n.diameter_mm)).size(11.5).color(fg_main),
        ]
        .width(Length::Fill),
        row![
            text("标注体积").size(10.8).color(fg_muted),
            space::horizontal(),
            text(format!("{:.1} mm³", n.volume_mm3)).size(11.5).color(fg_main),
        ]
        .width(Length::Fill),
        row![
            text("平均 / 峰值 HU").size(10.8).color(fg_muted),
            space::horizontal(),
            text(format!("{:.0} / {:.0}", n.mean_hu, n.max_hu))
                .size(11)
                .color(Color::from_rgb8(110, 231, 183)),
        ]
        .width(Length::Fill),
    ]
    .spacing(4)
    .width(Length::Fill);

    container(
        row![thumb, stats]
            .spacing(10)
            .align_y(Alignment::Center)
            .width(Length::Fill),
    )
    .padding([8, 10])
    .width(Length::Fill)
    .style(|_| container::Style {
        background: Some(Background::Color(Color::from_rgb8(19, 28, 44))),
        border: Border {
            radius: 9.0.into(),
            width: 1.0,
            color: Color::from_rgba8(245, 158, 11, 0.35),
        },
        ..Default::default()
    })
    .into()
}
