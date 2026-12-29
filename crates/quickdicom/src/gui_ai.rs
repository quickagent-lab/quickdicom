//! Built-in Mini QuickAgent drawer view & Model Settings modal styled in
//! QuickAgent Lab's Obsidian Graphite + Surgical Emerald theme.

use iced::widget::{
    button, checkbox, column, container, row, scrollable, space, text, text_input,
};
use iced::{Alignment, Background, Border, Color, Element, Length, Padding};
use qa_mini_agent::{ChatAttachment, ChatMessage, ChatRole, MiniModelConfig, ModelPresetKind};

use crate::gui::Msg;
use crate::gui_panels::{BG_CANVAS, BG_CARD, BG_CONTROL, EMERALD, EMERALD_SOFT, FG_MUTED, FG_PRIMARY};

pub struct MiniAiUiState<'a> {
    pub config: &'a MiniModelConfig,
    pub draft_config: &'a MiniModelConfig,
    pub messages: &'a [ChatMessage],
    pub pending_attachments: &'a [ChatAttachment],
    pub input: &'a str,
    pub running: bool,
    pub reveal_key: bool,
    pub testing_conn: bool,
    pub conn_status: Option<&'a (bool, String)>,
}

const QUICK_PROMPTS: &[(&str, &str)] = &[
    ("四联 MPR+3D", "帮我切换到 2x2 四联 MPR+3D 视图，并把 3D 设为胸廓前壁裁剪 25%"),
    ("肺窗看结节", "帮我切到肺窗并告诉我当前序列的层数、像素间距和窗宽窗位"),
    ("找并打开病例", "请先列出我选择的影像目录里有哪些 CT 病例，并帮我自动打开"),
    ("导出骨骼 STL", "帮我提取骨骼三维网格并导出为 quickdicom_bone.stl"),
];

/// Embedded Mini QuickAgent view rendered seamlessly inside the unified Right Inspector Drawer.
pub fn view_ai_drawer_body<'a>(st: MiniAiUiState<'a>) -> Element<'a, Msg> {
    let intranet_badge: Element<'a, Msg> = if st.config.intranet_only {
        container(text("公司内网").size(10).color(EMERALD_SOFT))
            .padding([2, 6])
            .style(|_| container::Style {
                background: Some(Background::Color(Color::from_rgba8(16, 185, 129, 0.14))),
                border: Border {
                    radius: 5.0.into(),
                    width: 1.0,
                    color: Color::from_rgba8(16, 185, 129, 0.35),
                },
                ..Default::default()
            })
            .into()
    } else {
        space().width(0).into()
    };

    let header = container(
        row![
            column![
                row![
                    text("Mini QuickAgent").size(12.5).color(FG_PRIMARY),
                    intranet_badge,
                ]
                .spacing(6)
                .align_y(Alignment::Center),
                text(format!("{} · {}", st.config.display_name, st.config.model))
                    .size(10.2)
                    .color(FG_MUTED),
            ]
            .spacing(2)
            .width(Length::Fill),
            icon_pill_btn("⚙ 模型", Msg::ToggleModelSettings, false),
            icon_pill_btn("清空", Msg::AiClearChat, false),
        ]
        .spacing(5)
        .align_y(Alignment::Center),
    )
    .padding([6, 10])
    .width(Length::Fill);

    // Quick clinical action chips
    let mut chip_row1 = row![].spacing(6);
    let mut chip_row2 = row![].spacing(6);
    for (i, &(label, prompt)) in QUICK_PROMPTS.iter().enumerate() {
        let chip = button(text(label).size(10.8).color(EMERALD_SOFT))
            .padding([4, 8])
            .style(|_, _| button::Style {
                background: Some(Background::Color(Color::from_rgba8(16, 185, 129, 0.10))),
                text_color: EMERALD_SOFT,
                border: Border {
                    radius: 6.0.into(),
                    width: 1.0,
                    color: Color::from_rgba8(16, 185, 129, 0.28),
                },
                ..Default::default()
            })
            .on_press(Msg::AiSendPrompt(prompt.to_string()));
        if i < 2 {
            chip_row1 = chip_row1.push(chip);
        } else {
            chip_row2 = chip_row2.push(chip);
        }
    }

    let chips = container(column![chip_row1, chip_row2].spacing(5))
        .padding([4, 10])
        .width(Length::Fill);

    // Chat timeline
    let mut feed = column![].spacing(8).width(Length::Fill).padding([4, 10]);
    if st.messages.is_empty() {
        feed = feed.push(
            container(
                column![
                    text("专属医疗影像 AI 助手已就绪").size(12.2).color(FG_PRIMARY),
                    text("支持上传图片、Word/PDF/TXT 报告及影像目录，也可直接说：\n• 「去 /data 目录找 0068 病例并在软件里打开」\n• 「读我上传的去年 CT 报告，对比当前结节变化」\n• 「切肺窗并导出骨骼 STL 模型」")
                        .size(11.0)
                        .line_height(1.45)
                        .color(FG_MUTED),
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
            }),
        );
    } else {
        for msg in st.messages {
            let is_user = msg.role == ChatRole::User;
            let mut bubble_col = column![].spacing(5).width(Length::Fill);
            if !msg.attachments.is_empty() {
                let mut att_col = column![].spacing(3);
                for label in &msg.attachments {
                    att_col = att_col.push(
                        container(
                            text(label.clone())
                                .size(10.0)
                                .color(if is_user { Color::from_rgb8(9, 16, 14) } else { EMERALD_SOFT }),
                        )
                        .padding([2, 6])
                        .style(move |_| container::Style {
                            background: Some(Background::Color(if is_user {
                                Color::from_rgba(0.0, 0.0, 0.0, 0.14)
                            } else {
                                BG_CANVAS
                            })),
                            border: Border {
                                radius: 5.0.into(),
                                ..Default::default()
                            },
                            ..Default::default()
                        }),
                    );
                }
                bubble_col = bubble_col.push(att_col);
            }
            if !msg.tools.is_empty() {
                let mut tool_col = column![].spacing(3);
                for tr in &msg.tools {
                    let dot = if tr.ok { "✓" } else { "✕" };
                    let col_t = if tr.ok {
                        EMERALD_SOFT
                    } else {
                        Color::from_rgb8(252, 165, 165)
                    };
                    tool_col = tool_col.push(
                        text(format!("{dot} {}  {}", tr.name, tr.args_preview))
                            .size(10.2)
                            .color(col_t),
                    );
                }
                bubble_col = bubble_col.push(
                    container(tool_col)
                        .padding([5, 8])
                        .width(Length::Fill)
                        .style(|_| container::Style {
                            background: Some(Background::Color(BG_CANVAS)),
                            border: Border {
                                radius: 6.0.into(),
                                width: 1.0,
                                color: Color::from_rgba(1.0, 1.0, 1.0, 0.07),
                            },
                            ..Default::default()
                        }),
                );
            }
            bubble_col = bubble_col.push(
                text(msg.content.clone())
                    .size(11.8)
                    .line_height(1.45)
                    .color(if is_user { Color::from_rgb8(9, 16, 14) } else { FG_PRIMARY }),
            );
            let bubble_bg = if is_user { EMERALD } else { BG_CARD };
            feed = feed.push(
                container(bubble_col)
                    .padding([8, 10])
                    .width(Length::Fill)
                    .style(move |_| container::Style {
                        background: Some(Background::Color(bubble_bg)),
                        border: Border {
                            radius: 9.0.into(),
                            width: 1.0,
                            color: Color::from_rgba(1.0, 1.0, 1.0, 0.07),
                        },
                        ..Default::default()
                    }),
            );
        }
    }

    if st.running {
        feed = feed.push(
            container(
                text("Mini QuickAgent 正在分析并操作阅片视口…")
                    .size(11.2)
                    .color(EMERALD_SOFT),
            )
            .padding([6, 10])
            .width(Length::Fill),
        );
    }

    let scroll = scrollable(feed).width(Length::Fill).height(Length::Fill);

    let action_btn = if st.running {
        button(text("停止").size(11.8).color(Color::WHITE))
            .padding([7, 12])
            .style(|_, _| button::Style {
                background: Some(Background::Color(Color::from_rgb8(220, 38, 38))),
                text_color: Color::WHITE,
                border: Border {
                    radius: 7.0.into(),
                    ..Default::default()
                },
                ..Default::default()
            })
            .on_press(Msg::AiStop)
    } else {
        button(text("发送").size(11.8).color(Color::from_rgb8(9, 16, 14)))
            .padding([7, 12])
            .style(|_, _| button::Style {
                background: Some(Background::Color(EMERALD)),
                text_color: Color::from_rgb8(9, 16, 14),
                border: Border {
                    radius: 7.0.into(),
                    ..Default::default()
                },
                ..Default::default()
            })
            .on_press(Msg::AiSendInput)
    };

    let mut composer_col = column![].spacing(6).width(Length::Fill);

    // Pending uploaded attachments (images / DOCX / PDF / TXT / DICOM folders)
    if !st.pending_attachments.is_empty() {
        let mut att_list = column![].spacing(4).width(Length::Fill);
        for (idx, att) in st.pending_attachments.iter().enumerate() {
            let chip = container(
                row![
                    text(att.chip_label())
                        .size(10.6)
                        .color(EMERALD_SOFT),
                    text(format!("· {}", att.summary))
                        .size(9.8)
                        .color(FG_MUTED),
                    space::horizontal(),
                    button(text("×").size(11).color(FG_MUTED))
                        .padding([0, 5])
                        .style(|_, _| button::Style {
                            background: None,
                            text_color: FG_MUTED,
                            ..Default::default()
                        })
                        .on_press(Msg::AiRemoveAttachment(idx)),
                ]
                .spacing(5)
                .align_y(Alignment::Center)
                .width(Length::Fill),
            )
            .padding([3, 7])
            .width(Length::Fill)
            .style(|_| container::Style {
                background: Some(Background::Color(BG_CANVAS)),
                border: Border {
                    radius: 6.0.into(),
                    width: 1.0,
                    color: Color::from_rgba8(16, 185, 129, 0.32),
                },
                ..Default::default()
            });
            att_list = att_list.push(chip);
        }
        composer_col = composer_col.push(att_list);
    }

    let attach_bar = row![
        icon_pill_btn("+ 图/文档", Msg::AiPickFiles, false),
        icon_pill_btn("+ 影像目录", Msg::AiPickFolder, false),
        space::horizontal(),
        text(if st.config.enable_vision { "多模态已开" } else { "文档/目录就绪" })
            .size(9.8)
            .color(FG_MUTED),
    ]
    .spacing(6)
    .align_y(Alignment::Center)
    .width(Length::Fill);

    composer_col = composer_col.push(attach_bar).push(
        row![
            text_input("发指令、传报告或让 AI 打开本地病例…", st.input)
                .on_input(Msg::AiInputChanged)
                .on_submit(Msg::AiSendInput)
                .padding([7, 10])
                .size(11.6)
                .width(Length::Fill),
            action_btn,
        ]
        .spacing(6)
        .align_y(Alignment::Center),
    );

    let composer = container(composer_col)
        .padding([8, 10])
        .width(Length::Fill)
        .style(|_| container::Style {
            background: Some(Background::Color(BG_CARD)),
            border: Border {
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
                width: 1.0,
                radius: 0.0.into(),
            },
            ..Default::default()
        });

    column![header, chips, scroll, composer]
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
}

pub fn view_model_settings_modal<'a>(st: MiniAiUiState<'a>) -> Element<'a, Msg> {
    let d = st.draft_config;

    let mut presets_row1 = row![].spacing(6);
    let mut presets_row2 = row![].spacing(6);
    for (idx, preset) in ModelPresetKind::ALL.into_iter().enumerate() {
        let active = d.preset == preset;
        let btn = icon_pill_btn(preset.label(), Msg::ModelSelectPreset(preset), active);
        if idx < 3 {
            presets_row1 = presets_row1.push(btn);
        } else {
            presets_row2 = presets_row2.push(btn);
        }
    }

    let status_el: Element<'a, Msg> = if st.testing_conn {
        text("正在测试模型连接…")
            .size(11.5)
            .color(EMERALD_SOFT)
            .into()
    } else if let Some((ok, msg)) = st.conn_status {
        text(msg.clone())
            .size(11.5)
            .color(if *ok {
                EMERALD_SOFT
            } else {
                Color::from_rgb8(252, 165, 165)
            })
            .into()
    } else if d.intranet_only {
        text("提示：内置公司 DeepSeek 仅在公司内网可达；外出或脱离内网时可在此切换官方 API 或本地 Ollama。")
            .size(11)
            .color(Color::from_rgb8(253, 224, 71))
            .into()
    } else {
        space().height(0).into()
    };

    let card = container(
        column![
            row![
                text("Mini QuickAgent · 模型设置").size(15).color(FG_PRIMARY),
                space::horizontal(),
                icon_pill_btn("从本机 QuickAgent 导入 DeepSeek", Msg::ModelImportQuickAgent, false),
                icon_pill_btn("关闭", Msg::ToggleModelSettings, false),
            ]
            .spacing(8)
            .align_y(Alignment::Center),
            text("快速切换预设（配置仅保存于本机）：").size(11.5).color(FG_MUTED),
            column![presets_row1, presets_row2].spacing(6),
            column![
                text("API Base URL（OpenAI 兼容，如 http://公司内网/v1 或 https://api.deepseek.com/v1）")
                    .size(11)
                    .color(FG_MUTED),
                text_input("https://api.deepseek.com/v1", &d.base_url)
                    .on_input(Msg::ModelBaseUrlChanged)
                    .padding([7, 10])
                    .size(12),
            ]
            .spacing(4),
            column![
                row![
                    text("API Key（本地 Ollama / 免密内网可留空）").size(11).color(FG_MUTED),
                    space::horizontal(),
                    icon_pill_btn(
                        if st.reveal_key { "隐藏" } else { "显示" },
                        Msg::ModelToggleRevealKey,
                        false
                    ),
                ]
                .align_y(Alignment::Center),
                text_input("sk-...", &d.api_key)
                    .secure(!st.reveal_key)
                    .on_input(Msg::ModelApiKeyChanged)
                    .padding([7, 10])
                    .size(12),
            ]
            .spacing(4),
            column![
                text("Model Name（模型 ID）").size(11).color(FG_MUTED),
                text_input("deepseek-chat", &d.model)
                    .on_input(Msg::ModelNameChanged)
                    .padding([7, 10])
                    .size(12),
            ]
            .spacing(4),
            row![
                checkbox(d.enable_vision)
                    .label("开启多模态看图（发送截图给视觉模型，纯文本 DeepSeek 建议关闭）")
                    .on_toggle(Msg::ModelToggleVision)
                    .text_size(11.5),
            ],
            status_el,
            row![
                icon_pill_btn("测试连接", Msg::ModelTestConnection, false),
                space::horizontal(),
                button(text("保存并生效").size(12).color(Color::from_rgb8(9, 16, 14)))
                    .padding([7, 16])
                    .style(|_, _| button::Style {
                        background: Some(Background::Color(EMERALD)),
                        text_color: Color::from_rgb8(9, 16, 14),
                        border: Border {
                            radius: 7.0.into(),
                            ..Default::default()
                        },
                        ..Default::default()
                    })
                    .on_press(Msg::ModelSaveConfig),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        ]
        .spacing(12),
    )
    .padding(Padding::from([18, 22]))
    .width(Length::Fixed(560.0))
    .style(|_| container::Style {
        background: Some(Background::Color(BG_CARD)),
        border: Border {
            color: Color::from_rgba(1.0, 1.0, 1.0, 0.14),
            width: 1.0,
            radius: 12.0.into(),
        },
        ..Default::default()
    });

    container(card)
        .width(Length::Fill)
        .height(Length::Fill)
        .align_x(Alignment::Center)
        .align_y(Alignment::Center)
        .style(|_| container::Style {
            background: Some(Background::Color(Color::from_rgba(0.0, 0.0, 0.0, 0.66))),
            ..Default::default()
        })
        .into()
}

pub fn icon_pill_btn<'a>(label: &'a str, msg: Msg, active: bool) -> Element<'a, Msg> {
    button(
        text(label)
            .size(11.2)
            .color(if active { Color::from_rgb8(9, 16, 14) } else { FG_PRIMARY }),
    )
    .padding([4, 9])
    .style(move |_, _| button::Style {
        background: Some(Background::Color(if active { EMERALD } else { BG_CONTROL })),
        text_color: if active { Color::from_rgb8(9, 16, 14) } else { FG_PRIMARY },
        border: Border {
            radius: 6.0.into(),
            width: 1.0,
            color: if active {
                EMERALD_SOFT
            } else {
                Color::from_rgba(1.0, 1.0, 1.0, 0.10)
            },
        },
        ..Default::default()
    })
    .on_press(msg)
    .into()
}
