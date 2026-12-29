//! Built-in Mini QuickAgent right sidebar & Model Settings modal for QuickDICOM GUI.
//! Dedicated exclusively to medical imaging operations with built-in company DeepSeek preset support.

use iced::widget::{
    button, checkbox, column, container, row, scrollable, space, text, text_input,
};
use iced::{Alignment, Background, Border, Color, Element, Length, Padding};
use qa_mini_agent::{ChatMessage, ChatRole, MiniModelConfig, ModelPresetKind};

use crate::gui::Msg;

pub struct MiniAiUiState<'a> {
    pub config: &'a MiniModelConfig,
    pub draft_config: &'a MiniModelConfig,
    pub messages: &'a [ChatMessage],
    pub input: &'a str,
    pub running: bool,
    pub reveal_key: bool,
    pub testing_conn: bool,
    pub conn_status: Option<&'a (bool, String)>,
}

const QUICK_PROMPTS: &[(&str, &str)] = &[
    ("四联 MPR+3D", "帮我切换到 2x2 四联 MPR+3D 视图，并把 3D 设为胸廓前壁裁剪 25%"),
    ("肺窗看结节", "帮我切到肺窗并告诉我当前序列的层数、像素间距和窗宽窗位"),
    ("骨骼 3D 视图", "把 3D 容积视图切换为骨骼预设，稍微斜角展示肋骨与脊柱"),
    ("导出骨骼 STL", "帮我提取骨骼三维网格并导出为 quickdicom_bone.stl"),
];

pub fn view_ai_sidebar<'a>(st: MiniAiUiState<'a>) -> Element<'a, Msg> {
    let bg_panel = Color::from_rgb8(15, 23, 36);
    let bg_card = Color::from_rgb8(23, 33, 50);
    let accent = Color::from_rgb8(29, 158, 117);
    let fg_main = Color::from_rgb8(226, 232, 240);
    let fg_muted = Color::from_rgb8(148, 163, 184);

    let intranet_badge: Element<'a, Msg> = if st.config.intranet_only {
        container(
            text("公司内网")
                .size(10)
                .color(Color::from_rgb8(125, 211, 252)),
        )
        .padding([2, 6])
        .style(|_| container::Style {
            background: Some(Background::Color(Color::from_rgba8(14, 165, 233, 0.16))),
            border: Border {
                radius: 5.0.into(),
                width: 1.0,
                color: Color::from_rgba8(56, 189, 248, 0.35),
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
                    text("Mini QuickAgent").size(13).color(fg_main),
                    intranet_badge,
                ]
                .spacing(6)
                .align_y(Alignment::Center),
                text(format!("{} · {}", st.config.display_name, st.config.model))
                    .size(10.5)
                    .color(fg_muted),
            ]
            .spacing(2)
            .width(Length::Fill),
            icon_pill_btn("⚙ 模型", Msg::ToggleModelSettings, false),
            icon_pill_btn("清空", Msg::AiClearChat, false),
        ]
        .spacing(6)
        .align_y(Alignment::Center),
    )
    .padding([10, 12])
    .width(Length::Fill)
    .style(move |_| container::Style {
        background: Some(Background::Color(Color::from_rgb8(19, 28, 44))),
        border: Border {
            color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
            width: 0.0,
            radius: 0.0.into(),
        },
        ..Default::default()
    });

    // Quick clinical action chips
    let mut chip_row1 = row![].spacing(6);
    let mut chip_row2 = row![].spacing(6);
    for (i, &(label, prompt)) in QUICK_PROMPTS.iter().enumerate() {
        let chip = button(text(label).size(11).color(Color::from_rgb8(167, 243, 208)))
            .padding([4, 8])
            .style(|_, _| button::Style {
                background: Some(Background::Color(Color::from_rgba8(16, 185, 129, 0.12))),
                text_color: Color::from_rgb8(167, 243, 208),
                border: Border {
                    radius: 7.0.into(),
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
        .padding([8, 12])
        .width(Length::Fill);

    // Chat timeline
    let mut feed = column![].spacing(8).width(Length::Fill).padding([4, 12]);
    if st.messages.is_empty() {
        feed = feed.push(
            container(
                column![
                    text("专属医疗影像 AI 助手已就绪").size(12.5).color(fg_main),
                    text("只服务于 QuickDICOM，不触碰外部系统文件。可直接说：\n• 「切到肺窗并打开四联 MPR+3D」\n• 「把 3D 胸廓前壁裁剪 30%」\n• 「导出骨骼 STL 模型用于 3D 打印」")
                        .size(11.2)
                        .line_height(1.45)
                        .color(fg_muted),
                ]
                .spacing(6),
            )
            .padding(10)
            .width(Length::Fill)
            .style(move |_| container::Style {
                background: Some(Background::Color(bg_card)),
                border: Border {
                    radius: 9.0.into(),
                    width: 1.0,
                    color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
                },
                ..Default::default()
            }),
        );
    } else {
        for msg in st.messages {
            let is_user = msg.role == ChatRole::User;
            let mut bubble_col = column![].spacing(5).width(Length::Fill);
            if !msg.tools.is_empty() {
                let mut tool_col = column![].spacing(3);
                for tr in &msg.tools {
                    let dot = if tr.ok { "✓" } else { "✕" };
                    let col_t = if tr.ok {
                        Color::from_rgb8(110, 231, 183)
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
                            background: Some(Background::Color(Color::from_rgb8(12, 19, 31))),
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
                    .size(12)
                    .line_height(1.45)
                    .color(if is_user { Color::WHITE } else { fg_main }),
            );
            let bubble_bg = if is_user {
                Color::from_rgb8(20, 118, 88)
            } else {
                bg_card
            };
            feed = feed.push(
                container(bubble_col)
                    .padding([8, 10])
                    .width(Length::Fill)
                    .style(move |_| container::Style {
                        background: Some(Background::Color(bubble_bg)),
                        border: Border {
                            radius: 9.0.into(),
                            width: 1.0,
                            color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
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
                    .size(11.5)
                    .color(Color::from_rgb8(125, 211, 252)),
            )
            .padding([6, 10])
            .width(Length::Fill),
        );
    }

    let scroll = scrollable(feed)
        .width(Length::Fill)
        .height(Length::Fill);

    // Input composer
    let action_btn = if st.running {
        button(text("停止").size(12).color(Color::WHITE))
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
        button(text("发送").size(12).color(Color::WHITE))
            .padding([7, 12])
            .style(move |_, _| button::Style {
                background: Some(Background::Color(accent)),
                text_color: Color::WHITE,
                border: Border {
                    radius: 7.0.into(),
                    ..Default::default()
                },
                ..Default::default()
            })
            .on_press(Msg::AiSendInput)
    };

    let composer = container(
        row![
            text_input("输入指令操控影像，回车发送…", st.input)
                .on_input(Msg::AiInputChanged)
                .on_submit(Msg::AiSendInput)
                .padding([7, 10])
                .size(12)
                .width(Length::Fill),
            action_btn,
        ]
        .spacing(6)
        .align_y(Alignment::Center),
    )
    .padding([10, 12])
    .width(Length::Fill)
    .style(|_| container::Style {
        background: Some(Background::Color(Color::from_rgb8(19, 28, 44))),
        ..Default::default()
    });

    container(column![header, chips, scroll, composer].height(Length::Fill))
        .width(Length::Fixed(330.0))
        .height(Length::Fill)
        .style(move |_| container::Style {
            background: Some(Background::Color(bg_panel)),
            border: Border {
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.10),
                width: 1.0,
                radius: 0.0.into(),
            },
            ..Default::default()
        })
        .into()
}

pub fn view_model_settings_modal<'a>(st: MiniAiUiState<'a>) -> Element<'a, Msg> {
    let d = st.draft_config;
    let fg_main = Color::from_rgb8(241, 245, 249);
    let fg_muted = Color::from_rgb8(148, 163, 184);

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
            .color(Color::from_rgb8(125, 211, 252))
            .into()
    } else if let Some((ok, msg)) = st.conn_status {
        text(msg.clone())
            .size(11.5)
            .color(if *ok {
                Color::from_rgb8(110, 231, 183)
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
                text("Mini QuickAgent · 模型设置").size(15).color(fg_main),
                space::horizontal(),
                icon_pill_btn("从本机 QuickAgent 导入 DeepSeek", Msg::ModelImportQuickAgent, false),
                icon_pill_btn("关闭", Msg::ToggleModelSettings, false),
            ]
            .spacing(8)
            .align_y(Alignment::Center),
            text("快速切换预设（配置仅保存于本机）：").size(11.5).color(fg_muted),
            column![presets_row1, presets_row2].spacing(6),
            column![
                text("API Base URL（OpenAI 兼容，如 http://公司内网/v1 或 https://api.deepseek.com/v1）")
                    .size(11)
                    .color(fg_muted),
                text_input("https://api.deepseek.com/v1", &d.base_url)
                    .on_input(Msg::ModelBaseUrlChanged)
                    .padding([7, 10])
                    .size(12),
            ]
            .spacing(4),
            column![
                row![
                    text("API Key（本地 Ollama / 免密内网可留空）").size(11).color(fg_muted),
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
                text("Model Name（模型 ID）").size(11).color(fg_muted),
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
                button(text("保存并生效").size(12).color(Color::WHITE))
                    .padding([7, 16])
                    .style(|_, _| button::Style {
                        background: Some(Background::Color(Color::from_rgb8(29, 158, 117))),
                        text_color: Color::WHITE,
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
        background: Some(Background::Color(Color::from_rgb8(17, 24, 39))),
        border: Border {
            color: Color::from_rgba(1.0, 1.0, 1.0, 0.16),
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
            background: Some(Background::Color(Color::from_rgba(0.0, 0.0, 0.0, 0.62))),
            ..Default::default()
        })
        .into()
}

pub fn icon_pill_btn<'a>(label: &'a str, msg: Msg, active: bool) -> Element<'a, Msg> {
    button(text(label).size(11.2).color(Color::WHITE))
        .padding([4, 9])
        .style(move |_, _| button::Style {
            background: Some(Background::Color(if active {
                Color::from_rgb8(29, 158, 117)
            } else {
                Color::from_rgb8(30, 41, 59)
            })),
            text_color: Color::WHITE,
            border: Border {
                radius: 6.0.into(),
                width: 1.0,
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.12),
            },
            ..Default::default()
        })
        .on_press(msg)
        .into()
}
