//! Built-in Mini QuickAgent side AI chat & Model Settings modal.
//!
//! Designed for full functional & visual parity with QuickAgent's built-in side AI chat
//! (`desktop-iced` `CodeChatDock` + `message_blocks` + `process_row` + `composer` in FlatInk dark theme):
//! - Persistent multi-session history (`+ 新建`, inline session switcher with search/filter/pin/delete)
//! - Rich Markdown rendering (headings, bold/italic/code, lists, blockquotes, GFM tables, fenced code blocks)
//! - Collapsible execution process (`思考过程` + tool-call traces) & one-click `复制`
//! - Pure-Paper elevated multi-line composer (`Enter` sends, `Shift+Enter` newline, attachments, model pill)

use std::collections::HashSet;

use iced::font::{Font, Weight};
use iced::keyboard::{Key, key::Named};
use iced::widget::{
    button, checkbox, column, container, opaque, row, scrollable, space, text, text_editor,
    text_input,
};
use iced::{Alignment, Background, Border, Color, Element, Length, Padding};
use qa_mini_agent::{
    ChatAttachment, ChatMessage, ChatRole, ChatSession, MiniModelConfig, ModelPresetKind,
    compact_relative_time,
};

use crate::gui::{Msg, PLATFORM_UI_FONT};
use crate::gui_markdown::{reasoning_summary_line, render_markdown, render_reasoning_markdown};
use crate::gui_panels::{BG_CANVAS, BG_CARD, BG_CONTROL, EMERALD, EMERALD_SOFT, FG_MUTED, FG_PRIMARY};

// ── QuickAgent FlatInk Dark Palette (exact parity with desktop-iced) ─────────
const BG_PAPER: Color = Color::from_rgb(0x12 as f32 / 255.0, 0x17 as f32 / 255.0, 0x16 as f32 / 255.0);
const BG_PANEL: Color = Color::from_rgb(0x16 as f32 / 255.0, 0x1C as f32 / 255.0, 0x1A as f32 / 255.0);
const BG_TINT: Color = Color::from_rgb(0x19 as f32 / 255.0, 0x22 as f32 / 255.0, 0x20 as f32 / 255.0);
const BG_TINT_HOVER: Color =
    Color::from_rgb(0x22 as f32 / 255.0, 0x2E as f32 / 255.0, 0x2B as f32 / 255.0);
const BG_USER: Color = Color::from_rgb(0x1B as f32 / 255.0, 0x2F as f32 / 255.0, 0x29 as f32 / 255.0);
const INK_1: Color = Color::from_rgb(0xEE as f32 / 255.0, 0xF3 as f32 / 255.0, 0xF1 as f32 / 255.0);
const INK_2: Color = Color::from_rgb(0xA5 as f32 / 255.0, 0xB4 as f32 / 255.0, 0xAF as f32 / 255.0);
const INK_3: Color = Color::from_rgb(0x78 as f32 / 255.0, 0x8A as f32 / 255.0, 0x84 as f32 / 255.0);
const INK_4: Color = Color::from_rgb(0x5A as f32 / 255.0, 0x6B as f32 / 255.0, 0x66 as f32 / 255.0);
const BRAND: Color = Color::from_rgb(0x29 as f32 / 255.0, 0xBE as f32 / 255.0, 0x8F as f32 / 255.0);
const BRAND_DEEP: Color =
    Color::from_rgb(0x5A as f32 / 255.0, 0xE0 as f32 / 255.0, 0xB5 as f32 / 255.0);
const BRAND_SOFT: Color =
    Color::from_rgb(0x1A as f32 / 255.0, 0x37 as f32 / 255.0, 0x2E as f32 / 255.0);
const BRAND_MIST: Color =
    Color::from_rgb(0x16 as f32 / 255.0, 0x29 as f32 / 255.0, 0x23 as f32 / 255.0);
const BRAND_INK: Color = Color::from_rgb(0x0C as f32 / 255.0, 0x14 as f32 / 255.0, 0x12 as f32 / 255.0);
const CORAL: Color = Color::from_rgb(0xF0 as f32 / 255.0, 0x82 as f32 / 255.0, 0x65 as f32 / 255.0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AiSessionScope {
    #[default]
    All,
    CurrentStudy,
}

pub struct MiniAiUiState<'a> {
    pub config: &'a MiniModelConfig,
    pub draft_config: &'a MiniModelConfig,
    pub sessions: &'a [ChatSession],
    pub active_session_id: Option<&'a str>,
    pub active_session_title: &'a str,
    pub sessions_open: bool,
    pub session_query: &'a str,
    pub session_scope: AiSessionScope,
    pub current_study_label: Option<&'a str>,
    pub messages: &'a [ChatMessage],
    pub expanded_processes: &'a HashSet<usize>,
    pub pending_attachments: &'a [ChatAttachment],
    pub editor: &'a text_editor::Content,
    pub input: &'a str,
    pub running: bool,
    pub drawer_width: f32,
    pub copy_toast: Option<&'a str>,
    pub reveal_key: bool,
    pub testing_conn: bool,
    pub fetching_models: bool,
    pub fetched_models: &'a [String],
    pub conn_status: Option<&'a (bool, String)>,
}

const QUICK_PROMPTS: &[(&str, &str)] = &[
    ("四联 MPR+3D", "帮我切换到 2x2 四联 MPR+3D 视图，并把 3D 设为胸廓前壁裁剪 25%"),
    ("肺窗看结节", "帮我切到肺窗并告诉我当前序列的层数、像素间距和窗宽窗位"),
    ("找并打开病例", "请先列出我选择的影像目录里有哪些 CT 病例，并帮我自动打开"),
    ("导出骨骼 STL", "帮我提取骨骼三维网格并导出为 quickdicom_bone.stl"),
];

fn bold_font() -> Font {
    Font {
        weight: Weight::Bold,
        ..PLATFORM_UI_FONT
    }
}

fn semibold_font() -> Font {
    Font {
        weight: Weight::Semibold,
        ..PLATFORM_UI_FONT
    }
}

fn flat_surface(bg: Color, radius: f32) -> container::Style {
    container::Style {
        background: Some(Background::Color(bg)),
        border: Border {
            color: Color::TRANSPARENT,
            width: 0.0,
            radius: radius.into(),
        },
        ..Default::default()
    }
}

fn flat_btn_style(
    bg: Color,
    hover_bg: Color,
    fg: Color,
    radius: f32,
) -> impl Fn(&iced::Theme, button::Status) -> button::Style {
    move |_, status| {
        let fill = match status {
            button::Status::Hovered | button::Status::Pressed => hover_bg,
            _ => bg,
        };
        button::Style {
            background: Some(Background::Color(fill)),
            text_color: fg,
            border: Border {
                color: Color::TRANSPARENT,
                width: 0.0,
                radius: radius.into(),
            },
            ..Default::default()
        }
    }
}

fn leaf_dot<'a>(size: f32, color: Color) -> Element<'a, Msg> {
    container(space().width(size).height(size))
        .style(move |_| container::Style {
            background: Some(Background::Color(color)),
            border: Border {
                radius: (size * 0.5).into(),
                ..Default::default()
            },
            ..Default::default()
        })
        .into()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let cleaned: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if cleaned.chars().count() > max_chars {
        format!(
            "{}…",
            cleaned
                .chars()
                .take(max_chars.saturating_sub(1))
                .collect::<String>()
        )
    } else {
        cleaned
    }
}

/// Embedded Mini QuickAgent view rendered seamlessly inside the unified Right Inspector Drawer,
/// styled identically to QuickAgent's built-in side AI chat (`CodeChatDock`).
pub fn view_ai_drawer_body<'a>(st: MiniAiUiState<'a>) -> Element<'a, Msg> {
    let is_wide = st.drawer_width >= 480.0;
    let content_w = (st.drawer_width - 28.0).max(240.0);

    // ── 1. Top Header Bar: [☰ 历史] [● AI 助手] [内网] ... [+ 新建] [⤢ 宽屏] ──
    let history_toggle = button(
        text("☰")
            .size(13.0)
            .color(if st.sessions_open { BRAND_DEEP } else { INK_2 })
            .align_x(Alignment::Center),
    )
    .width(Length::Fixed(28.0))
    .height(Length::Fixed(28.0))
    .padding([4, 0])
    .style(flat_btn_style(
        if st.sessions_open {
            BRAND_SOFT
        } else {
            Color::TRANSPARENT
        },
        BG_TINT_HOVER,
        INK_1,
        8.0,
    ))
    .on_press(Msg::AiToggleSessions);

    let intranet_badge: Element<'a, Msg> = if st.config.intranet_only {
        container(text("内网").size(10.0).color(BRAND_DEEP))
            .padding([2, 6])
            .style(|_| flat_surface(BRAND_SOFT, 999.0))
            .into()
    } else {
        space().width(0).into()
    };

    let new_chat_btn = button(
        text("+ 新建")
            .size(11.2)
            .font(semibold_font())
            .color(BRAND_DEEP),
    )
    .padding([4, 10])
    .style(flat_btn_style(BRAND_SOFT, BG_TINT_HOVER, BRAND_DEEP, 999.0))
    .on_press(Msg::AiNewSession);

    let width_toggle_btn = button(
        text(if is_wide { "⤡ 还原" } else { "⤢ 加宽" })
            .size(10.8)
            .color(INK_2),
    )
    .padding([4, 8])
    .style(flat_btn_style(Color::TRANSPARENT, BG_TINT_HOVER, INK_1, 8.0))
    .on_press(Msg::ToggleRightDrawerWide);

    let header = container(
        row![
            history_toggle,
            leaf_dot(8.0, BRAND),
            text("AI 助手").size(13.2).font(bold_font()).color(INK_1),
            intranet_badge,
            space::horizontal(),
            new_chat_btn,
            width_toggle_btn,
        ]
        .spacing(6)
        .align_y(Alignment::Center)
        .width(Length::Fill),
    )
    .padding([6, 12])
    .width(Length::Fill);

    // ── 2. Sub-bar: [💬 当前会话标题 ▾] ... [N 轮] [历史 N] ──────────────────
    let max_title_chars = ((st.drawer_width - 170.0) / 11.5).clamp(10.0, 28.0) as usize;
    let session_label = truncate_chars(st.active_session_title, max_title_chars);
    let session_pill = button(
        row![
            leaf_dot(5.5, if st.running { BRAND } else { BRAND_DEEP }),
            text(if session_label.is_empty() {
                "新对话".to_string()
            } else {
                session_label
            })
            .size(11.4)
            .font(semibold_font())
            .wrapping(text::Wrapping::None)
            .color(INK_2),
            text(if st.sessions_open { "▴" } else { "▾" })
                .size(10.5)
                .color(INK_3),
        ]
        .spacing(6)
        .align_y(Alignment::Center),
    )
    .padding([4, 10])
    .style(flat_btn_style(BG_PAPER, BG_TINT_HOVER, INK_1, 999.0))
    .on_press(Msg::AiToggleSessions);

    let turns = st
        .messages
        .iter()
        .filter(|m| m.role == ChatRole::User)
        .count();
    let history_count_pill = button(
        text(format!("历史 {}", st.sessions.len()))
            .size(10.6)
            .color(if st.sessions_open { BRAND_DEEP } else { INK_3 }),
    )
    .padding([4, 9])
    .style(flat_btn_style(
        if st.sessions_open {
            BRAND_SOFT
        } else {
            BG_PAPER
        },
        BG_TINT_HOVER,
        INK_2,
        999.0,
    ))
    .on_press(Msg::AiToggleSessions);

    let mut sub_row = row![session_pill, space::horizontal()]
        .spacing(6)
        .align_y(Alignment::Center)
        .width(Length::Fill);

    if let Some(toast) = st.copy_toast {
        sub_row = sub_row.push(
            container(text(toast).size(10.4).color(BRAND_DEEP))
                .padding([3, 8])
                .style(|_| flat_surface(BRAND_SOFT, 999.0)),
        );
    } else if turns > 0 {
        sub_row = sub_row.push(
            container(text(format!("{turns} 轮")).size(10.4).color(INK_3))
                .padding([3, 7])
                .style(|_| flat_surface(BG_PAPER, 999.0)),
        );
    }
    sub_row = sub_row.push(history_count_pill);

    let sub_bar = container(sub_row)
        .padding([2, 12])
        .width(Length::Fill);

    // ── 3. Center Body: Inline Session Switcher OR Transcript / Greeting ─────
    let center_body: Element<'a, Msg> = if st.sessions_open {
        view_session_switcher(&st)
    } else if st.messages.is_empty() && !st.running {
        view_empty_greeting()
    } else {
        view_chat_transcript(&st, content_w)
    };

    // ── 4. Pure-Paper Footer Composer ────────────────────────────────────────
    let footer = view_composer(&st);

    container(
        column![header, sub_bar, center_body, footer]
            .spacing(4)
            .width(Length::Fill)
            .height(Length::Fill),
    )
    .width(Length::Fill)
    .height(Length::Fill)
    .style(|_| flat_surface(BG_PANEL, 0.0))
    .into()
}

fn view_session_switcher<'a>(st: &MiniAiUiState<'a>) -> Element<'a, Msg> {
    let q = st.session_query.trim().to_lowercase();
    let cur_study = st.current_study_label;

    let scope_btn = |label: &'static str, target: AiSessionScope| {
        let active = st.session_scope == target;
        button(
            text(label)
                .size(11.0)
                .font(if active { bold_font() } else { semibold_font() })
                .color(if active { BRAND_DEEP } else { INK_3 }),
        )
        .padding([3, 9])
        .style(flat_btn_style(
            if active {
                BRAND_SOFT
            } else {
                Color::TRANSPARENT
            },
            BG_TINT_HOVER,
            INK_1,
            999.0,
        ))
        .on_press(Msg::AiSessionScopeChanged(target))
    };

    let filtered: Vec<&ChatSession> = st
        .sessions
        .iter()
        .filter(|s| match st.session_scope {
            AiSessionScope::All => true,
            AiSessionScope::CurrentStudy => cur_study
                .is_none_or(|label| s.study_label.as_deref() == Some(label)),
        })
        .filter(|s| {
            if q.is_empty() {
                return true;
            }
            s.title.to_lowercase().contains(&q)
                || s.study_label
                    .as_deref()
                    .unwrap_or("")
                    .to_lowercase()
                    .contains(&q)
                || s.messages
                    .iter()
                    .any(|m| m.content.to_lowercase().contains(&q))
        })
        .collect();

    let mut list = column![].spacing(5).width(Length::Fill);
    if filtered.is_empty() {
        list = list.push(
            container(
                text(if st.sessions.is_empty() {
                    "暂无历史对话，发送一条消息或点击「+ 新建」即可开始。"
                } else {
                    "没有找到匹配的历史会话"
                })
                .size(11.8)
                .color(INK_3),
            )
            .padding([18, 8]),
        );
    } else {
        for sess in filtered {
            let is_cur = st.active_session_id == Some(sess.id.as_str());
            let title = truncate_chars(sess.display_title(), 26);
            let rel = compact_relative_time(sess.updated_at_ms.max(sess.created_at_ms));
            let turns = sess.user_turn_count();
            let meta = match sess.study_label.as_deref().filter(|s| !s.is_empty()) {
                Some(study) => format!("{rel} · {turns} 轮 · {}", truncate_chars(study, 16)),
                None => format!("{rel} · {turns} 轮"),
            };

            let select_btn = button(
                column![
                    row![
                        leaf_dot(5.5, if is_cur { BRAND } else { INK_4 }),
                        text(title)
                            .size(12.0)
                            .font(if is_cur { bold_font() } else { PLATFORM_UI_FONT })
                            .color(if is_cur { INK_1 } else { INK_2 }),
                    ]
                    .spacing(6)
                    .align_y(Alignment::Center),
                    text(meta).size(10.4).color(INK_3),
                ]
                .spacing(2)
                .width(Length::Fill),
            )
            .width(Length::Fill)
            .padding([7, 10])
            .style(flat_btn_style(
                if is_cur { BRAND_MIST } else { BG_PAPER },
                BG_TINT_HOVER,
                INK_1,
                10.0,
            ))
            .on_press(Msg::AiSelectSession(sess.id.clone()));

            let pin_btn = button(
                text(if sess.pinned { "★" } else { "☆" })
                    .size(12.0)
                    .color(if sess.pinned { BRAND } else { INK_4 })
                    .align_x(Alignment::Center),
            )
            .width(Length::Fixed(26.0))
            .height(Length::Fixed(26.0))
            .padding([3, 0])
            .style(flat_btn_style(
                if sess.pinned {
                    BRAND_SOFT
                } else {
                    Color::TRANSPARENT
                },
                BG_TINT_HOVER,
                INK_1,
                7.0,
            ))
            .on_press(Msg::AiTogglePinSession(sess.id.clone()));

            let del_btn = button(
                text("×")
                    .size(13.0)
                    .color(INK_4)
                    .align_x(Alignment::Center),
            )
            .width(Length::Fixed(26.0))
            .height(Length::Fixed(26.0))
            .padding([2, 0])
            .style(flat_btn_style(Color::TRANSPARENT, BG_TINT_HOVER, CORAL, 7.0))
            .on_press(Msg::AiDeleteSession(sess.id.clone()));

            list = list.push(
                row![select_btn, pin_btn, del_btn]
                    .spacing(4)
                    .align_y(Alignment::Center)
                    .width(Length::Fill),
            );
        }
    }

    let search_bar = row![
        container(
            text_input("搜索历史会话…", st.session_query)
                .on_input(Msg::AiSessionQueryChanged)
                .size(11.8)
                .padding([6, 10])
                .style(|_, _| text_input::Style {
                    background: Background::Color(Color::TRANSPARENT),
                    border: Border::default(),
                    icon: INK_3,
                    placeholder: INK_3,
                    value: INK_1,
                    selection: BRAND_SOFT,
                }),
        )
        .width(Length::Fill)
        .style(|_| flat_surface(BG_PAPER, 10.0)),
        button(
            text("+ 新建")
                .size(11.4)
                .font(semibold_font())
                .color(BRAND_DEEP),
        )
        .padding([6, 10])
        .style(flat_btn_style(BRAND_SOFT, BG_TINT_HOVER, BRAND_DEEP, 10.0))
        .on_press(Msg::AiNewSession),
    ]
    .spacing(6)
    .align_y(Alignment::Center);

    let mut scope_row = row![scope_btn("全部", AiSessionScope::All)].spacing(4);
    if cur_study.is_some() {
        scope_row = scope_row.push(scope_btn("当前病例", AiSessionScope::CurrentStudy));
    }

    container(
        column![
            search_bar,
            scope_row,
            scrollable(list).width(Length::Fill).height(Length::Fill),
        ]
        .spacing(8)
        .height(Length::Fill),
    )
    .width(Length::Fill)
    .height(Length::Fill)
    .padding([6, 12])
    .into()
}

fn view_empty_greeting<'a>() -> Element<'a, Msg> {
    let mut chip_row1 = row![].spacing(6);
    let mut chip_row2 = row![].spacing(6);
    for (i, &(label, prompt)) in QUICK_PROMPTS.iter().enumerate() {
        let chip = button(text(label).size(11.0).color(BRAND_DEEP))
            .padding([5, 10])
            .style(flat_btn_style(BRAND_MIST, BRAND_SOFT, BRAND_DEEP, 999.0))
            .on_press(Msg::AiSendPrompt(prompt.to_string()));
        if i < 2 {
            chip_row1 = chip_row1.push(chip);
        } else {
            chip_row2 = chip_row2.push(chip);
        }
    }

    let greeting_card = container(
        column![
            row![
                leaf_dot(10.0, BRAND),
                text("你好！我是 QuickAgent 医疗影像助手")
                    .size(13.8)
                    .font(bold_font())
                    .color(INK_1),
            ]
            .spacing(8)
            .align_y(Alignment::Center),
            text("可直接围绕当前 CT 病例与病灶定量提问、上传既往 Word/PDF/图片报告做对照，或让我自动操作肺窗、切片与 3D 模型。所有对话自动保存，随时切换历史会话继续上下文。")
                .size(11.8)
                .line_height(1.5)
                .color(INK_2),
            column![chip_row1, chip_row2].spacing(6),
        ]
        .spacing(10),
    )
    .width(Length::Fill)
    .padding(14)
    .style(|_| flat_surface(BG_PAPER, 14.0));

    container(greeting_card)
        .width(Length::Fill)
        .height(Length::Fill)
        .padding([8, 12])
        .into()
}

fn view_chat_transcript<'a>(st: &MiniAiUiState<'a>, content_w: f32) -> Element<'a, Msg> {
    let mut feed = column![]
        .spacing(14)
        .width(Length::Fill)
        .padding(Padding {
            top: 6.0,
            right: 12.0,
            bottom: 12.0,
            left: 12.0,
        });

    let user_max_w = (content_w * 0.86).max(200.0).min(content_w);

    for (idx, msg) in st.messages.iter().enumerate() {
        if msg.role == ChatRole::User {
            // Right-aligned elevated Pure-Paper user bubble (exact `view_conversation_user` style)
            let mut ucol = column![].spacing(6);
            if !msg.attachments.is_empty() {
                let mut att_col = column![].spacing(4);
                for label in &msg.attachments {
                    att_col = att_col.push(
                        container(text(label.clone()).size(10.5).color(BRAND_DEEP))
                            .padding([3, 7])
                            .style(|_| flat_surface(BG_PAPER, 6.0)),
                    );
                }
                ucol = ucol.push(att_col);
            }
            if !msg.content.trim().is_empty() {
                ucol = ucol.push(
                    text(msg.content.clone())
                        .size(12.4)
                        .line_height(1.5)
                        .wrapping(text::Wrapping::WordOrGlyph)
                        .color(INK_1),
                );
            }

            let bubble = container(ucol)
                .padding([10, 14])
                .max_width(user_max_w)
                .style(|_| flat_surface(BG_USER, 14.0));

            let copy_user_btn = button(text("复制").size(10.2).color(INK_3))
                .padding([2, 6])
                .style(flat_btn_style(Color::TRANSPARENT, BG_TINT, INK_1, 6.0))
                .on_press(Msg::CopyText(msg.content.clone(), "已复制消息内容".into()));

            let user_stack = column![bubble, copy_user_btn]
                .spacing(3)
                .align_x(Alignment::End);

            feed = feed.push(
                container(user_stack)
                    .width(Length::Fill)
                    .align_x(Alignment::End),
            );
        } else {
            // Borderless Pure-Paper Assistant turn (matching `message_blocks.rs` + `process_row.rs`)
            let mut acol = column![].spacing(8).width(Length::Fill);

            let has_reasoning = msg
                .reasoning
                .as_deref()
                .is_some_and(|r| !r.trim().is_empty());
            let has_tools = !msg.tools.is_empty();
            if has_reasoning || has_tools {
                let open = st.expanded_processes.contains(&idx);
                let step_count = msg.tools.len();
                let summary = if let Some(last_tool) = msg.tools.last() {
                    if last_tool.args_preview.is_empty() {
                        format!("调用 {}", last_tool.name)
                    } else {
                        format!(
                            "{} · {}",
                            last_tool.name,
                            truncate_chars(&last_tool.args_preview, 34)
                        )
                    }
                } else if let Some(r) = msg.reasoning.as_deref().and_then(reasoning_summary_line) {
                    truncate_chars(&r, 42)
                } else {
                    "思考与执行过程".to_string()
                };

                let mut proc_row = row![
                    container(leaf_dot(6.0, if open { BRAND } else { INK_4 })).padding(Padding {
                        top: 5.0,
                        ..Padding::ZERO
                    }),
                    text(summary)
                        .size(11.4)
                        .font(semibold_font())
                        .wrapping(text::Wrapping::WordOrGlyph)
                        .color(INK_2),
                ]
                .spacing(7)
                .align_y(Alignment::Start);

                if step_count > 0 {
                    proc_row = proc_row.push(
                        text(format!("· 共 {step_count} 步"))
                            .size(10.5)
                            .font(Font::MONOSPACE)
                            .color(INK_3),
                    );
                }
                proc_row = proc_row.push(
                    text(if open { "▴" } else { "▾" })
                        .size(10.8)
                        .color(INK_3),
                );

                acol = acol.push(
                    button(proc_row)
                        .padding([3, 6])
                        .style(flat_btn_style(Color::TRANSPARENT, BG_TINT, INK_1, 7.0))
                        .on_press(Msg::AiToggleProcess(idx)),
                );

                if open {
                    let mut detail_col = column![].spacing(6).width(Length::Fill);
                    if let Some(ref reasoning) = msg.reasoning
                        && !reasoning.trim().is_empty()
                    {
                        detail_col = detail_col.push(
                            container(render_reasoning_markdown(reasoning))
                                .padding([6, 10])
                                .width(Length::Fill)
                                .style(|_| container::Style {
                                    background: Some(Background::Color(BG_PAPER)),
                                    border: Border {
                                        color: Color::from_rgba(1.0, 1.0, 1.0, 0.06),
                                        width: 1.0,
                                        radius: 8.0.into(),
                                    },
                                    ..Default::default()
                                }),
                        );
                    }
                    if !msg.tools.is_empty() {
                        let mut tools_col = column![].spacing(4).width(Length::Fill);
                        for tr in &msg.tools {
                            let dot_c = if tr.ok { BRAND } else { CORAL };
                            let sym = if tr.ok { "✓" } else { "✕" };
                            tools_col = tools_col.push(
                                container(
                                    column![
                                        row![
                                            text(sym).size(10.6).color(dot_c),
                                            text(tr.name.clone())
                                                .size(11.0)
                                                .font(Font::MONOSPACE)
                                                .color(INK_1),
                                        ]
                                        .spacing(6)
                                        .align_y(Alignment::Center),
                                        text(format!(
                                            "{} → {}",
                                            truncate_chars(&tr.args_preview, 60),
                                            truncate_chars(&tr.result_preview, 72)
                                        ))
                                        .size(10.4)
                                        .wrapping(text::Wrapping::WordOrGlyph)
                                        .color(INK_3),
                                    ]
                                    .spacing(2),
                                )
                                .padding([5, 8])
                                .width(Length::Fill)
                                .style(|_| flat_surface(BG_PAPER, 7.0)),
                            );
                        }
                        detail_col = detail_col.push(tools_col);
                    }
                    acol = acol.push(
                        container(detail_col).padding(Padding {
                            left: 12.0,
                            ..Padding::ZERO
                        }),
                    );
                }
            }

            // Full Rich Markdown Body!
            acol = acol.push(render_markdown(&msg.content));

            // Footer action row: [复制] + duration badge
            let mut footer = row![
                button(text("复制").size(10.5).color(INK_3))
                    .padding([3, 7])
                    .style(flat_btn_style(Color::TRANSPARENT, BG_TINT, INK_1, 6.0))
                    .on_press(Msg::CopyText(msg.content.clone(), "已复制助手回复".into())),
            ]
            .spacing(10)
            .align_y(Alignment::Center);

            if let Some(ms) = msg.elapsed_ms
                && ms > 0
            {
                let dur = if ms >= 1000 {
                    format!("{:.1}s", ms as f64 / 1000.0)
                } else {
                    format!("{ms}ms")
                };
                footer = footer.push(
                    text(format!("用时 {dur}"))
                        .size(10.4)
                        .font(Font::MONOSPACE)
                        .color(INK_4),
                );
            }
            acol = acol.push(footer);

            feed = feed.push(acol);
        }
    }

    if st.running {
        feed = feed.push(
            row![
                leaf_dot(6.5, BRAND),
                text("正在分析并操作阅片视口…")
                    .size(11.6)
                    .font(semibold_font())
                    .color(BRAND_DEEP),
            ]
            .spacing(7)
            .align_y(Alignment::Center),
        );
    }

    scrollable(feed)
        .anchor_bottom()
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
}

fn view_composer<'a>(st: &MiniAiUiState<'a>) -> Element<'a, Msg> {
    let has_payload = !st.input.trim().is_empty() || !st.pending_attachments.is_empty();

    let mut stack_col = column![].spacing(6).width(Length::Fill);

    // Active clinical study context chip (matching `view_studio_context_chip` in `code_chat.rs`)
    if let Some(study) = st.current_study_label
        && !study.trim().is_empty()
    {
        let max_chars = ((st.drawer_width - 110.0) / 10.0).clamp(14.0, 42.0) as usize;
        stack_col = stack_col.push(
            container(
                row![
                    leaf_dot(5.5, BRAND),
                    text(format!("医学工作台 · {}", truncate_chars(study, max_chars)))
                        .size(10.8)
                        .font(semibold_font())
                        .wrapping(text::Wrapping::None)
                        .color(BRAND_DEEP),
                ]
                .spacing(6)
                .align_y(Alignment::Center),
            )
            .padding([4, 10])
            .style(|_| flat_surface(BRAND_MIST, 999.0)),
        );
    }

    let mut card_inner = column![].spacing(7).width(Length::Fill);

    // Pending uploaded attachments
    if !st.pending_attachments.is_empty() {
        let mut att_list = column![].spacing(4).width(Length::Fill);
        for (idx, att) in st.pending_attachments.iter().enumerate() {
            let chip = container(
                row![
                    text(att.chip_label()).size(10.6).color(BRAND_DEEP),
                    text(format!("· {}", att.summary)).size(9.8).color(INK_3),
                    space::horizontal(),
                    button(text("×").size(11.5).color(INK_3))
                        .padding([0, 5])
                        .style(flat_btn_style(Color::TRANSPARENT, BG_TINT_HOVER, INK_1, 5.0))
                        .on_press(Msg::AiRemoveAttachment(idx)),
                ]
                .spacing(5)
                .align_y(Alignment::Center)
                .width(Length::Fill),
            )
            .padding([4, 8])
            .width(Length::Fill)
            .style(|_| flat_surface(BRAND_MIST, 8.0));
            att_list = att_list.push(chip);
        }
        card_inner = card_inner.push(att_list);
    }

    // Multi-line Pure-Paper text_editor (Enter sends, Shift+Enter newline)
    let editor = text_editor(st.editor)
        .placeholder("发指令、上传报告/图片，或让 AI 自动打开病例… (Enter 发送)")
        .on_action(Msg::AiEditorAction)
        .key_binding(|key_press| {
            let mods = key_press.modifiers;
            if matches!(key_press.key, Key::Named(Named::Enter)) {
                if mods.shift() {
                    return Some(text_editor::Binding::Enter);
                }
                if !mods.command() && !mods.alt() && !mods.control() {
                    return Some(text_editor::Binding::Custom(Msg::AiSendInput));
                }
            }
            text_editor::Binding::from_key_press(key_press)
        })
        .min_height(38.0)
        .max_height(126.0)
        .size(12.4)
        .padding([4, 2])
        .style(|_, _| text_editor::Style {
            background: Background::Color(Color::TRANSPARENT),
            border: Border {
                color: Color::TRANSPARENT,
                width: 0.0,
                radius: 0.0.into(),
            },
            placeholder: INK_3,
            value: INK_1,
            selection: BRAND_SOFT,
        });

    card_inner = card_inner.push(editor);

    // Bottom composer toolbar: [+ 图/文档] [+ 影像] ... [⚙ model] [↑ / ■]
    let tool_btn = |label: &'static str, msg: Msg| {
        button(text(label).size(10.8).color(INK_2))
            .padding([4, 8])
            .style(flat_btn_style(BG_TINT, BG_TINT_HOVER, INK_1, 8.0))
            .on_press(msg)
    };

    let model_short = truncate_chars(
        if st.config.model.trim().is_empty() {
            "配置模型"
        } else {
            st.config.model.trim()
        },
        if st.drawer_width >= 440.0 { 22 } else { 13 },
    );
    let model_pill = button(
        row![
            leaf_dot(
                5.5,
                if st.config.enable_vision {
                    BRAND
                } else {
                    INK_3
                }
            ),
            text(model_short)
                .size(10.6)
                .wrapping(text::Wrapping::None)
                .color(INK_2),
            text("▾").size(9.5).color(INK_3),
        ]
        .spacing(5)
        .align_y(Alignment::Center),
    )
    .padding([4, 8])
    .style(flat_btn_style(Color::TRANSPARENT, BG_TINT_HOVER, INK_1, 8.0))
    .on_press(Msg::ToggleModelSettings);

    let send_btn: Element<'a, Msg> = if st.running {
        button(
            text("■")
                .size(12.0)
                .color(Color::WHITE)
                .align_x(Alignment::Center),
        )
        .width(Length::Fixed(30.0))
        .height(Length::Fixed(30.0))
        .padding([6, 0])
        .style(flat_btn_style(CORAL, Color::from_rgb8(0xDC, 0x26, 0x26), Color::WHITE, 10.0))
        .on_press(Msg::AiStop)
        .into()
    } else if has_payload {
        button(
            text("↑")
                .size(14.5)
                .font(bold_font())
                .color(BRAND_INK)
                .align_x(Alignment::Center),
        )
        .width(Length::Fixed(30.0))
        .height(Length::Fixed(30.0))
        .padding([4, 0])
        .style(flat_btn_style(BRAND, BRAND_DEEP, BRAND_INK, 10.0))
        .on_press(Msg::AiSendInput)
        .into()
    } else {
        container(
            text("↑")
                .size(14.5)
                .font(bold_font())
                .color(INK_3)
                .align_x(Alignment::Center),
        )
        .width(Length::Fixed(30.0))
        .height(Length::Fixed(30.0))
        .align_x(Alignment::Center)
        .align_y(Alignment::Center)
        .style(|_| flat_surface(BG_TINT_HOVER, 10.0))
        .into()
    };

    let toolbar = row![
        tool_btn("+ 图/文档", Msg::AiPickFiles),
        tool_btn("+ 影像", Msg::AiPickFolder),
        space::horizontal(),
        model_pill,
        send_btn,
    ]
    .spacing(5)
    .align_y(Alignment::Center)
    .width(Length::Fill);

    card_inner = card_inner.push(toolbar);

    let composer_card = container(card_inner)
        .padding([10, 12])
        .width(Length::Fill)
        .style(move |_| container::Style {
            background: Some(Background::Color(BG_PAPER)),
            border: Border {
                color: if has_payload {
                    Color::from_rgba8(0x29, 0xBE, 0x8F, 0.45)
                } else {
                    Color::from_rgba(1.0, 1.0, 1.0, 0.08)
                },
                width: 1.0,
                radius: 16.0.into(),
            },
            ..Default::default()
        });

    stack_col = stack_col.push(composer_card);

    container(stack_col)
        .padding(Padding {
            top: 4.0,
            right: 12.0,
            bottom: 12.0,
            left: 12.0,
        })
        .width(Length::Fill)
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

    let status_el: Element<'a, Msg> = if st.fetching_models {
        text("正在从接口获取可用模型列表…")
            .size(11.5)
            .color(EMERALD_SOFT)
            .into()
    } else if st.testing_conn {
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

    let fetched_models_el: Element<'a, Msg> = if st.fetched_models.is_empty() {
        space().height(0).into()
    } else {
        let mut grid = column![
            text(format!(
                "已获取 {} 个可用模型（点击即可选用）：",
                st.fetched_models.len()
            ))
            .size(10.5)
            .color(EMERALD_SOFT)
        ]
        .spacing(5);
        for chunk in st.fetched_models.chunks(3) {
            let mut r = row![].spacing(6);
            for id in chunk {
                let active = d.model.trim() == id.as_str();
                r = r.push(icon_pill_btn(
                    id.as_str(),
                    Msg::ModelPickFetched(id.clone()),
                    active,
                ));
            }
            grid = grid.push(r);
        }
        container(grid)
            .padding([7, 9])
            .width(Length::Fill)
            .style(|_| container::Style {
                background: Some(Background::Color(BG_CANVAS)),
                border: Border {
                    radius: 8.0.into(),
                    width: 1.0,
                    color: Color::from_rgba8(16, 185, 129, 0.25),
                },
                ..Default::default()
            })
            .into()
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
            text("快速切换预设（配置仅保存于本机）：")
                .size(11.5)
                .color(FG_MUTED),
            column![presets_row1, presets_row2].spacing(6),
            column![
                text("API Base URL（OpenAI 兼容，如 http://公司内网/v1 或 https://api.deepseek.com/v1）")
                    .size(11)
                    .color(FG_MUTED),
                text_input("https://api.deepseek.com/v1", &d.base_url)
                    .on_input(Msg::ModelBaseUrlChanged)
                    .padding([8, 11])
                    .size(12)
                    .style(modal_input_style),
            ]
            .spacing(4),
            column![
                row![
                    text("API Key（本地 Ollama / 免密内网可留空）")
                        .size(11)
                        .color(FG_MUTED),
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
                    .padding([8, 11])
                    .size(12)
                    .style(modal_input_style),
            ]
            .spacing(4),
            column![
                row![
                    text("Model Name（模型 ID）").size(11).color(FG_MUTED),
                    space::horizontal(),
                    icon_pill_btn(
                        if st.fetching_models { "获取中…" } else { "获取模型" },
                        Msg::ModelFetchList,
                        !st.fetched_models.is_empty() || d.model.trim().is_empty(),
                    ),
                ]
                .align_y(Alignment::Center),
                text_input("deepseek-chat", &d.model)
                    .on_input(Msg::ModelNameChanged)
                    .padding([8, 11])
                    .size(12)
                    .style(modal_input_style),
                fetched_models_el,
            ]
            .spacing(5),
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

    opaque(
        container(card)
            .width(Length::Fill)
            .height(Length::Fill)
            .align_x(Alignment::Center)
            .align_y(Alignment::Center)
            .style(|_| container::Style {
                background: Some(Background::Color(Color::from_rgba(0.0, 0.0, 0.0, 0.66))),
                ..Default::default()
            }),
    )
    .into()
}

fn modal_input_style(_theme: &iced::Theme, status: text_input::Status) -> text_input::Style {
    let border_col = match status {
        text_input::Status::Focused { .. } => EMERALD,
        text_input::Status::Hovered => Color::from_rgba(1.0, 1.0, 1.0, 0.22),
        _ => Color::from_rgba(1.0, 1.0, 1.0, 0.10),
    };
    text_input::Style {
        background: Background::Color(BG_CANVAS),
        border: Border {
            color: border_col,
            width: 1.0,
            radius: 8.0.into(),
        },
        icon: FG_MUTED,
        placeholder: Color::from_rgb8(96, 106, 122),
        value: FG_PRIMARY,
        selection: Color::from_rgba8(16, 185, 129, 0.35),
    }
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
