//! Built-in Mini QuickAgent side AI chat & Model Settings modal.
//!
//! Directly reuses QuickAgent's shared `qa-iced-ai-dock` UI crate (`view_ai_dock` + GFM/LaTeX
//! Markdown renderer + QuickAgent Q brand mark + 2.5D clay/Material file icons) so standalone
//! `QuickDICOM` shares the exact same side AI chat experience as QuickAgent itself.

use std::collections::HashSet;
use std::path::PathBuf;

use iced::widget::{
    button, checkbox, column, container, opaque, row, space, text, text_editor, text_input,
};
use iced::{Alignment, Background, Border, Color, Element, Length, Padding};
use qa_iced_ai_dock::{
    AiDockAttachment, AiDockEvent, AiDockMessage, AiDockQuickPrompt, AiDockRole, AiDockSession,
    AiDockToolTrace, AiDockView, PaperTone, view_ai_dock,
};
use qa_mini_agent::{
    AttachmentKind, ChatAttachment, ChatMessage, ChatRole, ChatSession, MiniModelConfig,
    ModelPresetKind, compact_relative_time,
};

use crate::gui::Msg;
use crate::gui_panels::{BG_CANVAS, BG_CARD, BG_CONTROL, EMERALD, EMERALD_SOFT, FG_MUTED, FG_PRIMARY};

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
    ("生成 Word 报告", "请根据当前病例和结节检出结果，帮我生成一份专业临床 Word 诊断报告"),
    ("导出骨骼 STL", "帮我提取骨骼三维网格并导出为 quickdicom_bone.stl"),
];

fn map_dock_event(ev: AiDockEvent) -> Msg {
    match ev {
        AiDockEvent::ToggleSessions => Msg::AiToggleSessions,
        AiDockEvent::NewSession => Msg::AiNewSession,
        AiDockEvent::SelectSession(id) => Msg::AiSelectSession(id),
        AiDockEvent::TogglePinSession(id) => Msg::AiTogglePinSession(id),
        AiDockEvent::DeleteSession(id) => Msg::AiDeleteSession(id),
        AiDockEvent::SessionQueryChanged(q) => Msg::AiSessionQueryChanged(q),
        AiDockEvent::SetSessionScope(idx) => Msg::AiSessionScopeChanged(if idx == 1 {
            AiSessionScope::CurrentStudy
        } else {
            AiSessionScope::All
        }),
        AiDockEvent::ToggleWide => Msg::ToggleRightDrawerWide,
        AiDockEvent::CloseDock => Msg::ToggleRightDrawerWide,
        AiDockEvent::ToggleProcess(idx) => Msg::AiToggleProcess(idx),
        AiDockEvent::CopyText { text, toast } => Msg::CopyText(text, toast),
        AiDockEvent::QuickPrompt(p) => Msg::AiSendPrompt(p),
        AiDockEvent::PickAttachment => Msg::AiPickFiles,
        AiDockEvent::PickFolderAttachment => Msg::AiPickFolder,
        AiDockEvent::RemoveAttachment(idx) => Msg::AiRemoveAttachment(idx),
        AiDockEvent::EditorAction(a) => Msg::AiEditorAction(a),
        AiDockEvent::Send => Msg::AiSendInput,
        AiDockEvent::Stop => Msg::AiStop,
        AiDockEvent::OpenModelSettings => Msg::ToggleModelSettings,
        AiDockEvent::DismissContextChip => Msg::AiToggleSessions,
    }
}

/// Embedded Mini QuickAgent view powered directly by QuickAgent's shared `qa-iced-ai-dock` crate.
pub fn view_ai_drawer_body<'a>(st: MiniAiUiState<'a>) -> Element<'a, Msg> {
    let q = st.session_query.trim().to_lowercase();
    let mut filtered_sessions: Vec<&ChatSession> = st
        .sessions
        .iter()
        .filter(|s| {
            if st.session_scope == AiSessionScope::CurrentStudy {
                if let Some(cur) = st.current_study_label {
                    if s.study_label.as_deref() != Some(cur) {
                        return false;
                    }
                }
            }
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
    filtered_sessions.sort_by(|a, b| {
        b.pinned
            .cmp(&a.pinned)
            .then_with(|| b.updated_at_ms.cmp(&a.updated_at_ms))
    });

    let sessions: Vec<AiDockSession> = filtered_sessions
        .into_iter()
        .take(40)
        .map(|s| AiDockSession {
            id: s.id.clone(),
            title: s.title.clone(),
            updated_label: compact_relative_time(s.updated_at_ms),
            message_count: s.messages.len(),
            pinned: s.pinned,
            context_tag: s.study_label.clone(),
        })
        .collect();

    let messages: Vec<AiDockMessage> = st
        .messages
        .iter()
        .map(|m| AiDockMessage {
            role: match m.role {
                ChatRole::User => AiDockRole::User,
                ChatRole::Assistant => AiDockRole::Assistant,
            },
            content: m.content.clone(),
            reasoning: m.reasoning.clone(),
            tool_traces: m
                .tools
                .iter()
                .map(|t| AiDockToolTrace {
                    name: t.name.clone(),
                    summary: if t.result_preview.trim().is_empty() {
                        t.args_preview.clone()
                    } else {
                        t.result_preview.clone()
                    },
                    ok: t.ok,
                })
                .collect(),
            attachments: m
                .attachments
                .iter()
                .map(|label| AiDockAttachment {
                    name: label.clone(),
                    path: None,
                    is_image: false,
                    size_label: None,
                })
                .collect(),
            elapsed_ms: m.elapsed_ms,
        })
        .collect();

    let pending_attachments: Vec<AiDockAttachment> = st
        .pending_attachments
        .iter()
        .map(|a| AiDockAttachment {
            name: a.name.clone(),
            path: (!a.path.trim().is_empty()).then(|| PathBuf::from(&a.path)),
            is_image: matches!(a.kind, AttachmentKind::Image),
            size_label: Some(a.kind.icon().to_string()),
        })
        .collect();

    let mut scope_labels = vec!["全部".to_string()];
    if st.current_study_label.is_some() {
        scope_labels.push("当前病例".to_string());
    }
    let active_scope = match st.session_scope {
        AiSessionScope::CurrentStudy if scope_labels.len() > 1 => 1,
        _ => 0,
    };

    let context_chip = st
        .current_study_label
        .filter(|s| !s.trim().is_empty())
        .map(|study| format!("QuickDICOM · {study}"));

    let model_label = if st.config.model.trim().is_empty() {
        "配置模型".to_string()
    } else {
        st.config.model.trim().to_string()
    };

    let dock_view = AiDockView {
        tone: PaperTone::FlatInk,
        title: "AI 阅片助手".into(),
        hero_title: "你好！我是 QuickAgent 医学阅片助手".into(),
        hero_subtitle: "我可以联动 2D/MPR 与 3D 视口、分析肺结节与解剖结构，并一键生成 Word / Excel / PPT 临床诊断报告。".into(),
        header_badge: st.config.intranet_only.then(|| "内网".into()),
        show_wide_toggle: true,
        is_wide: st.drawer_width >= 480.0,
        show_close_button: false,
        folder_attach_label: Some("影像".into()),
        active_session_title: st.active_session_title.to_owned(),
        active_session_id: st.active_session_id.map(str::to_owned),
        sessions,
        sessions_open: st.sessions_open,
        session_query: st.session_query.to_owned(),
        scope_labels,
        active_scope,
        messages,
        expanded_processes: st.expanded_processes,
        pending_attachments,
        editor: st.editor,
        input_text: st.input.to_owned(),
        placeholder: "输入阅片指令或诊断问题，Enter 发送、Shift+Enter 换行…".into(),
        running: st.running,
        running_label: "正在分析并操作阅片视口…".into(),
        context_chip,
        context_dismissible: false,
        model_label,
        copy_toast: st.copy_toast.map(str::to_owned),
        quick_prompts: QUICK_PROMPTS
            .iter()
            .map(|(l, p)| AiDockQuickPrompt {
                label: (*l).to_owned(),
                prompt: (*p).to_owned(),
            })
            .collect(),
        panel_width: st.drawer_width,
    };

    view_ai_dock(dock_view).map(map_dock_event)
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
