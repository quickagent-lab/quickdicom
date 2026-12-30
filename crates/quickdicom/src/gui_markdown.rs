//! Pure-Paper Rich Markdown Renderer for QuickDICOM Mini QuickAgent.
//!
//! Styled to match QuickAgent (`desktop-iced` FlatInk dark theme):
//! - Headings `H1..H4` with clear typographic hierarchy & Gestalt proximity spacing
//! - Inline `**bold**`, `*italic*`, `` `inline code` ``, `~~strike~~`, and `[link](url)` via `rich_text`
//! - Bullet, numbered, and task (`- [x]` / `- [ ]`) lists with nested indentation
//! - Blockquotes (`>`) with 3px surgical-emerald left rail
//! - Fenced code blocks (` ```lang `) with dark code surface, language label, and one-click `复制代码`
//! - GFM Markdown tables (`| col | col |`) with header row and hairline dividers
//! - Horizontal rules (`---` / `***` / `___`)
//! - Compact muted variant for collapsible `<think>` / reasoning blocks

use iced::font::{Font, Style as FontStyle, Weight};
use iced::widget::{button, column, container, rich_text, row, space, span, text};
use iced::{Alignment, Background, Border, Color, Element, Length, Padding};

use crate::gui::{Msg, PLATFORM_UI_FONT};

// ── QuickAgent FlatInk Dark Palette (exact parity with desktop-iced) ─────────
const INK_1: Color = Color::from_rgb(0xEE as f32 / 255.0, 0xF3 as f32 / 255.0, 0xF1 as f32 / 255.0);
const INK_2: Color = Color::from_rgb(0xA5 as f32 / 255.0, 0xB4 as f32 / 255.0, 0xAF as f32 / 255.0);
const INK_3: Color = Color::from_rgb(0x78 as f32 / 255.0, 0x8A as f32 / 255.0, 0x84 as f32 / 255.0);
const BRAND: Color = Color::from_rgb(0x29 as f32 / 255.0, 0xBE as f32 / 255.0, 0x8F as f32 / 255.0);
const BRAND_DEEP: Color =
    Color::from_rgb(0x5A as f32 / 255.0, 0xE0 as f32 / 255.0, 0xB5 as f32 / 255.0);
const BG_CODE: Color =
    Color::from_rgb(0x14 as f32 / 255.0, 0x1A as f32 / 255.0, 0x18 as f32 / 255.0);
const BG_CODE_HEADER: Color =
    Color::from_rgb(0x1B as f32 / 255.0, 0x24 as f32 / 255.0, 0x21 as f32 / 255.0);
const BG_INLINE_CODE: Color =
    Color::from_rgb(0x1C as f32 / 255.0, 0x2B as f32 / 255.0, 0x26 as f32 / 255.0);
const BG_TABLE_HEADER: Color =
    Color::from_rgb(0x1A as f32 / 255.0, 0x23 as f32 / 255.0, 0x20 as f32 / 255.0);

fn bold_ui_font() -> Font {
    Font {
        weight: Weight::Bold,
        ..PLATFORM_UI_FONT
    }
}

fn semibold_ui_font() -> Font {
    Font {
        weight: Weight::Semibold,
        ..PLATFORM_UI_FONT
    }
}

fn italic_ui_font() -> Font {
    Font {
        style: FontStyle::Italic,
        ..PLATFORM_UI_FONT
    }
}

fn bold_italic_ui_font() -> Font {
    Font {
        weight: Weight::Bold,
        style: FontStyle::Italic,
        ..PLATFORM_UI_FONT
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MdBlock {
    Heading {
        level: u8,
        text: String,
    },
    Paragraph(String),
    Code {
        lang: String,
        code: String,
    },
    Quote(String),
    ListItem {
        indent: usize,
        marker: String,
        checked: Option<bool>,
        text: String,
    },
    Table {
        headers: Vec<String>,
        rows: Vec<Vec<String>>,
    },
    Rule,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InlineRun {
    pub text: String,
    pub bold: bool,
    pub italic: bool,
    pub code: bool,
    pub strike: bool,
    pub link: bool,
}

/// Render full assistant Markdown with headings, lists, tables, code blocks, quotes, and rules.
pub fn render_markdown<'a>(raw: &str) -> Element<'a, Msg> {
    let blocks = parse_markdown_blocks(raw);
    render_blocks(blocks, false)
}

/// Render compact muted Markdown for collapsible `<think>` / reasoning traces.
pub fn render_reasoning_markdown<'a>(raw: &str) -> Element<'a, Msg> {
    let blocks = parse_markdown_blocks(raw);
    render_blocks(blocks, true)
}

/// Extract a concise single-line summary from reasoning text (matching `desktop-iced`).
pub fn reasoning_summary_line(raw: &str) -> Option<String> {
    let line = raw
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("```"))?;
    let stripped: String = parse_inline_runs(line)
        .into_iter()
        .map(|r| r.text)
        .collect();
    let trimmed = stripped.trim().trim_start_matches('#').trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn render_blocks<'a>(blocks: Vec<MdBlock>, compact: bool) -> Element<'a, Msg> {
    let mut col = column![].spacing(if compact { 5 } else { 8 }).width(Length::Fill);
    let body_size = if compact { 11.4 } else { 12.6 };
    let body_color = if compact { INK_2 } else { INK_1 };

    for (idx, block) in blocks.into_iter().enumerate() {
        match block {
            MdBlock::Heading { level, text: h } => {
                let (sz, top_pad) = if compact {
                    (body_size, if idx > 0 { 3.0 } else { 0.0 })
                } else {
                    match level {
                        1 => (16.5, if idx > 0 { 8.0 } else { 0.0 }),
                        2 => (14.8, if idx > 0 { 7.0 } else { 0.0 }),
                        3 => (13.6, if idx > 0 { 5.0 } else { 0.0 }),
                        _ => (12.8, if idx > 0 { 4.0 } else { 0.0 }),
                    }
                };
                let heading = render_inline_rich(&h, sz, INK_1, true);
                if top_pad > 0.0 {
                    col = col.push(container(heading).padding(Padding {
                        top: top_pad,
                        ..Padding::ZERO
                    }));
                } else {
                    col = col.push(heading);
                }
            }
            MdBlock::Paragraph(body) => {
                col = col.push(render_inline_rich(&body, body_size, body_color, false));
            }
            MdBlock::Quote(q) => {
                let bar = container(space().width(3).height(Length::Fixed(22.0)))
                    .style(|_| container::Style {
                        background: Some(Background::Color(BRAND)),
                        border: Border {
                            radius: 2.0.into(),
                            ..Default::default()
                        },
                        ..Default::default()
                    });
                let quote_card = container(
                    row![
                        container(bar).padding(Padding {
                            top: 2.0,
                            ..Padding::ZERO
                        }),
                        container(render_inline_rich(&q, body_size - 0.3, INK_2, false))
                            .width(Length::Fill),
                    ]
                    .spacing(9)
                    .align_y(Alignment::Start)
                    .width(Length::Fill),
                )
                .padding([6, 9])
                .width(Length::Fill)
                .style(|_| container::Style {
                    background: Some(Background::Color(Color::from_rgba8(0x16, 0x29, 0x23, 0.55))),
                    border: Border {
                        radius: 7.0.into(),
                        ..Default::default()
                    },
                    ..Default::default()
                });
                col = col.push(quote_card);
            }
            MdBlock::ListItem {
                indent,
                marker,
                checked,
                text: item,
            } => {
                let left_pad = (indent.min(3) as f32) * 14.0;
                let marker_el: Element<'a, Msg> = if let Some(done) = checked {
                    text(if done { "✓" } else { "○" })
                        .size(body_size)
                        .color(if done { BRAND } else { INK_3 })
                        .into()
                } else {
                    text(marker)
                        .size(body_size)
                        .font(semibold_ui_font())
                        .color(if compact { INK_3 } else { BRAND_DEEP })
                        .into()
                };
                let item_row = row![
                    container(marker_el).padding(Padding {
                        top: 0.5,
                        ..Padding::ZERO
                    }),
                    container(render_inline_rich(&item, body_size, body_color, false))
                        .width(Length::Fill),
                ]
                .spacing(7)
                .align_y(Alignment::Start)
                .width(Length::Fill);

                if left_pad > 0.0 {
                    col = col.push(container(item_row).padding(Padding {
                        left: left_pad,
                        ..Padding::ZERO
                    }));
                } else {
                    col = col.push(item_row);
                }
            }
            MdBlock::Code { lang, code } => {
                let lang_label = if lang.is_empty() {
                    "code".to_string()
                } else {
                    lang
                };
                let copy_payload = code.clone();
                let header = container(
                    row![
                        text(lang_label)
                            .size(10.5)
                            .font(Font::MONOSPACE)
                            .color(INK_3),
                        space::horizontal(),
                        button(text("复制代码").size(10.2).color(INK_2))
                            .padding([2, 7])
                            .style(|_, status| {
                                let bg = match status {
                                    button::Status::Hovered => Color::from_rgb8(0x22, 0x2E, 0x2B),
                                    _ => Color::TRANSPARENT,
                                };
                                button::Style {
                                    background: Some(Background::Color(bg)),
                                    text_color: INK_2,
                                    border: Border {
                                        radius: 5.0.into(),
                                        ..Default::default()
                                    },
                                    ..Default::default()
                                }
                            })
                            .on_press(Msg::CopyText(copy_payload, "已复制代码块".into())),
                    ]
                    .align_y(Alignment::Center)
                    .width(Length::Fill),
                )
                .padding([5, 10])
                .width(Length::Fill)
                .style(|_| container::Style {
                    background: Some(Background::Color(BG_CODE_HEADER)),
                    border: Border {
                        radius: iced::border::Radius {
                            top_left: 9.0,
                            top_right: 9.0,
                            bottom_right: 0.0,
                            bottom_left: 0.0,
                        },
                        ..Default::default()
                    },
                    ..Default::default()
                });

                let body = container(
                    text(code)
                        .size(11.4)
                        .font(Font::MONOSPACE)
                        .line_height(1.45)
                        .wrapping(text::Wrapping::WordOrGlyph)
                        .color(Color::from_rgb8(0xD8, 0xE6, 0xE0)),
                )
                .padding([8, 10])
                .width(Length::Fill);

                let card = container(column![header, body].width(Length::Fill))
                    .width(Length::Fill)
                    .style(|_| container::Style {
                        background: Some(Background::Color(BG_CODE)),
                        border: Border {
                            color: Color::from_rgba(1.0, 1.0, 1.0, 0.08),
                            width: 1.0,
                            radius: 9.0.into(),
                        },
                        ..Default::default()
                    });
                col = col.push(card);
            }
            MdBlock::Table { headers, rows } => {
                col = col.push(render_table(headers, rows, body_size - 0.8));
            }
            MdBlock::Rule => {
                let rule = container(space().width(Length::Fill).height(1)).style(|_| {
                    container::Style {
                        background: Some(Background::Color(Color::from_rgba(1.0, 1.0, 1.0, 0.12))),
                        ..Default::default()
                    }
                });
                col = col.push(container(rule).padding([3, 0]).width(Length::Fill));
            }
        }
    }

    col.into()
}

fn render_table<'a>(headers: Vec<String>, rows: Vec<Vec<String>>, font_size: f32) -> Element<'a, Msg> {
    let col_count = headers
        .len()
        .max(rows.iter().map(Vec::len).max().unwrap_or(0))
        .max(1);

    let mut table_col = column![].spacing(0).width(Length::Fill);

    if !headers.is_empty() {
        let mut hrow = row![].spacing(6).width(Length::Fill);
        for c in 0..col_count {
            let cell = headers.get(c).map(String::as_str).unwrap_or("");
            hrow = hrow.push(
                container(render_inline_rich(cell, font_size, INK_1, true))
                    .width(Length::FillPortion(1))
                    .padding([5, 6]),
            );
        }
        table_col = table_col.push(container(hrow).width(Length::Fill).style(|_| {
            container::Style {
                background: Some(Background::Color(BG_TABLE_HEADER)),
                ..Default::default()
            }
        }));
        table_col = table_col.push(
            container(space().width(Length::Fill).height(1)).style(|_| container::Style {
                background: Some(Background::Color(Color::from_rgba8(0x29, 0xBE, 0x8F, 0.30))),
                ..Default::default()
            }),
        );
    }

    for (r_idx, r) in rows.into_iter().enumerate() {
        let mut brow = row![].spacing(6).width(Length::Fill);
        for c in 0..col_count {
            let cell = r.get(c).map(String::as_str).unwrap_or("");
            brow = brow.push(
                container(render_inline_rich(cell, font_size, INK_2, false))
                    .width(Length::FillPortion(1))
                    .padding([5, 6]),
            );
        }
        let stripe = if r_idx % 2 == 1 {
            Color::from_rgba(1.0, 1.0, 1.0, 0.025)
        } else {
            Color::TRANSPARENT
        };
        table_col = table_col.push(container(brow).width(Length::Fill).style(move |_| {
            container::Style {
                background: Some(Background::Color(stripe)),
                ..Default::default()
            }
        }));
        table_col = table_col.push(
            container(space().width(Length::Fill).height(1)).style(|_| container::Style {
                background: Some(Background::Color(Color::from_rgba(1.0, 1.0, 1.0, 0.06))),
                ..Default::default()
            }),
        );
    }

    container(table_col)
        .width(Length::Fill)
        .style(|_| container::Style {
            background: Some(Background::Color(BG_CODE)),
            border: Border {
                color: Color::from_rgba(1.0, 1.0, 1.0, 0.09),
                width: 1.0,
                radius: 8.0.into(),
            },
            ..Default::default()
        })
        .into()
}

fn render_inline_rich<'a>(
    raw: &str,
    size: f32,
    base_color: Color,
    default_bold: bool,
) -> Element<'a, Msg> {
    let runs = parse_inline_runs(raw);
    if runs.is_empty() {
        return text("")
            .size(size)
            .color(base_color)
            .width(Length::Fill)
            .into();
    }

    let spans: Vec<iced::widget::text::Span<'a, (), Font>> = runs
        .into_iter()
        .map(|run| {
            let mut s = span(run.text);
            if run.code {
                s = s
                    .font(Font::MONOSPACE)
                    .size(size - 0.8)
                    .color(BRAND_DEEP)
                    .background(BG_INLINE_CODE)
                    .padding([1.0, 4.0]);
            } else {
                let is_bold = run.bold || default_bold;
                let font = match (is_bold, run.italic) {
                    (true, true) => bold_italic_ui_font(),
                    (true, false) => bold_ui_font(),
                    (false, true) => italic_ui_font(),
                    (false, false) => PLATFORM_UI_FONT,
                };
                let color = if run.link {
                    BRAND_DEEP
                } else if is_bold {
                    INK_1
                } else {
                    base_color
                };
                s = s.font(font).color(color);
                if run.link {
                    s = s.underline(true);
                }
                if run.strike {
                    s = s.strikethrough(true);
                }
            }
            s
        })
        .collect();

    rich_text(spans)
        .size(size)
        .line_height(1.52)
        .wrapping(text::Wrapping::WordOrGlyph)
        .width(Length::Fill)
        .into()
}

// ── Block & Inline Markdown Parser ───────────────────────────────────────────

pub fn parse_markdown_blocks(raw: &str) -> Vec<MdBlock> {
    let mut blocks = Vec::new();
    let lines: Vec<&str> = raw.lines().collect();
    let mut i = 0;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();

        if trimmed.is_empty() {
            i += 1;
            continue;
        }

        // Fenced code block
        if let Some(rest) = trimmed.strip_prefix("```") {
            let lang = rest.trim().to_string();
            i += 1;
            let mut code_lines = Vec::new();
            while i < lines.len() && !lines[i].trim().starts_with("```") {
                code_lines.push(lines[i]);
                i += 1;
            }
            if i < lines.len() {
                i += 1;
            }
            blocks.push(MdBlock::Code {
                lang,
                code: code_lines.join("\n"),
            });
            continue;
        }

        // Horizontal rule (`---`, `***`, `___`)
        if is_horizontal_rule(trimmed) {
            blocks.push(MdBlock::Rule);
            i += 1;
            continue;
        }

        // ATX Heading (`#` .. `######`)
        if let Some((level, heading_text)) = parse_heading(trimmed) {
            blocks.push(MdBlock::Heading {
                level,
                text: heading_text,
            });
            i += 1;
            continue;
        }

        // GFM Table: header row + separator row (`| --- | --- |`)
        if i + 1 < lines.len() && trimmed.contains('|') && is_table_separator(lines[i + 1].trim()) {
            let headers = split_table_row(trimmed);
            i += 2;
            let mut rows = Vec::new();
            while i < lines.len() {
                let row_trim = lines[i].trim();
                if row_trim.is_empty() || !row_trim.contains('|') {
                    break;
                }
                rows.push(split_table_row(row_trim));
                i += 1;
            }
            blocks.push(MdBlock::Table { headers, rows });
            continue;
        }

        // Blockquote (`> ...`)
        if trimmed.starts_with('>') {
            let mut quote_lines = Vec::new();
            while i < lines.len() {
                let qt = lines[i].trim();
                if let Some(rest) = qt.strip_prefix('>') {
                    quote_lines.push(rest.trim_start());
                    i += 1;
                } else {
                    break;
                }
            }
            blocks.push(MdBlock::Quote(quote_lines.join("\n")));
            continue;
        }

        // Bullet / numbered / task list item
        if let Some((indent, marker, checked, item_text)) = parse_list_item(line) {
            blocks.push(MdBlock::ListItem {
                indent,
                marker,
                checked,
                text: item_text,
            });
            i += 1;
            continue;
        }

        // Paragraph: coalesce consecutive plain lines until a block boundary
        let mut para = vec![trimmed];
        i += 1;
        while i < lines.len() {
            let next_raw = lines[i];
            let next = next_raw.trim();
            if next.is_empty()
                || next.starts_with("```")
                || is_horizontal_rule(next)
                || parse_heading(next).is_some()
                || next.starts_with('>')
                || parse_list_item(next_raw).is_some()
                || (i + 1 < lines.len()
                    && next.contains('|')
                    && is_table_separator(lines[i + 1].trim()))
            {
                break;
            }
            para.push(next);
            i += 1;
        }
        blocks.push(MdBlock::Paragraph(para.join("\n")));
    }

    blocks
}

fn is_horizontal_rule(trimmed: &str) -> bool {
    let compact: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    compact.len() >= 3
        && (compact.chars().all(|c| c == '-')
            || compact.chars().all(|c| c == '*')
            || compact.chars().all(|c| c == '_'))
}

fn parse_heading(trimmed: &str) -> Option<(u8, String)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) {
        let rest = &trimmed[hashes..];
        if rest.starts_with(' ') || rest.starts_with('\t') {
            let title = rest.trim().trim_end_matches('#').trim();
            if !title.is_empty() {
                return Some((hashes as u8, title.to_string()));
            }
        }
    }
    None
}

fn is_table_separator(trimmed: &str) -> bool {
    if !trimmed.contains('-') || !trimmed.contains('|') {
        return false;
    }
    let cells = split_table_row(trimmed);
    !cells.is_empty()
        && cells.iter().all(|c| {
            let t = c.trim();
            !t.is_empty() && t.chars().all(|ch| matches!(ch, '-' | ':' | ' ')) && t.contains('-')
        })
}

fn split_table_row(trimmed: &str) -> Vec<String> {
    let inner = trimmed
        .strip_prefix('|')
        .unwrap_or(trimmed)
        .strip_suffix('|')
        .unwrap_or_else(|| trimmed.strip_prefix('|').unwrap_or(trimmed));
    inner
        .split('|')
        .map(|s| s.trim().to_string())
        .collect()
}

fn parse_list_item(line: &str) -> Option<(usize, String, Option<bool>, String)> {
    let leading_spaces = line.chars().take_while(|&c| c == ' ' || c == '\t').count();
    let indent = leading_spaces / 2;
    let trimmed = line.trim_start();

    // Unordered list: `- `, `* `, `+ `, `• `
    for prefix in ["- ", "* ", "+ ", "• "] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            if let Some(task) = rest.strip_prefix("[x] ").or_else(|| rest.strip_prefix("[X] ")) {
                return Some((indent, "•".into(), Some(true), task.trim().to_string()));
            }
            if let Some(task) = rest.strip_prefix("[ ] ") {
                return Some((indent, "•".into(), Some(false), task.trim().to_string()));
            }
            return Some((indent, "•".into(), None, rest.trim().to_string()));
        }
    }

    // Ordered list: `1. ` or `1) `
    let digits_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if (1..=3).contains(&digits_len) {
        let after = &trimmed[digits_len..];
        if let Some(rest) = after.strip_prefix(". ").or_else(|| after.strip_prefix(") ")) {
            return Some((
                indent,
                format!("{}.", &trimmed[..digits_len]),
                None,
                rest.trim().to_string(),
            ));
        }
    }
    None
}

/// Parse inline Markdown runs (`**bold**`, `*italic*`, `` `code` ``, `~~strike~~`, `[text](url)`).
pub fn parse_inline_runs(input: &str) -> Vec<InlineRun> {
    let mut out = Vec::new();
    let mut plain = String::new();
    let bytes = input.as_bytes();
    let mut i = 0;

    let flush_plain = |plain: &mut String, out: &mut Vec<InlineRun>| {
        if !plain.is_empty() {
            out.push(InlineRun {
                text: std::mem::take(plain),
                bold: false,
                italic: false,
                code: false,
                strike: false,
                link: false,
            });
        }
    };

    while i < bytes.len() {
        let rest = &input[i..];

        // Escaped punctuation (`\*`, `\_`, `` \` ``)
        if rest.starts_with('\\') && rest.len() >= 2 {
            let mut chars = rest.chars();
            chars.next();
            if let Some(ch) = chars.next()
                && matches!(ch, '*' | '_' | '`' | '~' | '[' | ']' | '#')
            {
                plain.push(ch);
                i += 1 + ch.len_utf8();
                continue;
            }
        }

        // Inline code `` `...` ``
        if rest.starts_with('`') {
            if let Some(end) = rest[1..].find('`') {
                flush_plain(&mut plain, &mut out);
                let code_txt = &rest[1..1 + end];
                if !code_txt.is_empty() {
                    out.push(InlineRun {
                        text: code_txt.to_string(),
                        bold: false,
                        italic: false,
                        code: true,
                        strike: false,
                        link: false,
                    });
                }
                i += 2 + end;
                continue;
            }
        }

        // Markdown link `[label](url)`
        if rest.starts_with('[')
            && let Some(close_bracket) = rest.find("](")
            && let Some(close_paren) = rest[close_bracket + 2..].find(')')
        {
            let label = &rest[1..close_bracket];
            if !label.is_empty() && !label.contains('\n') {
                flush_plain(&mut plain, &mut out);
                out.push(InlineRun {
                    text: label.to_string(),
                    bold: false,
                    italic: false,
                    code: false,
                    strike: false,
                    link: true,
                });
                i += close_bracket + 2 + close_paren + 1;
                continue;
            }
        }

        // Bold + Italic `***...***`
        if rest.starts_with("***")
            && let Some(end) = rest[3..].find("***")
            && end > 0
        {
            flush_plain(&mut plain, &mut out);
            out.push(InlineRun {
                text: rest[3..3 + end].to_string(),
                bold: true,
                italic: true,
                code: false,
                strike: false,
                link: false,
            });
            i += 6 + end;
            continue;
        }

        // Bold `**...**` or `__...__`
        if (rest.starts_with("**") || rest.starts_with("__"))
            && let Some(delim) = rest.get(0..2)
            && let Some(end) = rest[2..].find(delim)
            && end > 0
        {
            let inner = &rest[2..2 + end];
            if !inner.contains('\n') {
                flush_plain(&mut plain, &mut out);
                out.push(InlineRun {
                    text: inner.to_string(),
                    bold: true,
                    italic: false,
                    code: false,
                    strike: false,
                    link: false,
                });
                i += 4 + end;
                continue;
            }
        }

        // Strikethrough `~~...~~`
        if rest.starts_with("~~")
            && let Some(end) = rest[2..].find("~~")
            && end > 0
        {
            let inner = &rest[2..2 + end];
            if !inner.contains('\n') {
                flush_plain(&mut plain, &mut out);
                out.push(InlineRun {
                    text: inner.to_string(),
                    bold: false,
                    italic: false,
                    code: false,
                    strike: true,
                    link: false,
                });
                i += 4 + end;
                continue;
            }
        }

        // Italic `*...*` (require non-space immediately after opening `*`)
        if rest.starts_with('*')
            && !rest.starts_with("**")
            && rest[1..].chars().next().is_some_and(|c| !c.is_whitespace())
            && let Some(end) = rest[1..].find('*')
            && end > 0
        {
            let inner = &rest[1..1 + end];
            if !inner.contains('\n') && !inner.ends_with(' ') {
                flush_plain(&mut plain, &mut out);
                out.push(InlineRun {
                    text: inner.to_string(),
                    bold: false,
                    italic: true,
                    code: false,
                    strike: false,
                    link: false,
                });
                i += 2 + end;
                continue;
            }
        }

        // Regular UTF-8 char
        let ch = rest.chars().next().unwrap();
        plain.push(ch);
        i += ch.len_utf8();
    }

    flush_plain(&mut plain, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_clinical_markdown_headings_lists_rules_tables_and_code() {
        let md = "\
### 1. 病灶定位与核心指标
- **位置**：右肺上叶尖段 (`N01`)
- **体积**：`419.4 mm³` · 均值 `-41 HU`

---

| 病灶 | 肺叶 | 直径 |
| --- | --- | --- |
| N01 | 左肺上叶 | 9.3 mm |
| N02 | 右肺中叶 | 7.8 mm |

> 仅作辅助参考，最终诊断以临床医师为准。

```json
{\"nodule\": \"N01\", \"diameter_mm\": 9.3}
```";

        let blocks = parse_markdown_blocks(md);
        assert!(matches!(&blocks[0], MdBlock::Heading { level: 3, text } if text == "1. 病灶定位与核心指标"));
        assert!(matches!(&blocks[1], MdBlock::ListItem { marker, .. } if marker == "•"));
        assert!(matches!(&blocks[2], MdBlock::ListItem { .. }));
        assert!(matches!(&blocks[3], MdBlock::Rule));
        assert!(matches!(&blocks[4], MdBlock::Table { headers, rows } if headers.len() == 3 && rows.len() == 2));
        assert!(matches!(&blocks[5], MdBlock::Quote(q) if q.contains("辅助参考")));
        assert!(matches!(&blocks[6], MdBlock::Code { lang, .. } if lang == "json"));
    }

    #[test]
    fn parses_inline_bold_code_italic_and_links() {
        let runs = parse_inline_runs("检出 **实性结节** (`N01`)，见 *薄层 CT* 与 [随访指南](https://example.com)。");
        assert!(runs.iter().any(|r| r.bold && r.text == "实性结节"));
        assert!(runs.iter().any(|r| r.code && r.text == "N01"));
        assert!(runs.iter().any(|r| r.italic && r.text == "薄层 CT"));
        assert!(runs.iter().any(|r| r.link && r.text == "随访指南"));
    }
}
