//! Cross-platform pure-Rust attachment loader for Mini QuickAgent:
//! - Images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.gif`) -> base64 multimodal payloads
//! - Documents (`.docx`, `.txt`, `.md`, `.csv`, `.json`, `.xml`, `.log`, `.pdf`) -> pure-Rust text extraction
//! - Imaging folders / DICOM / ZIP archives -> fast summary + normalized path for auto-opening in host app

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use flate2::read::ZlibDecoder;
use serde::{Deserialize, Serialize};

const MAX_IMAGE_BYTES: usize = 8 * 1024 * 1024;
const MAX_DOC_CHARS: usize = 12_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttachmentKind {
    Image,
    Document,
    ImagingSource,
}

impl AttachmentKind {
    pub fn icon(self) -> &'static str {
        match self {
            Self::Image => "图",
            Self::Document => "文",
            Self::ImagingSource => "影",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatAttachment {
    pub name: String,
    pub path: String,
    pub kind: AttachmentKind,
    #[serde(default)]
    pub extracted_text: Option<String>,
    #[serde(skip)]
    pub image_bytes: Option<Vec<u8>>,
    #[serde(default)]
    pub mime_type: Option<String>,
    pub summary: String,
}

impl ChatAttachment {
    pub fn chip_label(&self) -> String {
        format!("[{}] {}", self.kind.icon(), self.name)
    }
}

/// Cross-platform path sanitization (handles `~`, quotes, `file:///`, and Windows `\\?\` prefix).
pub fn normalize_user_path(raw: &str) -> PathBuf {
    let mut s = raw
        .chars()
        .filter(|&c| {
            !matches!(
                c,
                '\u{feff}'
                    | '\u{200b}'..='\u{200f}'
                    | '\u{202a}'..='\u{202e}'
                    | '\u{2066}'..='\u{2069}'
            )
        })
        .collect::<String>();
    s = s.trim().to_string();
    loop {
        if s.len() >= 2
            && ((s.starts_with('"') && s.ends_with('"'))
                || (s.starts_with('\'') && s.ends_with('\'')))
        {
            s = s[1..s.len() - 1].trim().to_string();
        } else {
            break;
        }
    }
    if let Some(rest) = s
        .strip_prefix("file:///")
        .or_else(|| s.strip_prefix("FILE:///"))
    {
        let decoded = rest.replace("%20", " ");
        let b = decoded.as_bytes();
        if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
            s = decoded;
        } else {
            s = format!("/{decoded}");
        }
    }
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        s = format!(r"\\{rest}");
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        s = rest.to_string();
    }
    if s == "~" || s.starts_with("~/") || s.starts_with("~\\") {
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            let suffix = s.trim_start_matches('~').trim_start_matches(['/', '\\']);
            return if suffix.is_empty() {
                PathBuf::from(home)
            } else {
                PathBuf::from(home).join(suffix)
            };
        }
    }
    PathBuf::from(s)
}

/// Clean cross-platform display path (`/` separators, strips Windows `\\?\` verbatim prefix).
pub fn display_clean_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let stripped = if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        raw.into_owned()
    };
    stripped.replace('\\', "/")
}

/// Load a local file or imaging folder into a `ChatAttachment` ready for Mini QuickAgent.
pub fn load_attachment_from_path(raw_path: &Path) -> Result<ChatAttachment> {
    let path = normalize_user_path(&raw_path.to_string_lossy());
    if !path.exists() {
        bail!("路径不存在：{}", display_clean_path(&path));
    }
    let clean_path = display_clean_path(&path);
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(&clean_path)
        .to_string();

    if path.is_dir() {
        let (dcm_count, doc_count, total_files) = quick_count_folder(&path, 3);
        let summary = if dcm_count > 0 {
            format!("影像目录 · 发现 {dcm_count} 个 DICOM 文件（共 {total_files} 项）")
        } else {
            format!("文件夹 · 共 {total_files} 个文件（含 {doc_count} 份文档/图片）")
        };
        return Ok(ChatAttachment {
            name,
            path: clean_path,
            kind: AttachmentKind::ImagingSource,
            extracted_text: None,
            image_bytes: None,
            mime_type: None,
            summary,
        });
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "gif" => {
            let bytes = fs::read(&path)
                .with_context(|| format!("读取图片失败：{}", clean_path))?;
            if bytes.len() > MAX_IMAGE_BYTES {
                bail!(
                    "图片 {} 超过 8 MB 限制（当前 {:.1} MB）",
                    name,
                    bytes.len() as f64 / (1024.0 * 1024.0)
                );
            }
            let mime = match ext.as_str() {
                "png" => "image/png",
                "jpg" | "jpeg" => "image/jpeg",
                "webp" => "image/webp",
                "gif" => "image/gif",
                _ => "image/bmp",
            };
            let kb = (bytes.len() as f64 / 1024.0).max(1.0);
            Ok(ChatAttachment {
                name,
                path: clean_path,
                kind: AttachmentKind::Image,
                extracted_text: None,
                image_bytes: Some(bytes),
                mime_type: Some(mime.to_string()),
                summary: format!("{} 图片 · {:.0} KB", ext.to_ascii_uppercase(), kb),
            })
        }
        "dcm" | "dicom" | "ima" | "zip" => {
            let kb = fs::metadata(&path)
                .map(|m| m.len() as f64 / 1024.0)
                .unwrap_or(0.0);
            Ok(ChatAttachment {
                name,
                path: clean_path,
                kind: AttachmentKind::ImagingSource,
                extracted_text: None,
                image_bytes: None,
                mime_type: None,
                summary: format!("{} 影像文件 · {:.0} KB", ext.to_ascii_uppercase(), kb),
            })
        }
        "docx" => {
            let text = extract_docx_text(&path)?;
            let chars = text.chars().count();
            let truncated = truncate_chars(&text, MAX_DOC_CHARS);
            Ok(ChatAttachment {
                name,
                path: clean_path,
                kind: AttachmentKind::Document,
                extracted_text: Some(truncated),
                image_bytes: None,
                mime_type: Some(
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                        .to_string(),
                ),
                summary: format!("Word 文档 · 约 {chars} 字"),
            })
        }
        "pdf" => {
            let text = extract_pdf_text_lightweight(&path)?;
            let chars = text.chars().count();
            let (summary, payload) = if chars >= 12 {
                (
                    format!("PDF 文档 · 已提取约 {chars} 字"),
                    truncate_chars(&text, MAX_DOC_CHARS),
                )
            } else {
                (
                    "PDF 文档（疑似扫描图片版）".to_string(),
                    "（此 PDF 未检测到可复制文本层，可能是医院扫描件图片 PDF；建议将关键页截图为 PNG/JPG 附件并开启多模态看图。）".to_string(),
                )
            };
            Ok(ChatAttachment {
                name,
                path: clean_path,
                kind: AttachmentKind::Document,
                extracted_text: Some(payload),
                image_bytes: None,
                mime_type: Some("application/pdf".to_string()),
                summary,
            })
        }
        _ => {
            // Check DICOM Part 10 magic (`DICM` at offset 128) for extensionless hospital DICOM files
            if has_dicom_magic(&path) {
                return Ok(ChatAttachment {
                    name,
                    path: clean_path,
                    kind: AttachmentKind::ImagingSource,
                    extracted_text: None,
                    image_bytes: None,
                    mime_type: None,
                    summary: "无后缀 DICOM 影像文件".to_string(),
                });
            }
            // Treat remaining text/clinical formats (.txt, .md, .csv, .json, .xml, .hl7, .log) as UTF-8 text
            let bytes = fs::read(&path)
                .with_context(|| format!("读取文档失败：{}", clean_path))?;
            let raw = String::from_utf8_lossy(&bytes).into_owned();
            let chars = raw.chars().count();
            let truncated = truncate_chars(&raw, MAX_DOC_CHARS);
            Ok(ChatAttachment {
                name,
                path: clean_path,
                kind: AttachmentKind::Document,
                extracted_text: Some(truncated),
                image_bytes: None,
                mime_type: Some("text/plain".to_string()),
                summary: format!("文本文档 · 约 {chars} 字"),
            })
        }
    }
}

/// Pure-Rust `.docx` text extractor (`word/document.xml` paragraph + table text).
pub fn extract_docx_text(path: &Path) -> Result<String> {
    let file = fs::File::open(path)
        .with_context(|| format!("打开 DOCX 失败：{}", display_clean_path(path)))?;
    let mut archive = zip::ZipArchive::new(file).context("DOCX 压缩包解析失败")?;
    let mut xml = String::new();
    {
        let mut doc = archive
            .by_name("word/document.xml")
            .context("DOCX 中缺少 word/document.xml")?;
        doc.read_to_string(&mut xml)?;
    }

    let mut out = String::with_capacity(xml.len() / 4);
    let bytes = xml.as_bytes();
    let mut i = 0usize;
    let mut in_text = false;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end] != b'>' {
                end += 1;
            }
            let tag = &xml[start..end];
            if tag == "w:t" || tag.starts_with("w:t ") {
                in_text = true;
            } else if tag == "/w:t" {
                in_text = false;
            } else if tag == "/w:p" || tag == "w:br/" || tag.starts_with("w:br ") {
                if !out.ends_with('\n') {
                    out.push('\n');
                }
            } else if tag == "w:tab/" || tag.starts_with("w:tab ") || tag == "/w:tc" {
                out.push('\t');
            }
            i = (end + 1).min(bytes.len());
        } else if in_text {
            let start = i;
            while i < bytes.len() && bytes[i] != b'<' {
                i += 1;
            }
            out.push_str(&decode_xml_entities(&xml[start..i]));
        } else {
            i += 1;
        }
    }
    Ok(out.trim().to_string())
}

fn decode_xml_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

/// Lightweight pure-Rust PDF text extractor (supports literal strings in uncompressed & FlateDecode streams).
fn extract_pdf_text_lightweight(path: &Path) -> Result<String> {
    let data = fs::read(path)
        .with_context(|| format!("读取 PDF 失败：{}", display_clean_path(path)))?;
    let mut collected = String::new();

    // Scan `stream ... endstream` blocks and try zlib decompression when needed
    let mut pos = 0usize;
    while let Some(rel) = find_subslice(&data[pos..], b"stream") {
        let mut s_start = pos + rel + 6;
        if s_start < data.len() && data[s_start] == b'\r' {
            s_start += 1;
        }
        if s_start < data.len() && data[s_start] == b'\n' {
            s_start += 1;
        }
        let Some(end_rel) = find_subslice(&data[s_start..], b"endstream") else {
            break;
        };
        let stream_bytes = &data[s_start..s_start + end_rel];
        pos = s_start + end_rel + 9;

        let mut decoded = Vec::new();
        let buf: &[u8] = if ZlibDecoder::new(stream_bytes).read_to_end(&mut decoded).is_ok()
            && !decoded.is_empty()
        {
            &decoded
        } else {
            stream_bytes
        };
        extract_pdf_tj_strings(buf, &mut collected);
        if collected.chars().count() >= MAX_DOC_CHARS {
            break;
        }
    }
    Ok(collected.trim().to_string())
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn extract_pdf_tj_strings(buf: &[u8], out: &mut String) {
    let mut i = 0usize;
    while i < buf.len() {
        if buf[i] == b'(' {
            i += 1;
            let mut s = Vec::new();
            let mut depth = 1usize;
            while i < buf.len() && depth > 0 {
                let b = buf[i];
                if b == b'\\' && i + 1 < buf.len() {
                    i += 1;
                    match buf[i] {
                        b'n' => s.push(b'\n'),
                        b'r' => s.push(b'\r'),
                        b't' => s.push(b'\t'),
                        other => s.push(other),
                    }
                } else if b == b'(' {
                    depth += 1;
                    s.push(b);
                } else if b == b')' {
                    depth -= 1;
                    if depth > 0 {
                        s.push(b);
                    }
                } else {
                    s.push(b);
                }
                i += 1;
            }
            let text = String::from_utf8_lossy(&s);
            let printable: String = text
                .chars()
                .filter(|c| !c.is_control() || matches!(c, '\n' | '\t'))
                .collect();
            if printable.trim().len() >= 2 {
                out.push_str(printable.trim());
                out.push(' ');
            }
        } else {
            i += 1;
        }
    }
}

pub fn has_dicom_magic(path: &Path) -> bool {
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 132];
    if f.read_exact(&mut buf).is_err() {
        return false;
    }
    &buf[128..132] == b"DICM"
}

fn quick_count_folder(dir: &Path, depth: usize) -> (usize, usize, usize) {
    let mut dcm = 0usize;
    let mut docs = 0usize;
    let mut total = 0usize;
    let Ok(entries) = fs::read_dir(dir) else {
        return (0, 0, 0);
    };
    for entry in entries.flatten().take(1200) {
        let p = entry.path();
        if p.is_dir() {
            if depth > 0 {
                let (d, dc, t) = quick_count_folder(&p, depth - 1);
                dcm += d;
                docs += dc;
                total += t;
            }
            continue;
        }
        total += 1;
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(ext.as_str(), "dcm" | "dicom" | "ima") || (ext.is_empty() && has_dicom_magic(&p)) {
            dcm += 1;
        } else if matches!(
            ext.as_str(),
            "pdf" | "docx" | "txt" | "md" | "csv" | "json" | "png" | "jpg" | "jpeg" | "webp"
        ) {
            docs += 1;
        }
    }
    (dcm, docs, total)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let cut: String = s.chars().take(max_chars).collect();
    format!("{cut}\n…（文档过长，已安全截断前 {max_chars} 字符）")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn extracts_docx_text_and_handles_windows_paths() {
        let dir = tempfile::tempdir().unwrap();
        let docx_path = dir.path().join("ct_report.docx");
        {
            let f = fs::File::create(&docx_path).unwrap();
            let mut z = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            z.start_file("word/document.xml", opts).unwrap();
            z.write_all(
                r#"<?xml version="1.0" encoding="UTF-8"?>
                <w:document><w:body>
                  <w:p><w:r><w:t>胸部CT复查报告</w:t></w:r></w:p>
                  <w:p><w:r><w:t>右肺上叶见实性结节 9.5mm &amp; 边缘清晰</w:t></w:r></w:p>
                </w:body></w:document>"#
                    .as_bytes(),
            )
            .unwrap();
            z.finish().unwrap();
        }
        let att = load_attachment_from_path(&docx_path).unwrap();
        assert_eq!(att.kind, AttachmentKind::Document);
        let txt = att.extracted_text.unwrap();
        assert!(txt.contains("胸部CT复查报告"));
        assert!(txt.contains("9.5mm & 边缘清晰"));

        assert_eq!(
            display_clean_path(Path::new(r"\\?\C:\Data\CT_0068\slice.dcm")),
            "C:/Data/CT_0068/slice.dcm"
        );
    }
}
