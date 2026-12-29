//! Persistent model configuration with built-in company DeepSeek preset support.
//!
//! Resolution order (highest priority first):
//! 1. User-saved `<config_dir>/<app_id>/mini_agent.json`
//! 2. Runtime env overrides (`QA_MINI_BASE_URL` / `QA_MINI_API_KEY` / `QA_MINI_MODEL`)
//! 3. Sidecar `ai_preset.json` next to the executable (ideal for internal company green packages!)
//! 4. Compile-time built-in company DeepSeek (`QA_BUILTIN_DEEPSEEK_URL` / `QA_BUILTIN_DEEPSEEK_KEY` / `QA_BUILTIN_DEEPSEEK_MODEL`)
//! 5. Auto-imported DeepSeek route from an existing local QuickAgent `providers.yml`
//! 6. Clean default preset (DeepSeek OpenAI-compatible)

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelPresetKind {
    #[default]
    BuiltinCompanyDeepSeek,
    DeepSeekOfficial,
    LocalOllama,
    OpenAiCompatible,
    Custom,
}

impl ModelPresetKind {
    pub const ALL: [Self; 5] = [
        Self::BuiltinCompanyDeepSeek,
        Self::DeepSeekOfficial,
        Self::LocalOllama,
        Self::OpenAiCompatible,
        Self::Custom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::BuiltinCompanyDeepSeek => "内置 DeepSeek (公司内网)",
            Self::DeepSeekOfficial => "DeepSeek 官方 API",
            Self::LocalOllama => "本地 Ollama (院内离线)",
            Self::OpenAiCompatible => "OpenAI / 兼容接口",
            Self::Custom => "自定义接口",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuiltinModelSource {
    pub label: String,
    pub intranet_only: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MiniModelConfig {
    pub preset: ModelPresetKind,
    pub display_name: String,
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub enable_vision: bool,
    pub max_tokens: u32,
    pub temperature: f32,
    pub intranet_only: bool,
}

impl Default for MiniModelConfig {
    fn default() -> Self {
        Self::for_preset(ModelPresetKind::BuiltinCompanyDeepSeek)
    }
}

impl MiniModelConfig {
    /// Construct clean defaults for a given preset.
    /// For `BuiltinCompanyDeepSeek`, reads optional compile-time `QA_BUILTIN_DEEPSEEK_*`
    /// or sidecar `ai_preset.json` so public source never hardcodes internal company endpoints.
    pub fn for_preset(preset: ModelPresetKind) -> Self {
        match preset {
            ModelPresetKind::BuiltinCompanyDeepSeek => {
                if let Some(sidecar) = load_sidecar_preset() {
                    return sidecar;
                }
                if let Some(url) = option_env!("QA_BUILTIN_DEEPSEEK_URL")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let key = option_env!("QA_BUILTIN_DEEPSEEK_KEY")
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let model = option_env!("QA_BUILTIN_DEEPSEEK_MODEL")
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("deepseek-chat")
                        .to_string();
                    return Self {
                        preset,
                        display_name: "内置 DeepSeek (公司内网)".into(),
                        base_url: url.to_string(),
                        api_key: key,
                        model,
                        enable_vision: false,
                        max_tokens: 4096,
                        temperature: 0.2,
                        intranet_only: true,
                    };
                }
                if let Some(imported) = import_deepseek_from_quickagent() {
                    return imported;
                }
                Self {
                    preset,
                    display_name: "内置 DeepSeek (公司内网)".into(),
                    base_url: "https://api.deepseek.com/v1".into(),
                    api_key: String::new(),
                    model: "deepseek-chat".into(),
                    enable_vision: false,
                    max_tokens: 4096,
                    temperature: 0.2,
                    intranet_only: true,
                }
            }
            ModelPresetKind::DeepSeekOfficial => Self {
                preset,
                display_name: "DeepSeek 官方".into(),
                base_url: "https://api.deepseek.com/v1".into(),
                api_key: String::new(),
                model: "deepseek-chat".into(),
                enable_vision: false,
                max_tokens: 4096,
                temperature: 0.2,
                intranet_only: false,
            },
            ModelPresetKind::LocalOllama => Self {
                preset,
                display_name: "本地 Ollama".into(),
                base_url: "http://127.0.0.1:11434/v1".into(),
                api_key: "ollama".into(),
                model: "qwen2.5:7b".into(),
                enable_vision: false,
                max_tokens: 4096,
                temperature: 0.2,
                intranet_only: false,
            },
            ModelPresetKind::OpenAiCompatible => Self {
                preset,
                display_name: "OpenAI 兼容".into(),
                base_url: "https://api.openai.com/v1".into(),
                api_key: String::new(),
                model: "gpt-4o".into(),
                enable_vision: true,
                max_tokens: 4096,
                temperature: 0.2,
                intranet_only: false,
            },
            ModelPresetKind::Custom => Self {
                preset,
                display_name: "自定义模型".into(),
                base_url: String::new(),
                api_key: String::new(),
                model: String::new(),
                enable_vision: false,
                max_tokens: 4096,
                temperature: 0.2,
                intranet_only: false,
            },
        }
    }

    /// Normalize user-entered Base URL (trims whitespace, quotes, invisible chars,
    /// full-width Chinese punctuation, and adds `http://` if scheme is omitted).
    pub fn normalized_base_url(&self) -> String {
        sanitize_base_url(&self.base_url)
    }

    /// Normalize the chat completions endpoint URL (`.../chat/completions`).
    pub fn completions_url(&self) -> String {
        let base = self.normalized_base_url();
        if base.ends_with("/chat/completions") {
            base
        } else if extract_origin(&base).as_deref() == Some(base.as_str()) {
            // Bare `http://host:port` without `/v1` -> OpenAI standard `/v1/chat/completions`
            format!("{base}/v1/chat/completions")
        } else {
            format!("{base}/chat/completions")
        }
    }

    /// Normalize the OpenAI-compatible models list endpoint URL (`.../models`).
    pub fn models_url(&self) -> String {
        let base = self.normalized_base_url();
        if let Some(prefix) = base.strip_suffix("/chat/completions") {
            format!("{prefix}/models")
        } else if base.ends_with("/models") {
            base
        } else {
            format!("{base}/models")
        }
    }

    /// Candidate endpoints to probe when fetching available models (OpenAI `/v1/models`
    /// plus `/v1/models` & Ollama `/api/tags` fallbacks if the user omitted `/v1`).
    pub fn models_candidate_urls(&self) -> Vec<String> {
        let base = self.normalized_base_url();
        if base.is_empty() {
            return Vec::new();
        }
        let mut urls = vec![self.models_url()];
        if !base.ends_with("/v1")
            && !base.ends_with("/models")
            && !base.ends_with("/chat/completions")
        {
            let v1_models = format!("{base}/v1/models");
            if !urls.contains(&v1_models) {
                urls.push(v1_models);
            }
        }
        if let Some(origin) = extract_origin(&base) {
            let ollama_tags = format!("{origin}/api/tags");
            if !urls.contains(&ollama_tags) {
                urls.push(ollama_tags);
            }
        }
        urls
    }

    pub fn is_configured(&self) -> bool {
        !self.normalized_base_url().is_empty() && !self.model.trim().is_empty()
    }
}

pub fn sanitize_base_url(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|c| !matches!(c, '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{FEFF}'))
        .map(|c| match c {
            '：' => ':',
            '／' => '/',
            _ => c,
        })
        .collect();
    let trimmed = cleaned
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '`'))
        .trim()
        .trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    }
}

fn extract_origin(url: &str) -> Option<String> {
    let scheme_end = url.find("://")?;
    let after_scheme = &url[scheme_end + 3..];
    let host_end = after_scheme.find('/').unwrap_or(after_scheme.len());
    if host_end == 0 {
        return None;
    }
    Some(url[..scheme_end + 3 + host_end].to_string())
}

/// Cross-platform per-app config directory (Linux XDG / Windows %APPDATA% / macOS Application Support).
pub fn app_config_dir(app_id: &str) -> PathBuf {
    app_config_dir_from(app_id, |k| std::env::var_os(k), cfg!(windows), cfg!(target_os = "macos"))
}

fn app_config_dir_from(
    app_id: &str,
    var: impl Fn(&str) -> Option<std::ffi::OsString>,
    windows: bool,
    macos: bool,
) -> PathBuf {
    if windows {
        if let Some(appdata) = var("APPDATA").filter(|v| !v.is_empty()) {
            return PathBuf::from(appdata).join(app_id);
        }
        if let Some(profile) = var("USERPROFILE").filter(|v| !v.is_empty()) {
            return PathBuf::from(profile)
                .join("AppData")
                .join("Roaming")
                .join(app_id);
        }
    } else if macos {
        if let Some(home) = var("HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join(app_id);
        }
    } else {
        if let Some(xdg) = var("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(xdg).join(app_id);
        }
        if let Some(home) = var("HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(home).join(".config").join(app_id);
        }
    }
    std::env::temp_dir().join(app_id)
}

pub fn model_config_path(app_id: &str) -> PathBuf {
    app_config_dir(app_id).join("mini_agent.json")
}

/// Load persisted `MiniModelConfig` or resolve built-in / sidecar / env / QuickAgent defaults.
pub fn load_model_config(app_id: &str) -> MiniModelConfig {
    let path = model_config_path(app_id);
    if let Ok(raw) = std::fs::read_to_string(&path)
        && let Ok(mut cfg) = serde_json::from_str::<MiniModelConfig>(&raw)
    {
        apply_env_overrides(&mut cfg);
        return cfg;
    }
    let mut cfg = MiniModelConfig::for_preset(ModelPresetKind::BuiltinCompanyDeepSeek);
    apply_env_overrides(&mut cfg);
    cfg
}

pub fn save_model_config(app_id: &str, cfg: &MiniModelConfig) -> Result<PathBuf> {
    let path = model_config_path(app_id);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create config dir {}", parent.display()))?;
    }
    let raw = serde_json::to_string_pretty(cfg)?;
    std::fs::write(&path, raw)
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(path)
}

fn apply_env_overrides(cfg: &mut MiniModelConfig) {
    if let Ok(v) = std::env::var("QA_MINI_BASE_URL")
        && !v.trim().is_empty()
    {
        cfg.base_url = v.trim().to_string();
    }
    if let Ok(v) = std::env::var("QA_MINI_API_KEY")
        && !v.trim().is_empty()
    {
        cfg.api_key = v.trim().to_string();
    }
    if let Ok(v) = std::env::var("QA_MINI_MODEL")
        && !v.trim().is_empty()
    {
        cfg.model = v.trim().to_string();
    }
}

/// Look for an optional sidecar `ai_preset.json` beside the executable or current directory.
/// This allows distributing an internal company package with pre-wired intranet DeepSeek config
/// without ever committing private company URLs or keys into the public repository.
fn load_sidecar_preset() -> Option<MiniModelConfig> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("ai_preset.json"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("ai_preset.json"));
    }
    for path in candidates {
        if let Ok(raw) = std::fs::read_to_string(&path)
            && let Ok(mut cfg) = serde_json::from_str::<MiniModelConfig>(&raw)
        {
            if cfg.display_name.trim().is_empty() {
                cfg.display_name = "内置 DeepSeek (公司内网)".into();
            }
            return Some(cfg);
        }
    }
    None
}

/// Attempt to auto-import an existing DeepSeek provider from the host's QuickAgent `providers.yml`.
/// Supports standard QuickAgent YAML (`providers:` -> `deepseek` entry) with zero extra YAML crates.
pub fn import_deepseek_from_quickagent() -> Option<MiniModelConfig> {
    let qa_dir = app_config_dir("quickagent");
    let providers_path = qa_dir.join("providers.yml");
    parse_deepseek_from_providers_file(&providers_path)
}

fn parse_deepseek_from_providers_file(path: &Path) -> Option<MiniModelConfig> {
    let text = std::fs::read_to_string(path).ok()?;
    // Support JSON-formatted providers.yml as well as standard indented YAML
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) {
        return extract_deepseek_from_json(&val);
    }
    extract_deepseek_from_yaml_lines(&text)
}

fn extract_deepseek_from_json(val: &serde_json::Value) -> Option<MiniModelConfig> {
    let providers = val
        .as_array()
        .and_then(|arr| {
            arr.iter()
                .find(|item| item["id"].as_str() == Some("llm-pi-ai"))
                .and_then(|item| item["config"]["providers"].as_object())
        })
        .or_else(|| val.get("providers").and_then(|v| v.as_object()))?;

    let (id, entry) = providers
        .iter()
        .find(|(k, _)| k.to_ascii_lowercase().contains("deepseek"))?;
    let base_url = entry["baseURL"]
        .as_str()
        .or_else(|| entry["base_url"].as_str())?
        .trim()
        .to_string();
    let api_key = entry["apiKey"]
        .as_str()
        .or_else(|| entry["api_key"].as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let model = entry["models"]
        .as_array()
        .and_then(|arr| arr.first())
        .and_then(|m| m.as_str().or_else(|| m["id"].as_str()))
        .unwrap_or("deepseek-chat")
        .trim()
        .to_string();
    let intranet = is_private_or_intranet_url(&base_url);
    Some(MiniModelConfig {
        preset: if intranet {
            ModelPresetKind::BuiltinCompanyDeepSeek
        } else {
            ModelPresetKind::DeepSeekOfficial
        },
        display_name: if intranet {
            format!("内置 DeepSeek ({id})")
        } else {
            format!("QuickAgent · {id}")
        },
        base_url,
        api_key,
        model,
        enable_vision: false,
        max_tokens: 4096,
        temperature: 0.2,
        intranet_only: intranet,
    })
}

fn extract_deepseek_from_yaml_lines(text: &str) -> Option<MiniModelConfig> {
    let mut in_ds = false;
    let mut ds_indent = 0usize;
    let mut base_url = String::new();
    let mut api_key = String::new();
    let mut model = String::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        if !in_ds {
            if let Some(key) = trimmed.strip_suffix(':')
                && key.to_ascii_lowercase().contains("deepseek")
            {
                in_ds = true;
                ds_indent = indent;
            }
            continue;
        }
        if indent <= ds_indent {
            break;
        }
        if let Some(rest) = trimmed
            .strip_prefix("baseURL:")
            .or_else(|| trimmed.strip_prefix("base_url:"))
        {
            base_url = unquote(rest);
        } else if let Some(rest) = trimmed
            .strip_prefix("apiKey:")
            .or_else(|| trimmed.strip_prefix("api_key:"))
        {
            api_key = unquote(rest);
        } else if model.is_empty()
            && let Some(rest) = trimmed
                .strip_prefix("- id:")
                .or_else(|| trimmed.strip_prefix("id:"))
        {
            model = unquote(rest);
        }
    }

    if base_url.is_empty() {
        return None;
    }
    if model.is_empty() {
        model = "deepseek-chat".into();
    }
    let intranet = is_private_or_intranet_url(&base_url);
    Some(MiniModelConfig {
        preset: if intranet {
            ModelPresetKind::BuiltinCompanyDeepSeek
        } else {
            ModelPresetKind::DeepSeekOfficial
        },
        display_name: if intranet {
            "内置 DeepSeek (公司内网)".into()
        } else {
            "QuickAgent DeepSeek".into()
        },
        base_url,
        api_key,
        model,
        enable_vision: false,
        max_tokens: 4096,
        temperature: 0.2,
        intranet_only: intranet,
    })
}

fn unquote(raw: &str) -> String {
    raw.trim()
        .trim_matches('"')
        .trim_matches('\'')
        .trim()
        .to_string()
}

pub fn is_private_or_intranet_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    let host = lower
        .split("://")
        .nth(1)
        .unwrap_or(&lower)
        .split('/')
        .next()
        .unwrap_or("")
        .split(':')
        .next()
        .unwrap_or("");
    host == "localhost"
        || host.starts_with("127.")
        || host.starts_with("10.")
        || host.starts_with("192.168.")
        || host.starts_with("172.")
        || host.ends_with(".local")
        || host.ends_with(".internal")
        || host.ends_with(".lan")
        || (!host.is_empty() && !host.contains('.'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_intranet_deepseek_from_yaml_and_detects_intranet() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("providers.yml");
        std::fs::write(
            &path,
            r#"
- id: llm-pi-ai
  config:
    providers:
      deepseek:
        baseURL: "http://10.10.20.30:8000/v1"
        apiKey: "internal-token"
        models:
          - id: "deepseek-r1-company"
"#,
        )
        .unwrap();
        let cfg = parse_deepseek_from_providers_file(&path).expect("parsed deepseek");
        assert_eq!(cfg.base_url, "http://10.10.20.30:8000/v1");
        assert_eq!(cfg.api_key, "internal-token");
        assert_eq!(cfg.model, "deepseek-r1-company");
        assert!(cfg.intranet_only);
        assert_eq!(cfg.preset, ModelPresetKind::BuiltinCompanyDeepSeek);
    }

    #[test]
    fn windows_config_dir_uses_appdata() {
        let dir = app_config_dir_from(
            "quickdicom",
            |k| (k == "APPDATA").then(|| std::ffi::OsString::from(r"C:\Users\Doc\AppData\Roaming")),
            true,
            false,
        );
        assert!(dir.to_string_lossy().contains("quickdicom"));
        assert!(dir.to_string_lossy().contains("Roaming"));
    }

    #[test]
    fn sanitizes_base_url_and_builds_models_candidates() {
        let mut cfg = MiniModelConfig::default();
        cfg.base_url = "  192.168.1.10：8000／  ".into();
        assert_eq!(cfg.normalized_base_url(), "http://192.168.1.10:8000");
        assert_eq!(
            cfg.models_candidate_urls(),
            vec![
                "http://192.168.1.10:8000/models",
                "http://192.168.1.10:8000/v1/models",
                "http://192.168.1.10:8000/api/tags",
            ]
        );
        cfg.base_url = "http://192.168.1.10:8000/v1/".into();
        assert_eq!(cfg.models_url(), "http://192.168.1.10:8000/v1/models");
    }
}
