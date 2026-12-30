//! Lightweight multi-turn OpenAI-compatible tool-calling loop for vertical apps.
//! Supports DeepSeek (`reasoning_content` / `<think>`), OpenAI, vLLM, and Ollama.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::attachment::{AttachmentKind, ChatAttachment};
use crate::config::{MiniModelConfig, is_private_or_intranet_url};

/// Output returned by a single domain tool execution.
#[derive(Debug, Clone)]
pub struct ToolOutput {
    pub text: String,
    /// Optional PNG image bytes returned by a visual inspection tool (e.g. `dicom_capture`).
    pub image_png: Option<Vec<u8>>,
    /// Set true if this tool mutated live UI/document state so the host app refreshes immediately.
    pub mutated_state: bool,
}

impl ToolOutput {
    pub fn text_only(text: impl Into<String>, mutated_state: bool) -> Self {
        Self {
            text: text.into(),
            image_png: None,
            mutated_state,
        }
    }
}

/// Domain adapter implemented by each vertical app (QuickDICOM / Quick3D / QuickOffice).
/// Scopes Mini QuickAgent strictly to the host software's safe domain tools.
pub trait MiniAgentDomain: Send + Sync {
    fn domain_name(&self) -> &str;
    fn system_prompt(&self) -> String;
    fn tool_definitions(&self) -> Vec<Value>;
    fn execute_tool(&self, name: &str, args: Value) -> Result<ToolOutput>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatRole {
    User,
    Assistant,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolTrace {
    pub name: String,
    pub args_preview: String,
    pub result_preview: String,
    pub ok: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    #[serde(default)]
    pub reasoning: Option<String>,
    #[serde(default)]
    pub tools: Vec<ToolTrace>,
    #[serde(default)]
    pub attachments: Vec<String>,
    #[serde(default)]
    pub elapsed_ms: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct AgentTurnOutcome {
    pub assistant_message: ChatMessage,
    pub mutated_state: bool,
    pub cancelled: bool,
    pub elapsed_ms: u64,
}

const MAX_TOOL_ROUNDS: usize = 10;

/// Execute one complete user turn (without attachments) against any OpenAI-compatible endpoint.
pub async fn run_agent_turn(
    cfg: &MiniModelConfig,
    domain: Arc<dyn MiniAgentDomain>,
    history: &[ChatMessage],
    user_input: &str,
    cancel: Arc<AtomicBool>,
) -> Result<AgentTurnOutcome> {
    run_agent_turn_with_attachments(cfg, domain, history, user_input, &[], cancel).await
}

/// Execute one complete user turn with optional image, document, or imaging-folder attachments.
pub async fn run_agent_turn_with_attachments(
    cfg: &MiniModelConfig,
    domain: Arc<dyn MiniAgentDomain>,
    history: &[ChatMessage],
    user_input: &str,
    attachments: &[ChatAttachment],
    cancel: Arc<AtomicBool>,
) -> Result<AgentTurnOutcome> {
    if !cfg.is_configured() {
        bail!("请先点击右上角「⚙ 模型设置」填写 Base URL 和模型名称");
    }

    let started = Instant::now();

    let mut messages: Vec<Value> = vec![json!({
        "role": "system",
        "content": domain.system_prompt(),
    })];

    // Keep recent conversation turns compact (last 12 messages)
    let keep_from = history.len().saturating_sub(12);
    for msg in &history[keep_from..] {
        messages.push(json!({
            "role": match msg.role {
                ChatRole::User => "user",
                ChatRole::Assistant => "assistant",
            },
            "content": msg.content,
        }));
    }

    // Build current user turn with extracted document text, imaging paths, and optional multimodal images
    let mut prompt_buf = user_input.to_string();
    let mut vision_parts: Vec<Value> = Vec::new();
    let mut non_vision_img_count = 0usize;

    if !attachments.is_empty() {
        prompt_buf.push_str("\n\n<attached_files>\n");
        for att in attachments {
            prompt_buf.push_str(&format!(
                "- 名称: {} | 类型: {:?} | 路径: {} | 摘要: {}\n",
                att.name, att.kind, att.path, att.summary
            ));
            if let Some(ref txt) = att.extracted_text {
                prompt_buf.push_str(&format!(
                    "  <document_content name=\"{}\">\n{}\n  </document_content>\n",
                    att.name, txt
                ));
            }
            if att.kind == AttachmentKind::Image {
                if cfg.enable_vision
                    && let Some(ref bytes) = att.image_bytes
                {
                    let mime = att.mime_type.as_deref().unwrap_or("image/png");
                    let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
                    vision_parts.push(json!({
                        "type": "image_url",
                        "image_url": { "url": format!("data:{mime};base64,{b64}") }
                    }));
                } else {
                    non_vision_img_count += 1;
                }
            }
        }
        if non_vision_img_count > 0 {
            prompt_buf.push_str(
                "提示：用户附加了图片，但当前模型配置未开启多模态看图（enable_vision=false），\
                 请告知用户可在「⚙ 模型设置」中勾选「开启多模态看图」并选择支持视觉的模型以直接识别图片内容。\n",
            );
        }
        prompt_buf.push_str("</attached_files>");
    }

    if vision_parts.is_empty() {
        messages.push(json!({
            "role": "user",
            "content": prompt_buf,
        }));
    } else {
        let mut parts = Vec::with_capacity(1 + vision_parts.len());
        parts.push(json!({ "type": "text", "text": prompt_buf }));
        parts.extend(vision_parts);
        messages.push(json!({
            "role": "user",
            "content": parts,
        }));
    }

    let tools_schema: Vec<Value> = domain
        .tool_definitions()
        .into_iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["inputSchema"],
                }
            })
        })
        .collect();

    let mut traces = Vec::new();
    let mut mutated_any = false;
    let mut all_reasoning = Vec::new();
    let endpoint = cfg.completions_url();

    for _round in 0..MAX_TOOL_ROUNDS {
        if cancel.load(Ordering::Acquire) {
            let elapsed_ms = started.elapsed().as_millis() as u64;
            return Ok(AgentTurnOutcome {
                assistant_message: ChatMessage {
                    role: ChatRole::Assistant,
                    content: "已停止当前执行。".into(),
                    reasoning: None,
                    tools: traces,
                    attachments: Vec::new(),
                    elapsed_ms: Some(elapsed_ms),
                },
                mutated_state: mutated_any,
                cancelled: true,
                elapsed_ms,
            });
        }

        let mut body = json!({
            "model": cfg.model.trim(),
            "messages": messages,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens.clamp(256, 16384),
        });
        if !tools_schema.is_empty() {
            body["tools"] = Value::Array(tools_schema.clone());
            body["tool_choice"] = json!("auto");
        }

        let resp = send_with_proxy_fallback(cfg, 120, |client| {
            let mut req = client.post(&endpoint).json(&body);
            if !cfg.api_key.trim().is_empty() {
                req = req.bearer_auth(cfg.api_key.trim());
            }
            req
        })
        .await?;
        let status = resp.status();
        let raw_text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            let snippet: String = raw_text.chars().take(360).collect();
            bail!("模型接口返回 HTTP {status}：{snippet}");
        }

        let parsed: Value = serde_json::from_str(&raw_text)
            .with_context(|| format!("模型返回非 JSON 响应：{}", &raw_text.chars().take(200).collect::<String>()))?;
        let message = parsed["choices"]
            .get(0)
            .and_then(|c| c.get("message"))
            .ok_or_else(|| anyhow!("模型响应缺少 choices[0].message"))?;

        let raw_content = message["content"].as_str().unwrap_or("").to_string();
        let (clean_content, think_block) = strip_think_tags(&raw_content);
        if let Some(rc) = message["reasoning_content"]
            .as_str()
            .or_else(|| message["reasoning"].as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            all_reasoning.push(rc.to_string());
        } else if let Some(tb) = think_block {
            all_reasoning.push(tb);
        }

        let tool_calls = message["tool_calls"]
            .as_array()
            .cloned()
            .unwrap_or_default();

        if tool_calls.is_empty() {
            let elapsed_ms = started.elapsed().as_millis() as u64;
            return Ok(AgentTurnOutcome {
                assistant_message: ChatMessage {
                    role: ChatRole::Assistant,
                    content: if clean_content.is_empty() {
                        "已完成操作。".into()
                    } else {
                        clean_content
                    },
                    reasoning: (!all_reasoning.is_empty()).then(|| all_reasoning.join("\n\n")),
                    tools: traces,
                    attachments: Vec::new(),
                    elapsed_ms: Some(elapsed_ms),
                },
                mutated_state: mutated_any,
                cancelled: false,
                elapsed_ms,
            });
        }

        // Push assistant tool_call turn back into conversation
        messages.push(json!({
            "role": "assistant",
            "content": if raw_content.is_empty() { Value::Null } else { json!(raw_content) },
            "tool_calls": tool_calls,
        }));

        // Execute every tool call strictly inside the host domain sandbox
        let mut pending_images: Vec<Vec<u8>> = Vec::new();
        for tc in &tool_calls {
            let call_id = tc["id"].as_str().unwrap_or("call_0");
            let fn_name = tc["function"]["name"].as_str().unwrap_or("");
            let args_raw = tc["function"]["arguments"].as_str().unwrap_or("{}");
            let args_val: Value = serde_json::from_str(args_raw).unwrap_or_else(|_| json!({}));
            let args_preview: String = args_raw.chars().take(110).collect();

            let dom = Arc::clone(&domain);
            let fn_name_owned = fn_name.to_string();
            let tool_res = tokio::task::spawn_blocking(move || dom.execute_tool(&fn_name_owned, args_val))
                .await
                .unwrap_or_else(|e| Err(anyhow!("tool worker panic: {e}")));
            match tool_res {
                Ok(out) => {
                    if out.mutated_state {
                        mutated_any = true;
                    }
                    let res_preview: String = out.text.chars().take(140).collect();
                    traces.push(ToolTrace {
                        name: fn_name.to_string(),
                        args_preview,
                        result_preview: res_preview,
                        ok: true,
                    });
                    if cfg.enable_vision
                        && let Some(png) = out.image_png
                    {
                        pending_images.push(png);
                    }
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": truncate_tool_output(&out.text, 6000),
                    }));
                }
                Err(err) => {
                    let err_msg = format!("Error: {err}");
                    traces.push(ToolTrace {
                        name: fn_name.to_string(),
                        args_preview,
                        result_preview: err_msg.chars().take(140).collect(),
                        ok: false,
                    });
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": err_msg,
                    }));
                }
            }
        }

        // If multimodal vision is enabled and a tool captured PNGs, attach them cleanly
        if !pending_images.is_empty() {
            let mut parts = vec![json!({
                "type": "text",
                "text": "以下是工具最新渲染的影像截图，请结合图像与数值继续分析："
            })];
            for png in pending_images.into_iter().take(2) {
                let b64 = base64::engine::general_purpose::STANDARD.encode(png);
                parts.push(json!({
                    "type": "image_url",
                    "image_url": { "url": format!("data:image/png;base64,{b64}") }
                }));
            }
            messages.push(json!({
                "role": "user",
                "content": parts,
            }));
        }
    }

    let elapsed_ms = started.elapsed().as_millis() as u64;
    Ok(AgentTurnOutcome {
        assistant_message: ChatMessage {
            role: ChatRole::Assistant,
            content: "已执行多步软件操作，达到单轮工具上限；如需继续请直接告诉我下一步指令。".into(),
            reasoning: (!all_reasoning.is_empty()).then(|| all_reasoning.join("\n\n")),
            tools: traces,
            attachments: Vec::new(),
            elapsed_ms: Some(elapsed_ms),
        },
        mutated_state: mutated_any,
        cancelled: false,
        elapsed_ms,
    })
}

fn build_http_client(
    use_proxy: bool,
    timeout_secs: u64,
) -> Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder()
        .timeout(Duration::from_secs(timeout_secs))
        .user_agent("Mozilla/5.0 (compatible; QuickDICOM/0.6)");
    if !use_proxy {
        builder = builder.no_proxy();
    }
    builder.build().context("failed to build HTTP client")
}

/// Send an async HTTP request directly on Tokio (matching QuickAgent's `reqwest::Client`),
/// with automatic Direct <-> OS System Proxy fallback and zero `reqwest::blocking` overhead.
async fn send_with_proxy_fallback<F>(
    cfg: &MiniModelConfig,
    timeout_secs: u64,
    build_req: F,
) -> Result<reqwest::Response>
where
    F: Fn(&reqwest::Client) -> reqwest::RequestBuilder,
{
    let intranet = cfg.intranet_only || is_private_or_intranet_url(&cfg.normalized_base_url());
    let first_proxy = !intranet;
    let per_try = Duration::from_secs(timeout_secs);

    let first_client = build_http_client(first_proxy, timeout_secs)?;
    let first_res = tokio::time::timeout(per_try, build_req(&first_client).send()).await;
    match first_res {
        Ok(Ok(resp)) => Ok(resp),
        Ok(Err(first_err)) => {
            let second_client = build_http_client(!first_proxy, timeout_secs)?;
            match tokio::time::timeout(per_try, build_req(&second_client).send()).await {
                Ok(Ok(resp)) => Ok(resp),
                Ok(Err(second_err)) => Err(friendly_network_error_pair(
                    cfg,
                    first_proxy,
                    &format_error_chain(&first_err),
                    &format_error_chain(&second_err),
                )),
                Err(_) => Err(friendly_network_error_pair(
                    cfg,
                    first_proxy,
                    &format_error_chain(&first_err),
                    &format!("timeout ({timeout_secs}s)"),
                )),
            }
        }
        Err(_) => {
            let second_client = build_http_client(!first_proxy, timeout_secs)?;
            match tokio::time::timeout(per_try, build_req(&second_client).send()).await {
                Ok(Ok(resp)) => Ok(resp),
                Ok(Err(second_err)) => Err(friendly_network_error_pair(
                    cfg,
                    first_proxy,
                    &format!("timeout ({timeout_secs}s)"),
                    &format_error_chain(&second_err),
                )),
                Err(_) => Err(friendly_network_error_pair(
                    cfg,
                    first_proxy,
                    &format!("timeout ({timeout_secs}s)"),
                    &format!("timeout ({timeout_secs}s)"),
                )),
            }
        }
    }
}

/// Query an OpenAI-compatible `/v1/models` (or Ollama `/api/tags`) endpoint and return sorted model IDs.
pub async fn fetch_available_models(cfg: &MiniModelConfig) -> Result<Vec<String>> {
    let candidates = cfg.models_candidate_urls();
    if candidates.is_empty() {
        bail!("请先填写 API Base URL（例如 http://内网地址:端口/v1）");
    }

    let mut last_err: Option<anyhow::Error> = None;
    for endpoint in &candidates {
        let resp = match send_with_proxy_fallback(cfg, 12, |client| {
            let mut req = client.get(endpoint);
            if !cfg.api_key.trim().is_empty() {
                req = req.bearer_auth(cfg.api_key.trim());
            }
            req
        })
        .await
        {
            Ok(r) => r,
            Err(e) => {
                last_err = Some(anyhow!("请求 {endpoint} 失败：{e}"));
                break;
            }
        };
        let status = resp.status();
        let raw = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            let snippet: String = raw.chars().take(180).collect();
            last_err = Some(anyhow!("请求 {endpoint} 返回 HTTP {status}：{snippet}"));
            if matches!(status.as_u16(), 404 | 405) {
                continue;
            }
            break;
        }
        match serde_json::from_str::<Value>(&raw) {
            Ok(parsed) => {
                let ids = parse_models_json(&parsed);
                if !ids.is_empty() {
                    return Ok(ids);
                }
                last_err = Some(anyhow!(
                    "接口 {endpoint} 返回成功，但未解析到可用模型 ID"
                ));
            }
            Err(e) => {
                last_err = Some(anyhow!(
                    "接口 {endpoint} 返回非 JSON（{e}）：{}",
                    raw.chars().take(140).collect::<String>()
                ));
            }
        }
    }

    Err(last_err.unwrap_or_else(|| anyhow!("获取模型列表失败")))
}

fn parse_models_json(val: &Value) -> Vec<String> {
    let mut out = Vec::new();
    // Standard OpenAI / vLLM / SGLang / LiteLLM / DeepSeek: { "data": [ { "id": "..." } ] }
    if let Some(arr) = val.get("data").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(id) = item
                .get("id")
                .or_else(|| item.get("name"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                out.push(id.to_string());
            } else if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                out.push(s.to_string());
            }
        }
    }
    // Ollama native fallback: { "models": [ { "name": "..." } ] }
    if out.is_empty()
        && let Some(arr) = val.get("models").and_then(|v| v.as_array())
    {
        for item in arr {
            if let Some(id) = item
                .get("id")
                .or_else(|| item.get("name"))
                .or_else(|| item.get("model"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                out.push(id.to_string());
            }
        }
    }
    // Plain array fallback: [ "model-a", ... ]
    if out.is_empty()
        && let Some(arr) = val.as_array()
    {
        for item in arr {
            if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                out.push(s.to_string());
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Quick connectivity probe used by the "测试连接" button in the Model Settings modal.
pub async fn test_model_connection(cfg: &MiniModelConfig) -> Result<String> {
    if cfg.normalized_base_url().is_empty() {
        bail!("请先填写 API Base URL（例如 http://内网地址:端口/v1）");
    }
    if cfg.model.trim().is_empty() {
        bail!("请填写模型名称，或先点击上方「获取模型」自动拉取");
    }
    let started = Instant::now();
    let endpoint = cfg.completions_url();
    let body = json!({
        "model": cfg.model.trim(),
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 32,
        "temperature": 0.0,
    });
    let resp = send_with_proxy_fallback(cfg, 20, |client| {
        let mut req = client.post(&endpoint).json(&body);
        if !cfg.api_key.trim().is_empty() {
            req = req.bearer_auth(cfg.api_key.trim());
        }
        req
    })
    .await?;
    let status = resp.status();
    let raw = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        let snippet: String = raw.chars().take(220).collect();
        if status.as_u16() == 404 {
            bail!("HTTP {status}：{snippet}\n提示：模型 ID 不存在，请点击上方「获取模型」自动拉取可用模型！");
        }
        bail!("HTTP {status}：{snippet}");
    }
    let ms = started.elapsed().as_millis();
    Ok(format!("连接成功 ({} · {ms} ms)", cfg.model.trim()))
}

fn format_error_chain(err: &dyn std::error::Error) -> String {
    let mut parts = Vec::new();
    let mut cur: Option<&dyn std::error::Error> = Some(err);
    while let Some(e) = cur {
        let s = e.to_string();
        if parts.last().map(String::as_str) != Some(s.as_str()) {
            parts.push(s);
        }
        cur = e.source();
    }
    parts.join(" -> ")
}

fn friendly_network_error_pair(
    cfg: &MiniModelConfig,
    first_was_proxy: bool,
    first_chain: &str,
    second_chain: &str,
) -> anyhow::Error {
    let intranet = cfg.intranet_only || is_private_or_intranet_url(&cfg.normalized_base_url());
    let (direct_chain, proxy_chain) = if first_was_proxy {
        (second_chain, first_chain)
    } else {
        (first_chain, second_chain)
    };
    if intranet {
        anyhow!(
            "无法连接内网模型 ({})：请检查本机防火墙/安全软件(如天擎)是否拦截了 QuickDICOM.exe 联网。\n直连：{direct_chain}\n系统代理：{proxy_chain}",
            cfg.normalized_base_url()
        )
    } else {
        anyhow!(
            "请求模型接口失败 ({})。\n系统代理：{proxy_chain}\n直连：{direct_chain}",
            cfg.normalized_base_url()
        )
    }
}

fn strip_think_tags(raw: &str) -> (String, Option<String>) {
    if let (Some(s), Some(e)) = (raw.find("<think>"), raw.find("</think>"))
        && e > s + 7
    {
        let thought = raw[s + 7..e].trim().to_string();
        let rest = format!("{}{}", &raw[..s], &raw[e + 8..]).trim().to_string();
        return (rest, (!thought.is_empty()).then_some(thought));
    }
    (raw.trim().to_string(), None)
}

fn truncate_tool_output(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let head: String = s.chars().take(max_chars).collect();
        format!("{head}\n…(truncated)")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_think_tags_cleanly() {
        let (clean, thought) = strip_think_tags("<think>检查肺窗和结节位置</think>\n已切换肺窗。");
        assert_eq!(clean, "已切换肺窗。");
        assert_eq!(thought.as_deref(), Some("检查肺窗和结节位置"));
    }

    #[test]
    fn parses_openai_and_ollama_models_payloads() {
        let v1 = json!({
            "object": "list",
            "data": [
                { "id": "qwen4-35b-a3b", "object": "model" },
                { "id": "deepseek-r1", "object": "model" }
            ]
        });
        assert_eq!(parse_models_json(&v1), vec!["deepseek-r1", "qwen4-35b-a3b"]);

        let ollama = json!({
            "models": [
                { "name": "qwen2.5:14b" }
            ]
        });
        assert_eq!(parse_models_json(&ollama), vec!["qwen2.5:14b"]);
    }
}
