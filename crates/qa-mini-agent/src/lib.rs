//! Embeddable Mini QuickAgent — lightweight in-process AI companion scoped strictly to a single
//! domain application (e.g. QuickDICOM, Quick3D, QuickOffice).
//!
//! Features:
//! - Domain-only tool sandbox (`MiniAgentDomain` trait — zero shell / arbitrary file access)
//! - Built-in company DeepSeek preset support (via build-time env, sidecar `ai_preset.json`, or
//!   QuickAgent `providers.yml` import) + one-click switch to DeepSeek / Ollama / OpenAI-compatible
//! - Multi-turn OpenAI-compatible tool-calling loop with optional multimodal PNG vision & cancel flag

pub mod attachment;
pub mod config;
pub mod engine;
pub mod sessions;

pub use attachment::{
    AttachmentKind, ChatAttachment, display_clean_path, extract_docx_text, has_dicom_magic,
    load_attachment_from_path, normalize_user_path,
};
pub use config::{
    BuiltinModelSource, MiniModelConfig, ModelPresetKind, import_deepseek_from_quickagent,
    load_model_config, model_config_path, save_model_config,
};
pub use engine::{
    AgentTurnOutcome, ChatMessage, ChatRole, MiniAgentDomain, ToolOutput, ToolTrace,
    fetch_available_models, run_agent_turn, run_agent_turn_with_attachments, test_model_connection,
};
pub use sessions::{
    ChatSession, ChatSessionStore, chat_sessions_path, compact_relative_time, derive_session_title,
    load_chat_sessions, save_chat_sessions,
};
