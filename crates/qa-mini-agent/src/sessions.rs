//! Persistent multi-session chat history store for embedded Mini QuickAgent.
//!
//! Stores sessions under `<app_config_dir(app_id)>/chat_sessions.json` so users can:
//! - Create fresh conversations (`+ 新建`)
//! - Switch back to any historical session and seamlessly continue multi-turn context
//! - Search, pin, and delete past conversations across app restarts (Linux / Windows / macOS)

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::config::app_config_dir;
use crate::engine::{ChatMessage, ChatRole};

const MAX_PERSISTED_SESSIONS: usize = 60;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatSession {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub study_label: Option<String>,
    #[serde(default)]
    pub pinned: bool,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
}

impl ChatSession {
    pub fn new(id: String, study_label: Option<String>) -> Self {
        let now = now_epoch_ms();
        Self {
            id,
            title: "新对话".to_string(),
            study_label,
            pinned: false,
            created_at_ms: now,
            updated_at_ms: now,
            messages: Vec::new(),
        }
    }

    pub fn display_title(&self) -> &str {
        let t = self.title.trim();
        if t.is_empty() { "新对话" } else { t }
    }

    pub fn user_turn_count(&self) -> usize {
        self.messages
            .iter()
            .filter(|m| m.role == ChatRole::User)
            .count()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ChatSessionStore {
    pub active_session_id: Option<String>,
    pub sessions: Vec<ChatSession>,
    next_seq: u64,
}

impl ChatSessionStore {
    pub fn active_session(&self) -> Option<&ChatSession> {
        let id = self.active_session_id.as_deref()?;
        self.sessions.iter().find(|s| s.id == id)
    }

    pub fn active_session_mut(&mut self) -> Option<&mut ChatSession> {
        let id = self.active_session_id.clone()?;
        self.sessions.iter_mut().find(|s| s.id == id)
    }

    pub fn active_messages(&self) -> &[ChatMessage] {
        self.active_session()
            .map(|s| s.messages.as_slice())
            .unwrap_or(&[])
    }

    /// Create a brand-new empty session and make it active.
    /// If the currently active session is already empty, reuses it cleanly instead of spamming blanks.
    pub fn start_new_session(&mut self, study_label: Option<String>) -> String {
        if let Some(cur) = self.active_session_mut()
            && cur.messages.is_empty()
        {
            cur.study_label = study_label;
            cur.updated_at_ms = now_epoch_ms();
            return cur.id.clone();
        }
        self.next_seq = self.next_seq.saturating_add(1);
        let now = now_epoch_ms();
        let id = format!("sess-{now}-{}", self.next_seq);
        let session = ChatSession::new(id.clone(), study_label);
        self.sessions.insert(0, session);
        self.active_session_id = Some(id.clone());
        self.prune_overflow();
        id
    }

    /// Switch active session to a historical session ID so subsequent turns continue its context.
    pub fn select_session(&mut self, id: &str) -> bool {
        if self.sessions.iter().any(|s| s.id == id) {
            self.active_session_id = Some(id.to_string());
            true
        } else {
            false
        }
    }

    /// Append a message to the active session (auto-creating one if none exists) and auto-title
    /// the session from its first user prompt.
    pub fn push_message(&mut self, msg: ChatMessage, study_label: Option<&str>) {
        if self.active_session().is_none() {
            self.start_new_session(study_label.map(str::to_owned));
        }
        let now = now_epoch_ms();
        if let Some(sess) = self.active_session_mut() {
            if sess.study_label.is_none()
                && let Some(label) = study_label.map(str::trim).filter(|s| !s.is_empty())
            {
                sess.study_label = Some(label.to_string());
            }
            if msg.role == ChatRole::User
                && (sess.messages.is_empty() || sess.title == "新对话" || sess.title.trim().is_empty())
            {
                sess.title = derive_session_title(&msg.content);
            }
            sess.messages.push(msg);
            sess.updated_at_ms = now;
        }
        self.sort_sessions();
    }

    /// Toggle pin status for a session and re-sort (pinned sessions always stay on top).
    pub fn toggle_pin(&mut self, id: &str) {
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == id) {
            sess.pinned = !sess.pinned;
        }
        self.sort_sessions();
    }

    /// Delete a session by ID; if it was active, selects the next most recent session (or none).
    pub fn delete_session(&mut self, id: &str) {
        self.sessions.retain(|s| s.id != id);
        if self.active_session_id.as_deref() == Some(id) {
            self.active_session_id = self.sessions.first().map(|s| s.id.clone());
        }
    }

    /// Clear messages in the currently active session while preserving other historical sessions.
    pub fn clear_active_messages(&mut self) {
        if let Some(sess) = self.active_session_mut() {
            sess.messages.clear();
            sess.title = "新对话".to_string();
            sess.updated_at_ms = now_epoch_ms();
        }
    }

    pub fn sort_sessions(&mut self) {
        self.sessions.sort_by(|a, b| {
            b.pinned
                .cmp(&a.pinned)
                .then_with(|| b.updated_at_ms.cmp(&a.updated_at_ms))
                .then_with(|| a.id.cmp(&b.id))
        });
    }

    fn prune_overflow(&mut self) {
        self.sort_sessions();
        while self.sessions.len() > MAX_PERSISTED_SESSIONS {
            if let Some(pos) = self.sessions.iter().rposition(|s| {
                !s.pinned && self.active_session_id.as_deref() != Some(s.id.as_str())
            }) {
                self.sessions.remove(pos);
            } else {
                break;
            }
        }
    }
}

pub fn chat_sessions_path(app_id: &str) -> PathBuf {
    app_config_dir(app_id).join("chat_sessions.json")
}

pub fn load_chat_sessions(app_id: &str) -> ChatSessionStore {
    load_chat_sessions_from_path(&chat_sessions_path(app_id))
}

pub fn save_chat_sessions(app_id: &str, store: &ChatSessionStore) -> Result<PathBuf> {
    let path = chat_sessions_path(app_id);
    save_chat_sessions_to_path(&path, store)?;
    Ok(path)
}

pub fn load_chat_sessions_from_path(path: &Path) -> ChatSessionStore {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return ChatSessionStore::default();
    };
    let Ok(mut store) = serde_json::from_str::<ChatSessionStore>(&raw) else {
        return ChatSessionStore::default();
    };
    store.sort_sessions();
    if let Some(ref active) = store.active_session_id
        && !store.sessions.iter().any(|s| s.id == *active)
    {
        store.active_session_id = store.sessions.first().map(|s| s.id.clone());
    }
    store
}

pub fn save_chat_sessions_to_path(path: &Path, store: &ChatSessionStore) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create session dir {}", parent.display()))?;
    }
    let raw = serde_json::to_string_pretty(store)?;
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, &raw).is_ok() && std::fs::rename(&tmp, path).is_ok() {
        return Ok(());
    }
    std::fs::write(path, raw)
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn derive_session_title(prompt: &str) -> String {
    let single: String = prompt
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("新对话")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let count = single.chars().count();
    if count == 0 {
        "新对话".to_string()
    } else if count > 28 {
        format!("{}…", single.chars().take(27).collect::<String>())
    } else {
        single
    }
}

/// Compact relative time string matching QuickAgent's sidebar (`刚刚` / `5m` / `2h` / `3d`).
pub fn compact_relative_time(ts_ms: u64) -> String {
    let now = now_epoch_ms();
    let diff_secs = now.saturating_sub(ts_ms) / 1000;
    if diff_secs < 60 {
        "刚刚".to_string()
    } else if diff_secs < 3600 {
        format!("{}m", diff_secs / 60)
    } else if diff_secs < 86400 {
        format!("{}h", diff_secs / 3600)
    } else {
        format!("{}d", diff_secs / 86400)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user_msg(text: &str) -> ChatMessage {
        ChatMessage {
            role: ChatRole::User,
            content: text.to_string(),
            reasoning: None,
            tools: Vec::new(),
            attachments: Vec::new(),
            elapsed_ms: None,
        }
    }

    fn assistant_msg(text: &str) -> ChatMessage {
        ChatMessage {
            role: ChatRole::Assistant,
            content: text.to_string(),
            reasoning: Some("先分析结节 HU 值".into()),
            tools: Vec::new(),
            attachments: Vec::new(),
            elapsed_ms: Some(1420),
        }
    }

    #[test]
    fn creates_switches_pins_and_persists_multi_session_context() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("chat_sessions.json");

        let mut store = ChatSessionStore::default();
        let s1 = store.start_new_session(Some("LIDC-0068".into()));
        store.push_message(user_msg("分析右肺上叶结节"), Some("LIDC-0068"));
        store.push_message(assistant_msg("### 结节分析\n实性结节 9.3 mm"), Some("LIDC-0068"));
        assert_eq!(store.active_session().unwrap().title, "分析右肺上叶结节");
        assert_eq!(store.active_messages().len(), 2);

        let s2 = store.start_new_session(Some("Case-02".into()));
        assert_ne!(s1, s2);
        assert!(store.active_messages().is_empty());
        store.push_message(user_msg("导出骨骼 STL"), Some("Case-02"));
        assert_eq!(store.active_messages().len(), 1);

        // Pin s1 and switch back to continue context
        store.toggle_pin(&s1);
        assert_eq!(store.sessions[0].id, s1);
        assert!(store.select_session(&s1));
        store.push_message(user_msg("继续补充随访建议"), Some("LIDC-0068"));
        assert_eq!(store.active_messages().len(), 3);

        // Persist and reload cleanly
        save_chat_sessions_to_path(&file, &store).unwrap();
        let reloaded = load_chat_sessions_from_path(&file);
        assert_eq!(reloaded.sessions.len(), 2);
        assert_eq!(reloaded.active_session_id.as_deref(), Some(s1.as_str()));
        assert_eq!(reloaded.active_messages().len(), 3);
        assert_eq!(reloaded.active_messages()[1].elapsed_ms, Some(1420));

        // Delete active session falls back to remaining session
        let mut store2 = reloaded;
        store2.delete_session(&s1);
        assert_eq!(store2.sessions.len(), 1);
        assert_eq!(store2.active_session_id.as_deref(), Some(s2.as_str()));
    }
}
