//! Shared library target for `quickdicom` CLI/MCP binary and `QuickDICOM` zero-console GUI binary.

#[allow(dead_code)]
pub mod domain_agent;
#[allow(dead_code)]
pub mod office_export;
#[cfg(feature = "gui")]
pub mod gui;
#[cfg(feature = "gui")]
pub mod gui_ai;
#[cfg(feature = "gui")]
pub mod gui_markdown;
#[cfg(feature = "gui")]
pub mod gui_panels;
#[cfg(feature = "gui")]
pub mod report_export;
