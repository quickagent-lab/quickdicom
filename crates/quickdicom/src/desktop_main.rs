//! Zero-console Windows / macOS / Linux double-clickable GUI entry point (`QuickDICOM.exe`).
//!
//! - On Windows release builds, uses the native Windows GUI subsystem (zero black CMD console flash).
//! - Supports dragging & dropping any DICOM folder or `.zip` archive onto `QuickDICOM.exe` to open it directly.

#![cfg_attr(all(target_os = "windows", not(debug_assertions)), windows_subsystem = "windows")]

fn main() {
    let initial_input = std::env::args().nth(1);
    if let Err(err) = quickdicom::gui::run_viewer(initial_input.as_deref()) {
        eprintln!("QuickDICOM 启动失败: {err:#}");
        std::process::exit(1);
    }
}
