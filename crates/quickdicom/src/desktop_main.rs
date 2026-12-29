//! Zero-console Windows / macOS / Linux double-clickable GUI entry point (`QuickDICOM.exe`).
//!
//! - Uses a distinct filename (`QuickDICOM.exe` vs `quickdicom-cli.exe`) so case-insensitive
//!   Windows NTFS / macOS APFS never overwrite the GUI binary with the CLI binary.
//! - On Windows release builds, uses the native Windows GUI subsystem (zero black CMD flash).
//! - Supports dragging & dropping any DICOM folder or `.zip` archive onto `QuickDICOM.exe`.
//! - Writes any unexpected panic or startup failure to `%TEMP%/quickdicom_error.log` and shows
//!   a native OS dialog instead of exiting silently.

#![cfg_attr(all(target_os = "windows", not(debug_assertions)), windows_subsystem = "windows")]

fn report_fatal_error(msg: &str) {
    let log_path = std::env::temp_dir().join("quickdicom_error.log");
    let _ = std::fs::write(&log_path, msg);
    eprintln!("{msg}");
    let _ = rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Error)
        .set_title("QuickDICOM 启动异常")
        .set_description(format!(
            "{msg}\n\n详细日志已保存至：{}",
            log_path.display()
        ))
        .show();
}

fn main() {
    std::panic::set_hook(Box::new(|info| {
        report_fatal_error(&format!("QuickDICOM 运行时发生异常：\n{info}"));
    }));

    let initial_input = std::env::args().nth(1);
    if let Err(err) = quickdicom::gui::run_viewer(initial_input.as_deref()) {
        report_fatal_error(&format!("QuickDICOM 启动失败：\n{err:#}"));
        std::process::exit(1);
    }
}
