#!/usr/bin/env bash
# Native Linux -> Windows x64 cross-compilation & portable packager for QuickDICOM
# using `cargo-xwin` + `clang-cl` + `lld-link` + `llvm-lib`.
#
# Builds native MSVC binaries (`x86_64-pc-windows-msvc`) directly on Linux host CPU,
# producing in `$OUT_DIR`:
#   1. QuickDICOM-v<ver>-win64-portable/     (ready to double-click directly in Windows)
#   2. QuickDICOM-v<ver>-win64-portable.zip  (green portable ZIP package)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${VERSION:-$(sed -n 's/^version = "\([^"]*\)".*/\1/p' "$REPO_ROOT/Cargo.toml" | head -n 1)}"
VERSION="${VERSION:-0.6.0}"

# Default output directly to the Win11 VM shared folder when present, else `dist/`.
if [[ -z "${OUT_DIR:-}" ]]; then
  if [[ -d "/home/goodtime/Desktop/Win11共享文件夹/quickagent-win-out" ]]; then
    OUT_DIR="/home/goodtime/Desktop/Win11共享文件夹/quickagent-win-out"
  elif [[ -d "/home/goodtime/win11_data/shared/quickagent-win-out" ]]; then
    OUT_DIR="/home/goodtime/win11_data/shared/quickagent-win-out"
  else
    OUT_DIR="$REPO_ROOT/dist"
  fi
fi

# Put cross-compile target & xwin SDK cache on spacious `/home/goodtime/data` when writable.
if [[ -z "${TARGET_ROOT:-}" ]]; then
  if [[ -d "/home/goodtime/data" && -w "/home/goodtime/data" ]]; then
    TARGET_ROOT="/home/goodtime/data/quickdicom-xwin-target"
  else
    TARGET_ROOT="$REPO_ROOT/target/xwin-target"
  fi
fi

if [[ -z "${XWIN_CACHE_DIR:-}" ]]; then
  if [[ -d "/home/goodtime/data/xwin-cache" ]]; then
    XWIN_CACHE_DIR="/home/goodtime/data/xwin-cache"
  else
    XWIN_CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/cargo-xwin"
  fi
fi

TARGET_TRIPLE="x86_64-pc-windows-msvc"

for cmd in cargo clang-cl lld-link llvm-lib python3; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: Missing prerequisite '$cmd'." >&2
    exit 1
  fi
done

if ! cargo xwin --version >/dev/null 2>&1; then
  echo "ERROR: cargo-xwin is not installed. Run: cargo install --locked cargo-xwin" >&2
  exit 1
fi

if ! rustup target list --installed | grep -qx "$TARGET_TRIPLE"; then
  echo "ERROR: Rust target '$TARGET_TRIPLE' is not installed. Run: rustup target add $TARGET_TRIPLE" >&2
  exit 1
fi

mkdir -p "$OUT_DIR" "$TARGET_ROOT" "$XWIN_CACHE_DIR"
export XWIN_CACHE_DIR
export XWIN_ARCH="x86_64"
export CARGO_TARGET_DIR="$TARGET_ROOT"
# Use repo-local writable CARGO_HOME when ~/.cargo/git is non-writable
if [[ -z "${CARGO_HOME:-}" && -d "$HOME/.cargo/git" && ! -w "$HOME/.cargo/git" ]]; then
  export CARGO_HOME="$REPO_ROOT/target/.cargo_home"
fi
export CARGO_NET_GIT_FETCH_WITH_CLI="${CARGO_NET_GIT_FETCH_WITH_CLI:-true}"

echo "==> [1/3] Cross-compiling QuickDICOM.exe & quickdicom-cli.exe ($TARGET_TRIPLE)..."
cd "$REPO_ROOT"
cargo xwin build --release --target "$TARGET_TRIPLE" \
  --features gui -p quickdicom --bin QuickDICOM --bin quickdicom-cli

REL_DIR="$TARGET_ROOT/$TARGET_TRIPLE/release"
GUI_EXE="$REL_DIR/QuickDICOM.exe"
CLI_EXE="$REL_DIR/quickdicom-cli.exe"
[[ -f "$GUI_EXE" ]] || { echo "ERROR: Missing $GUI_EXE" >&2; exit 1; }
[[ -f "$CLI_EXE" ]] || { echo "ERROR: Missing $CLI_EXE" >&2; exit 1; }

echo "==> [2/3] Assembling portable package in $OUT_DIR..."
STAGE_NAME="QuickDICOM-v${VERSION}-win64-portable"
STAGE_DIR="$OUT_DIR/$STAGE_NAME"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

cp -f "$GUI_EXE" "$STAGE_DIR/QuickDICOM.exe"
cp -f "$CLI_EXE" "$STAGE_DIR/quickdicom-cli.exe"

if [[ -d "$REPO_ROOT/models" ]]; then
  echo "    Bundling sidecar models/ directory..."
  cp -r "$REPO_ROOT/models" "$STAGE_DIR/models"
fi
if [[ -f "$REPO_ROOT/ai_preset.json" ]]; then
  echo "    Bundling local ai_preset.json..."
  cp -f "$REPO_ROOT/ai_preset.json" "$STAGE_DIR/ai_preset.json"
fi

cat > "$STAGE_DIR/ai_preset.example.json" <<'EOF'
{
  "preset": "builtin_company_deep_seek",
  "display_name": "内置模型 (公司内网)",
  "base_url": "http://10.x.x.x:8000/v1",
  "api_key": "",
  "model": "qwen4-35b-a3b",
  "enable_vision": false,
  "max_tokens": 4096,
  "temperature": 0.2,
  "intranet_only": true
}
EOF

cat > "$STAGE_DIR/使用说明.txt" <<EOF
QuickDICOM v${VERSION} — Windows 免安装绿色版
================================================

1. 直接双击 QuickDICOM.exe 启动 3D 医疗影像工作台（无黑框，自带演示 CT 体模）
   - 也支持直接把任意医院 DICOM 文件夹或 .zip 影像包拖到 QuickDICOM.exe 图标上打开！

2. 3D 临床阅片与双向联动
   - 左侧 2D MPR 切片点击/拖动实时同步中央 3D 透视准星 + 右侧病灶卡片；点击 3D 模型表面也可反向定位左侧 2D 切片
   - 支持玻璃透视 / 解剖写实 / 全息星云（点云粒子+扫光波）、呼吸演示、自动旋转、轴/冠/矢三向切面剖开、图层独显与一键导出图文 HTML/PDF 报告
   - 支持在「解剖分层」直接导入 TotalSegmentator 导出的 .nii / .nii.gz 分割掩码，或将本地模型放进同目录 models/

3. 内置 Mini QuickAgent（右侧「AI 助手」标签）
   - 点击右上角「⚙ 模型设置」输入公司内网地址后点「获取模型」即可一键拉取可用模型（支持免 API Key）
   - 支持上传图片、Word(.docx)/PDF/TXT 报告及自动浏览并打开本地影像目录

4. 命令行与 MCP 服务（quickdicom-cli.exe）
   - 接入 Claude Code / Cursor / Codex / QuickAgent MCP：
     command: quickdicom-cli.exe, args: ["mcp"]

注：本软件仅用于科研、教学与辅助阅片，不替代执业医师的最终临床诊断。
EOF

echo "==> [3/3] Creating ZIP archive..."
ZIP_PATH="$OUT_DIR/${STAGE_NAME}.zip"
rm -f "$ZIP_PATH"
python3 - "$STAGE_DIR" "$ZIP_PATH" <<'PY'
import os, sys, zipfile
src, dst = sys.argv[1], sys.argv[2]
base = os.path.dirname(src)
with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for root, _, files in os.walk(src):
        for fn in sorted(files):
            full = os.path.join(root, fn)
            zf.write(full, os.path.relpath(full, base))
PY

ls -lh "$STAGE_DIR/QuickDICOM.exe" "$STAGE_DIR/quickdicom-cli.exe" "$ZIP_PATH"
echo "==> DONE! Windows portable folder & ZIP ready in: $OUT_DIR"
