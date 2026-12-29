# .SYNOPSIS
#     Build a standalone portable Windows x64 package for QuickDICOM (zero-console GUI + CLI/MCP).
#
# .EXAMPLE
#     # Standard public build
#     .\scripts\build-win-portable.ps1
#
# .EXAMPLE
#     # Company intranet edition with built-in DeepSeek defaults (no secrets stored in repo)
#     .\scripts\build-win-portable.ps1 `
#       -DeepSeekUrl "http://10.x.x.x:8000/v1" `
#       -DeepSeekModel "deepseek-chat"

param(
    [string]$DeepSeekUrl = $env:QA_BUILTIN_DEEPSEEK_URL,
    [string]$DeepSeekKey = $env:QA_BUILTIN_DEEPSEEK_KEY,
    [string]$DeepSeekModel = $env:QA_BUILTIN_DEEPSEEK_MODEL,
    [string]$Version = "0.6.0"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== QuickDICOM Windows Portable Packager (v$Version) ===" -ForegroundColor Green
Write-Host "Source: $RepoRoot"

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "未找到 cargo，请先在 Win11 中安装 Rust (https://rustup.rs) 与 Visual Studio C++ Build Tools。"
}

# Avoid slow/flaky VirtualBox/VMware shared-folder locking by placing Cargo target on local SSD
if (-not $env:CARGO_TARGET_DIR) {
    $LocalTarget = Join-Path $env:LOCALAPPDATA "quickdicom-win-target"
    New-Item -ItemType Directory -Force -Path $LocalTarget | Out-Null
    $env:CARGO_TARGET_DIR = $LocalTarget
}
if (Get-Command git -ErrorAction SilentlyContinue) {
    $env:CARGO_NET_GIT_FETCH_WITH_CLI = "true"
} else {
    $env:CARGO_NET_GIT_FETCH_WITH_CLI = "false"
}
Write-Host "Cargo Target Dir (local SSD): $($env:CARGO_TARGET_DIR)" -ForegroundColor Cyan

if ($DeepSeekUrl) {
    $env:QA_BUILTIN_DEEPSEEK_URL = $DeepSeekUrl
    Write-Host "Injecting built-in intranet DeepSeek URL: $DeepSeekUrl" -ForegroundColor Yellow
}
if ($DeepSeekKey) {
    $env:QA_BUILTIN_DEEPSEEK_KEY = $DeepSeekKey
}
if ($DeepSeekModel) {
    $env:QA_BUILTIN_DEEPSEEK_MODEL = $DeepSeekModel
    Write-Host "Injecting built-in DeepSeek model: $DeepSeekModel" -ForegroundColor Yellow
}

Write-Host "`n[1/3] Compiling Release GUI (QuickDICOM.exe) & CLI/MCP (quickdicom-cli.exe)..." -ForegroundColor Cyan
cargo build --release --features gui -p quickdicom --bin QuickDICOM --bin quickdicom-cli
if ($LASTEXITCODE -ne 0) {
    throw "cargo build failed with exit code $LASTEXITCODE"
}

$ReleaseDir = Join-Path $env:CARGO_TARGET_DIR "release"
$GuiExe = Join-Path $ReleaseDir "QuickDICOM.exe"
$CliExe = Join-Path $ReleaseDir "quickdicom-cli.exe"
if (-not (Test-Path $GuiExe)) { throw "Missing $GuiExe" }
if (-not (Test-Path $CliExe)) { throw "Missing $CliExe" }

Write-Host "`n[2/3] Assembling portable folder..." -ForegroundColor Cyan
$DistRoot = Join-Path $RepoRoot "dist"
$StageName = "QuickDICOM-v$Version-win64-portable"
$StageDir = Join-Path $DistRoot $StageName
if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

Copy-Item $GuiExe (Join-Path $StageDir "QuickDICOM.exe")
Copy-Item $CliExe (Join-Path $StageDir "quickdicom-cli.exe")

# Optional sidecar models/ (ONNX weights or segment_server.json) & local ai_preset.json
$LocalModelsDir = Join-Path $RepoRoot "models"
if (Test-Path $LocalModelsDir) {
    Write-Host "  Bundling sidecar models/ directory into portable package..." -ForegroundColor Green
    Copy-Item -Recurse -Force $LocalModelsDir (Join-Path $StageDir "models")
}
$LocalPreset = Join-Path $RepoRoot "ai_preset.json"
if (Test-Path $LocalPreset) {
    Write-Host "  Bundling local ai_preset.json into portable package..." -ForegroundColor Green
    Copy-Item -Force $LocalPreset (Join-Path $StageDir "ai_preset.json")
}

# Sidecar AI preset template (no secrets hardcoded; colleagues can rename to ai_preset.json)
$PresetTemplate = @'
{
  "preset": "builtin_company_deep_seek",
  "display_name": "内置 DeepSeek (公司内网)",
  "base_url": "http://10.x.x.x:8000/v1",
  "api_key": "",
  "model": "deepseek-chat",
  "enable_vision": false,
  "max_tokens": 4096,
  "temperature": 0.2,
  "intranet_only": true
}
'@
[System.IO.File]::WriteAllText((Join-Path $StageDir "ai_preset.example.json"), $PresetTemplate, [System.Text.UTF8Encoding]::new($false))

$ReadmeTxt = @"
QuickDICOM v$Version — Windows 免安装绿色版
================================================

1. 直接双击 QuickDICOM.exe 启动 3D 医疗影像工作台（无黑框，自带演示 CT 体模）
   - 也支持直接把任意医院 DICOM 文件夹或 .zip 影像包拖到 QuickDICOM.exe 图标上打开！

2. 内置 Mini QuickAgent（右侧「AI 助手」标签）
   - 支持点击「+ 图/文档」上传 PNG/JPG/Word(.docx)/PDF/TXT 报告对比分析
   - 支持点击「+ 影像目录」或直接对话让 AI 扫描文件夹并自动在软件中打开病例
   - 如需配置公司内网 DeepSeek / 官方 API / 本地 Ollama：
     方式 A：点击右上角「⚙ 模型设置」保存（或一键从本机 QuickAgent 导入）
     方式 B：把 ai_preset.example.json 重命名为 ai_preset.json 填入内网地址后与 exe 同目录分发

3. 命令行与 MCP 服务（quickdicom-cli.exe）
   - 接入 Claude Code / Cursor / Codex / QuickAgent MCP：
     command: quickdicom-cli.exe, args: ["mcp"]
   - 导出毫米级 3D 打印骨骼 STL：
     quickdicom-cli.exe export-mesh <DICOM目录> --preset bone --out bone.stl

注：本软件仅用于科研、教学与辅助阅片，不替代执业医师的最终临床诊断。
"@
[System.IO.File]::WriteAllText((Join-Path $StageDir "使用说明.txt"), $ReadmeTxt, [System.Text.UTF8Encoding]::new($false))

Write-Host "`n[3/3] Creating ZIP archive..." -ForegroundColor Cyan
$ZipPath = Join-Path $DistRoot "$StageName.zip"
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Compress-Archive -Path "$StageDir\*" -DestinationPath $ZipPath -CompressionLevel Optimal

# Copy to sibling quickagent-win-out if running inside Win11 shared folder
$SharedOut = Join-Path (Split-Path $RepoRoot -Parent) "quickagent-win-out"
if (Test-Path $SharedOut) {
    Copy-Item $ZipPath (Join-Path $SharedOut "$StageName.zip") -Force
    Write-Host "Also copied portable ZIP to: $(Join-Path $SharedOut "$StageName.zip")" -ForegroundColor Green
}

$SizeMb = [math]::Round((Get-Item $ZipPath).Length / 1MB, 2)
Write-Host "`nDONE! Portable package ready:" -ForegroundColor Green
Write-Host "  Folder: $StageDir"
Write-Host "  ZIP   : $ZipPath ($SizeMb MB)"
