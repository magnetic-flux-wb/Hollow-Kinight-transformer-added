#Requires -Version 5.1
<#
    Hollow Knight RL - 训练环境安装脚本 (Windows PowerShell 5.1+)

    用法：
        powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
        powershell -ExecutionPolicy Bypass -File .\setup_env.ps1 -Recreate
        powershell -ExecutionPolicy Bypass -File .\setup_env.ps1 -CpuOnly

    说明：
        - 在 wb\venv 下创建独立的 Python 虚拟环境（不影响系统 Python）
        - 默认安装 CUDA 13.0 版 torch（适配 RTX 50 系 / CUDA 12.8+ 驱动）
        - 安装失败时自动回退到 PyPI 的默认 torch
#>
param(
    [switch]$Recreate,
    [switch]$CpuOnly,
    [string]$TorchIndex = "https://download.pytorch.org/whl/cu130"
)

$ErrorActionPreference = "Stop"
$Wb = $PSScriptRoot
$Venv = Join-Path $Wb "venv"
$Py = Join-Path $Venv "Scripts\python.exe"
$Requirements = Join-Path $Wb "requirements.txt"

# vgamepad 的 setup.py 会强制调用 msiexec 安装旧版 ViGEmBus 并卡住 pip，
# 这里跳过自动安装，驱动请用 wb/tools 下的安装包单独安装。
$env:VGAMEPAD_SKIP_VIGEMBUS_INSTALL = "true"

Write-Host ""
Write-Host "=== Hollow Knight RL training environment ===" -ForegroundColor Cyan
Write-Host "wb        : $Wb"

if ($Recreate -and (Test-Path $Venv)) {
    Write-Host "[1/4] Removing existing venv ..." -ForegroundColor Cyan
    Remove-Item -Recurse -Force $Venv
}

if (-not (Test-Path $Py)) {
    Write-Host "[1/4] Creating venv ..." -ForegroundColor Cyan
    python -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw "python -m venv failed. Is Python 3.10+ on PATH?" }
} else {
    Write-Host "[1/4] Reusing existing venv: $Venv"
}

Write-Host "[2/4] Upgrading pip / wheel, pinning setuptools 80.9.0 (TensorBoard needs pkg_resources) ..." -ForegroundColor Cyan
& $Py -m pip install -q -U pip wheel "setuptools==80.9.0"
if ($LASTEXITCODE -ne 0) { throw "pip/setuptools bootstrap failed" }

Write-Host "[3/4] Installing torch and dependencies ..." -ForegroundColor Cyan
& $Py -c "import torch" 2>$null
if ($LASTEXITCODE -ne 0) {
    if ($CpuOnly) {
        Write-Host "  installing CPU torch from default index ..." -ForegroundColor Yellow
        & $Py -m pip install "torch>=2.10"
    } else {
        Write-Host "  installing CUDA 13.0 torch from $TorchIndex ..." -ForegroundColor Yellow
        & $Py -m pip install "torch==2.14.1+cu130" --index-url $TorchIndex
        if ($LASTEXITCODE -ne 0) {
            Write-Host "  CUDA wheel failed, falling back to default PyPI torch ..." -ForegroundColor Yellow
            & $Py -m pip install "torch>=2.10"
        }
    }
    if ($LASTEXITCODE -ne 0) { throw "torch installation failed" }
} else {
    Write-Host "  torch already present, skipping." -ForegroundColor Green
}

& $Py -m pip install -r $Requirements
if ($LASTEXITCODE -ne 0) { throw "dependency installation failed" }

Write-Host "[4/4] Verifying ..." -ForegroundColor Cyan
& $Py (Join-Path $Wb "runtime\check.py")
$code = $LASTEXITCODE

Write-Host ""
Write-Host "Done. Exit code from check.py: $code" -ForegroundColor Cyan
Write-Host "Next steps:"
Write-Host "  venv\Scripts\python.exe runtime\train.py --mock     # 无游戏自检"
Write-Host "  venv\Scripts\python.exe runtime\train.py            # 真实训练"
exit $code
