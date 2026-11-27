#Requires -Version 5.1
<#
    在桌面创建「Hollow Knight PPO 训练控制台」快捷方式。

    用法：
        powershell -ExecutionPolicy Bypass -File .\setup\create_shortcut.ps1
        powershell -ExecutionPolicy Bypass -File .\setup\create_shortcut.ps1 -Name "HK 训练"
        powershell -ExecutionPolicy Bypass -File .\setup\create_shortcut.ps1 -Remove

    说明：
        - 目标为 wb\console.bat，工作目录为 wb；
        - 图标优先使用游戏 exe 的图标，找不到则用 venv 的 python.exe；
        - 重复执行会覆盖同名快捷方式。
#>
param(
    [string]$Name = "Hollow Knight 训练控制台",
    [string]$Description = "Hollow Knight PPO 网页控制台：确认后开始训练 + TensorBoard + 一键报告",
    [switch]$Remove
)

$ErrorActionPreference = "Stop"

$Wb = Split-Path -Parent $PSScriptRoot
$ConsoleBat = Join-Path $Wb "console.bat"
$Desktop = [Environment]::GetFolderPath("Desktop")
$LinkPath = Join-Path $Desktop ($Name + ".lnk")

$shell = New-Object -ComObject WScript.Shell

if ($Remove) {
    if (Test-Path $LinkPath) {
        Remove-Item -LiteralPath $LinkPath -Force
        Write-Host "[OK] removed: $LinkPath"
    } else {
        Write-Host "[INFO] not found: $LinkPath"
    }
    exit 0
}

if (-not (Test-Path $ConsoleBat)) {
    throw "console.bat not found: $ConsoleBat"
}

$gameExe = "D:\SteamLibrary\steamapps\common\Hollow Knight\hollow_knight.exe"
$icon = if (Test-Path $gameExe) { "$gameExe,0" } else { (Join-Path $Wb "venv\Scripts\python.exe") + ",0" }

$shortcut = $shell.CreateShortcut($LinkPath)
$shortcut.TargetPath = $ConsoleBat
$shortcut.Arguments = ""
$shortcut.WorkingDirectory = $Wb
$shortcut.Description = $Description
$shortcut.IconLocation = $icon
$shortcut.WindowStyle = 1
$shortcut.Save()

Write-Host "[OK] created: $LinkPath"
Write-Host "     target : $ConsoleBat"
Write-Host "     workdir: $Wb"
Write-Host "     icon   : $icon"
