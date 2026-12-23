<#
启动 AlphaBazaar 的「仅提示」模式（对应 macOS 的 run_advisor.sh）。双击仓库根目录的 run_advisor_windows.bat 即可运行。

  run_advisor_windows.bat            普通局
  run_advisor_windows.bat -Ranked    排位局（同样只提示）

只给建议：不点菜单，不开新局。其余参数原样交给 python\live_rl\drive.py。
本文件含中文，必须保存为带 BOM 的 UTF-8。
#>
param(
    [string]$Game,
    [switch]$Ranked,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$DriveArgs
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'windows_common.ps1')

$GameDir = Find-GameDir $Game
if (-not $GameDir) { Stop-WithMessage '没有找到游戏目录。先运行 setup_windows.bat。' }
$VenvPython = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$dotnet = (Find-Dotnet).Path
if (-not (Test-Path -LiteralPath $VenvPython) -or -not (Test-Path -LiteralPath (Join-Path $RepoRoot 'runtime\bin\BazaarSandbox.dll'))) {
    Stop-WithMessage '还没有安装完。先运行 setup_windows.bat。'
}
if (-not $dotnet) { Stop-WithMessage '找不到 .NET。先运行 setup_windows.bat 看看缺什么。' }
$missing = @(Get-MissingWeights)
if ($missing.Count -gt 0) { Stop-WithMessage "缺少模型权重：$($missing -join '、')。先运行 setup_windows.bat。" }
$problem = Get-BepInExProblem $GameDir
if ($problem) { Stop-WithMessage $problem }
if (-not (Test-Path -LiteralPath (Join-Path $GameDir 'BepInEx\plugins\BazaarStateDump\BazaarStateDump.dll'))) {
    Stop-WithMessage '游戏里还没有装 AlphaBazaar 插件。先运行 setup_windows.bat。'
}
if (Test-GameUpdated $GameDir) { Stop-WithMessage '游戏更新过，需要重新编译。退出游戏，再运行一次 setup_windows.bat。' }
if (@(Get-Process -Name 'TheBazaar' -ErrorAction SilentlyContinue).Count -eq 0) {
    Write-Note '游戏还没启动。可以现在从 Steam 打开，这个窗口会等着。'
}

Set-AdvisorEnvironment $GameDir $dotnet
$arguments = @('-u', (Join-Path $RepoRoot 'python\live_rl\drive.py'), '--advisor', '--hands-off', '--no-video', '--take-over', '--runs', '100')
if ($Ranked) { $arguments += @('--mode', 'ranked') }
if ($DriveArgs) { $arguments += $DriveArgs }

Write-Host '正在加载模型，大约半分钟。看到 [提示] 或 [day ...] 就是好了。按 Ctrl+C 停止。' -ForegroundColor Cyan
Write-Host '默认仅提示，由你自己点。悬浮窗上的「自动打」会替你操作，在官方在线对局里可能违反用户协议并导致封号，请不要点。' -ForegroundColor Yellow
& $VenvPython @arguments
$code = $LASTEXITCODE
if ($code -ne 0) {
    Write-Host ''
    Write-Host "AlphaBazaar 已停止（代码 $code）。如果不是你按的 Ctrl+C，原因见上面几行；更多信息在 runtime\bridge_stderr.log。" -ForegroundColor Yellow
}
exit $code
