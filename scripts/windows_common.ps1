# setup.ps1 和 run_advisor.ps1 共用的函数。本文件含中文，必须保存为带 BOM 的 UTF-8，否则 Windows PowerShell 5.1 会读成乱码。

$RepoRoot = Split-Path -Parent $PSScriptRoot
$GamePathFile = Join-Path $RepoRoot '.bazaar_game'
$TutorialPath = 'docs\INSTALL_WINDOWS.zh-CN.md'

# 权重包里的文件，相对 runtime\
$WeightFiles = @(
    'model\model.pt', 'model\opponent_copies.tsv',
    'placer\model.pt', 'placer\critic.pt', 'placer\card_text_emb.pt',
    'data\vocab_19_2.db', 'data\ghost_pool.jsonl'
)
# 桥接程序要用的游戏程序集（只从本机游戏目录复制，不进仓库）
$GameAssemblies = @('BazaarGameShared.dll', 'MessagePack.dll', 'MessagePack.Annotations.dll', 'Newtonsoft.Json.dll', 'Nanoid.dll')

function Write-Step([string]$Text) { Write-Host ''; Write-Host "==> $Text" -ForegroundColor Cyan }
function Write-Good([string]$Text) { Write-Host "  [好] $Text" -ForegroundColor Green }
function Write-Note([string]$Text) { Write-Host "  [注意] $Text" -ForegroundColor Yellow }
function Write-Bad([string]$Text) { Write-Host "  [缺] $Text" -ForegroundColor Red }

function Stop-WithMessage([string]$Text) {
    Write-Host ''
    Write-Host "没有完成：$Text" -ForegroundColor Red
    Write-Host "详细步骤和常见报错见 $TutorialPath"
    exit 1
}

function Test-GameDir([string]$Path) {
    if (-not $Path) { return $false }
    return (Test-Path -LiteralPath (Join-Path $Path 'TheBazaar_Data\Managed\TheBazaarRuntime.dll'))
}

function Get-SteamLibraries {
    $roots = @()
    foreach ($entry in @(
            @('HKCU:\Software\Valve\Steam', 'SteamPath'),
            @('HKLM:\SOFTWARE\WOW6432Node\Valve\Steam', 'InstallPath'),
            @('HKLM:\SOFTWARE\Valve\Steam', 'InstallPath'))) {
        $item = Get-ItemProperty -Path $entry[0] -ErrorAction SilentlyContinue
        if ($item -and $item.($entry[1])) { $roots += ([string]$item.($entry[1])).Replace('/', '\') }
    }
    $roots += (Join-Path ${env:ProgramFiles(x86)} 'Steam')
    $libraries = @()
    foreach ($root in $roots) {
        $libraries += $root
        $vdf = Join-Path $root 'steamapps\libraryfolders.vdf'
        if (Test-Path -LiteralPath $vdf) {
            foreach ($line in [IO.File]::ReadAllLines($vdf)) {
                if ($line -match '^\s*"path"\s+"(.+)"\s*$') { $libraries += $Matches[1].Replace('\\', '\') }
            }
        }
    }
    return @($libraries | ForEach-Object { $_.TrimEnd('\') } | Sort-Object -Unique)
}

# 找游戏目录：命令行指定 > 环境变量 BAZAAR_GAME > 上次安装记住的 > Steam 各个库
function Find-GameDir([string]$Wanted) {
    if ($Wanted) {
        $path = $Wanted.Trim().Trim('"').TrimEnd('\', '/')
        if (Test-GameDir $path) { return (Get-Item -LiteralPath $path).FullName }
        Stop-WithMessage "指定的目录不是《The Bazaar》的游戏目录：$path`n里面应该有 TheBazaar.exe 和 TheBazaar_Data 文件夹。"
    }
    if (Test-GameDir $env:BAZAAR_GAME) { return (Get-Item -LiteralPath $env:BAZAAR_GAME).FullName }
    if (Test-Path -LiteralPath $GamePathFile) {
        $saved = [IO.File]::ReadAllText($GamePathFile).Trim()
        if (Test-GameDir $saved) { return $saved }
    }
    foreach ($library in Get-SteamLibraries) {
        $path = Join-Path $library 'steamapps\common\The Bazaar'
        if (Test-GameDir $path) { return (Get-Item -LiteralPath $path).FullName }
    }
    return $null
}

function Find-Dotnet {
    $command = Get-Command dotnet.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    $places = @($env:DOTNET, $(if ($command) { $command.Source }), (Join-Path $env:ProgramFiles 'dotnet\dotnet.exe'),
        (Join-Path $env:USERPROFILE '.dotnet\dotnet.exe'), (Join-Path $env:LOCALAPPDATA 'Microsoft\dotnet\dotnet.exe'))
    $first = $null
    foreach ($place in $places) {
        if (-not $place -or -not (Test-Path -LiteralPath $place)) { continue }
        if (-not $first) { $first = $place }
        # 只装了运行时的 dotnet 不能编译，继续找有 SDK 9 或更新版本的
        $sdks = @(& $place --list-sdks) | Where-Object { $_ -match '^(\d+)\.' -and [int]$Matches[1] -ge 9 }
        if ($sdks) { return @{ Path = $place; HasSdk = $true } }
    }
    return @{ Path = $first; HasSdk = $false }
}

# 0x8664 = 64 位；读不出来返回 0
function Get-DllMachine([string]$Path) {
    try {
        $bytes = [IO.File]::ReadAllBytes($Path)
        return [BitConverter]::ToUInt16($bytes, [BitConverter]::ToInt32($bytes, 0x3C) + 4)
    } catch { return 0 }
}

# BepInEx 的问题；没有问题返回 $null
function Get-BepInExProblem([string]$Game) {
    $link = '官方下载：https://github.com/BepInEx/BepInEx/releases/tag/v5.4.23.5 ，选 BepInEx_win_x64_5.4.23.5.zip'
    $core = Join-Path $Game 'BepInEx\core'
    if (Test-Path -LiteralPath (Join-Path $core 'BepInEx.Core.dll')) { return "装的是 BepInEx 6，本插件需要 BepInEx 5 (x64)。$link" }
    $dll = Join-Path $core 'BepInEx.dll'
    if (-not (Test-Path -LiteralPath $dll)) { return "没有安装 BepInEx 5 (x64)。$link`n        把压缩包里的全部内容解压到游戏目录：$Game" }
    if (-not (Test-Path -LiteralPath (Join-Path $core '0Harmony.dll'))) { return "BepInEx 不完整（缺 0Harmony.dll），请重新解压。$link" }
    $major = [Diagnostics.FileVersionInfo]::GetVersionInfo($dll).FileMajorPart
    if ($major -ne 5) { return "BepInEx 版本是 $major，本插件需要 5.x。$link" }
    $loader = Join-Path $Game 'winhttp.dll'
    if (-not (Test-Path -LiteralPath $loader)) { return "BepInEx 不完整：游戏目录里缺 winhttp.dll（可能没解压完，或被杀毒软件隔离）。$link" }
    if ((Get-DllMachine $loader) -ne 0x8664) { return "BepInEx 是 32 位的，游戏是 64 位，请换成 x64 版。$link" }
    return $null
}

function Get-MissingWeights {
    return @($WeightFiles | Where-Object { -not (Test-Path -LiteralPath (Join-Path $RepoRoot "runtime\$_")) })
}

# 桥接程序编译时用的游戏程序集和现在的游戏不一样，说明游戏更新过
function Test-GameUpdated([string]$Game) {
    foreach ($name in $GameAssemblies) {
        $copy = Join-Path $RepoRoot "bridge\sandbox\lib\$name"
        $live = Join-Path $Game "TheBazaar_Data\Managed\$name"
        if (-not (Test-Path -LiteralPath $copy) -or -not (Test-Path -LiteralPath $live)) { return $true }
        if ((Get-FileHash -LiteralPath $copy).Hash -ne (Get-FileHash -LiteralPath $live).Hash) { return $true }
    }
    return $false
}

function Set-AdvisorEnvironment([string]$Game, [string]$Dotnet) {
    $env:LIVE_RL_CACHE = Join-Path $RepoRoot 'runtime'
    if (-not $env:LIVE_RL_SPARRING) { $env:LIVE_RL_SPARRING = '32' }
    $env:BAZAAR_GAME = $Game
    $env:DOTNET = $Dotnet
    # 只装了 .NET 10 之类的新版本时也能运行；有 9 就用 9
    $env:DOTNET_ROLL_FORWARD = 'Major'
    # Python 的文件和管道一律用 UTF-8，不跟随系统的 GBK
    $env:PYTHONUTF8 = '1'
}
