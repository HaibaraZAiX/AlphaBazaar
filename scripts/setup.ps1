<#
AlphaBazaar 的 Windows 安装脚本（对应 macOS 的 setup.sh）。双击仓库根目录的 setup_windows.bat 即可运行。

  setup_windows.bat                              自动查找游戏并安装
  setup_windows.bat -Game "D:\...\The Bazaar"    手动指定游戏目录
  setup_windows.bat -CheckOnly                   只检查，不改动任何东西
  setup_windows.bat -PipIndex https://pypi.tuna.tsinghua.edu.cn/simple    用镜像下载 Python 依赖

往游戏目录里只写一个文件：BepInEx\plugins\BazaarStateDump\BazaarStateDump.dll。
本文件含中文，必须保存为带 BOM 的 UTF-8。
#>
param(
    [Parameter(Position = 0)][string]$Game,
    [string]$Python,
    [string]$Weights,
    [string]$PipIndex,
    [switch]$NoDownload,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'windows_common.ps1')

$WeightsName = 'alphabazaar-v4-28m-weights.tar.gz'
$WeightsUrl = "https://github.com/dgyzmyx649/AlphaBazaar/releases/download/v4.0/$WeightsName"
$WeightsSha256 = '800998a80348f90eee4ab83df52e2e18530e19dfdf48b55bef3477a1dd0c5b45'
$VenvPython = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$PluginBuilt = Join-Path $RepoRoot 'plugin\StateDump\bin\Release\netstandard2.1\BazaarStateDump.dll'

# 这个命令是不是 64 位的 Python 3.10+；是就返回它的 python.exe 路径（顺便排除微软商店的占位程序）
function Resolve-Python([string]$Exe, [string[]]$Prefix) {
    try {
        $code = "import sys; print(sys.executable if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else '')"
        $found = & $Exe @Prefix -c $code 2>$null | Select-Object -Last 1
        if ($LASTEXITCODE -eq 0 -and $found) { return ([string]$found).Trim() }
    } catch { }
    return $null
}

function Find-Python {
    if ($Python) { return (Resolve-Python $Python @()) }
    foreach ($name in 'py.exe', 'python.exe', 'python3.exe') {
        foreach ($command in @(Get-Command $name -All -ErrorAction SilentlyContinue)) {
            $prefix = @(); if ($name -eq 'py.exe') { $prefix = @('-3') }
            $found = Resolve-Python $command.Source $prefix
            if ($found) { return $found }
        }
    }
    return $null
}

function Invoke-Checked([string]$Failure, [scriptblock]$Command) {
    & $Command
    if ($LASTEXITCODE -ne 0) { Stop-WithMessage $Failure }
}

# ---------------------------------------------------------------- 检查
Write-Step '检查环境'
$problems = 0

$GameDir = Find-GameDir $Game
if ($GameDir) { Write-Good "游戏目录：$GameDir" }
else {
    $problems++
    Write-Bad '没有在 Steam 库里找到《The Bazaar》。在 Steam 里右键游戏 -> 管理 -> 浏览本地文件，复制地址栏里的路径，然后运行：'
    Write-Host '        setup_windows.bat -Game "刚才复制的路径"'
}
if ($GameDir) {
    $problem = Get-BepInExProblem $GameDir
    if ($problem) { $problems++; Write-Bad $problem } else { Write-Good 'BepInEx 5 (x64)' }
}

$dotnet = Find-Dotnet
if ($dotnet.HasSdk) { Write-Good ".NET SDK：$($dotnet.Path)" }
else {
    $problems++
    Write-Bad '没有 .NET 9 SDK（只有 Runtime 不够）。下载 SDK 的 Windows x64 安装包：https://dotnet.microsoft.com/download/dotnet/9.0'
}

$BasePython = $null
if (Test-Path -LiteralPath $VenvPython) { $BasePython = Resolve-Python $VenvPython @() }
if ($BasePython) { Write-Good "Python 虚拟环境：$BasePython" }
else {
    $BasePython = Find-Python
    if ($BasePython) { Write-Good "Python：$BasePython" }
    else {
        $problems++
        Write-Bad '没有 64 位的 Python 3.10 或更新版本。下载：https://www.python.org/downloads/windows/ ，安装时勾选 Add python.exe to PATH'
    }
}

$missing = @(Get-MissingWeights)
if ($missing.Count -eq 0) { Write-Good '模型权重' }
elseif ($CheckOnly -or $NoDownload) { Write-Bad "模型权重缺 $($missing.Count) 个文件：$($missing -join '、')" }
else { Write-Note '模型权重还没有放好，稍后处理（约 133 MB）' }

$running = @(Get-Process -Name 'TheBazaar' -ErrorAction SilentlyContinue).Count -gt 0
if ($running) { Write-Note '游戏正在运行，安装插件前需要先退出游戏' }

if ($problems -gt 0) { Stop-WithMessage "还缺 $problems 样东西，按上面红字补齐后重新运行。" }
if ($CheckOnly) { Write-Host ''; Write-Host '检查完毕，没有改动任何文件。'; exit 0 }
if ($running) { Stop-WithMessage '请先退出《The Bazaar》，再重新运行。' }

# ---------------------------------------------------------------- 编译
Write-Step '[1/6] 从本机游戏目录复制编译要用的程序集（只留在本机）'
$managed = Join-Path $GameDir 'TheBazaar_Data\Managed'
$lib = Join-Path $RepoRoot 'bridge\sandbox\lib'
New-Item -ItemType Directory -Force -Path $lib | Out-Null
foreach ($name in $GameAssemblies) {
    $source = Join-Path $managed $name
    if (-not (Test-Path -LiteralPath $source)) { Stop-WithMessage "游戏目录里缺少 $name。在 Steam 里验证游戏文件完整性后再试。" }
    Copy-Item -LiteralPath $source -Destination $lib -Force
}

Write-Step '[2/6] 编译 C# 桥接程序'
$live = Join-Path $RepoRoot 'bridge\sandbox\LiveRl'
New-Item -ItemType Directory -Force -Path $live | Out-Null
Copy-Item -Path (Join-Path $RepoRoot 'bridge\LiveRl\*.cs') -Destination $live -Force
$env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
Invoke-Checked '桥接程序编译失败。第一次编译要联网下载 NuGet 包；如果提示文件被占用，先关掉正在运行的 AlphaBazaar 窗口。' {
    & $dotnet.Path build (Join-Path $RepoRoot 'bridge\sandbox\BazaarSandbox.csproj') -c Release `
        -o (Join-Path $RepoRoot 'runtime\bin') '-p:StartupObject=BazaarSandbox.LiveRl.Entry' -nologo -v quiet -clp:ErrorsOnly
}

Write-Step '[3/6] 编译游戏内插件'
Invoke-Checked '插件编译失败。多半是游戏刚更新、接口变了，请带上上面的 error 信息到 GitHub 提 issue。' {
    & $dotnet.Path build (Join-Path $RepoRoot 'plugin\StateDump\StateDump.csproj') -c Release `
        "-p:GameDir=$GameDir" -nologo -v quiet -clp:ErrorsOnly
}

# ---------------------------------------------------------------- Python
Write-Step '[4/6] 准备 Python 虚拟环境（.venv，第一次要下载 PyTorch，装好约 0.8 GB）'
if (-not (Test-Path -LiteralPath $VenvPython)) {
    Invoke-Checked '创建虚拟环境失败。' { & $BasePython -m venv (Join-Path $RepoRoot '.venv') }
}
$pip = @('-m', 'pip', 'install', '--disable-pip-version-check', '-r', (Join-Path $RepoRoot 'python\requirements.txt'))
if ($PipIndex) { $pip += @('-i', $PipIndex) }
Invoke-Checked "安装 Python 依赖失败。下载太慢或超时可以换镜像：`n    setup_windows.bat -PipIndex https://pypi.tuna.tsinghua.edu.cn/simple`n如果提示 No matching distribution，说明 PyTorch 还不支持这个 Python 版本，换成 3.12 或 3.13，删掉 .venv 文件夹再试。" {
    & $VenvPython @pip
}

# ---------------------------------------------------------------- 权重
Write-Step '[5/6] 模型权重'
if ($Weights -or $missing.Count -gt 0) {
    $archive = $null
    if ($Weights) {
        $archive = $Weights.Trim().Trim('"')
        if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) { Stop-WithMessage "找不到权重包：$archive" }
    } else {
        foreach ($folder in $RepoRoot, (Join-Path $env:USERPROFILE 'Downloads')) {
            $candidate = Join-Path $folder $WeightsName
            if (Test-Path -LiteralPath $candidate) { $archive = $candidate; break }
        }
    }
    $manual = "请手动下载 $WeightsUrl`n不用解压，把 $WeightsName 放到这个文件夹，再重新运行：$RepoRoot"
    if (-not $archive) {
        if ($NoDownload) { Stop-WithMessage "缺少模型权重。$manual" }
        $archive = Join-Path $RepoRoot $WeightsName
        $partial = "$archive.part"
        Write-Host "  从本项目的 GitHub Releases 下载：$WeightsUrl"
        & curl.exe -L --fail --retry 3 -C - -o $partial $WeightsUrl
        if ($LASTEXITCODE -ne 0) { Stop-WithMessage "权重下载失败（再运行一次会接着下）。$manual" }
        Move-Item -LiteralPath $partial -Destination $archive -Force
    }
    Write-Host "  权重包：$archive"
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $WeightsSha256) {
        Stop-WithMessage "权重包校验不一致（没下载完整，或不是 v4.0 的包）。删掉 $archive 后重试。$manual"
    }
    $unpack = "import sys, tarfile; t = tarfile.open(sys.argv[1]); t.extractall(sys.argv[2], **({'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}))"
    Invoke-Checked '权重解压失败，检查磁盘空间是否足够（解压后约 330 MB）。' {
        & $VenvPython -c $unpack $archive (Join-Path $RepoRoot 'runtime')
    }
    $missing = @(Get-MissingWeights)
    if ($missing.Count -gt 0) { Stop-WithMessage "解压后仍缺少：$($missing -join '、')" }
}
Write-Good '权重文件齐全'

# ---------------------------------------------------------------- 安装插件
Write-Step '[6/6] 安装插件到游戏'
$target = Join-Path $GameDir 'BepInEx\plugins\BazaarStateDump'
try {
    New-Item -ItemType Directory -Force -Path $target | Out-Null
    Copy-Item -LiteralPath $PluginBuilt -Destination (Join-Path $target 'BazaarStateDump.dll.new') -Force
    Move-Item -LiteralPath (Join-Path $target 'BazaarStateDump.dll.new') -Destination (Join-Path $target 'BazaarStateDump.dll') -Force
} catch { Stop-WithMessage "写不进游戏目录：$($_.Exception.Message)`n确认游戏已退出；如果游戏装在 C:\Program Files 下仍不行，右键 setup_windows.bat 选以管理员身份运行。" }
[IO.File]::WriteAllText($GamePathFile, $GameDir)
Write-Good (Join-Path $target 'BazaarStateDump.dll')

Write-Step '自检（不需要开游戏，大约半分钟）'
Set-AdvisorEnvironment $GameDir $dotnet.Path
Invoke-Checked '自检没有通过，原因见上面的输出。' { & $VenvPython -u (Join-Path $RepoRoot 'python\live_rl\selfcheck.py') }

Write-Host ''
Write-Host '安装完成。接下来：' -ForegroundColor Green
Write-Host '  1. 从 Steam 启动《The Bazaar》，用 Vanessa 开一局普通局'
Write-Host '  2. 双击 run_advisor_windows.bat，保持窗口开着（默认仅提示，不替你操作）'
