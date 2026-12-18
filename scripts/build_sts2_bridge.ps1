#Requires -Version 7.0
<#
使用 PowerShell 7 自带的 Roslyn 和游戏自带的程序集，在本地构建出牌 Mod。
默认仅生成 data/build/GuanyiPlay。用 -Install 安装，再重启游戏加载。
游戏未运行时，可用 -GameDir 指定 SlayTheSpire2.exe 所在目录。
#>
param(
    [string]$GameDir,
    [switch]$Install
)

$ErrorActionPreference = 'Stop'
if (-not $GameDir) {
    $games = @(Get-Process -Name SlayTheSpire2 -ErrorAction SilentlyContinue)
    if ($games.Count -ne 1 -or -not $games[0].Path) {
        throw '无法唯一确定游戏位置，请用 -GameDir 指定 SlayTheSpire2.exe 所在目录。'
    }
    $GameDir = Split-Path -LiteralPath $games[0].Path
}
$GameDir = (Get-Item -LiteralPath $GameDir).FullName
$runtime = Join-Path $GameDir 'data_sts2_windows_x86_64'
if (-not (Test-Path -LiteralPath (Join-Path $GameDir 'SlayTheSpire2.exe') -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $runtime 'sts2.dll') -PathType Leaf)) {
    throw '未找到游戏及其运行库，请检查 -GameDir。'
}

$root = Split-Path -LiteralPath $PSScriptRoot
$sourceDir = Join-Path $root 'mods/GuanyiPlay'
$outputDir = Join-Path $root 'data/build/GuanyiPlay'
$source = Join-Path $sourceDir 'GuanyiPlay.cs'
$manifest = Join-Path $sourceDir 'GuanyiPlay.json'

# 仅读取程序集元数据，避免引用 PowerShell 进程自身的 .NET 版本。
$references = [Microsoft.CodeAnalysis.MetadataReference[]]@(
    foreach ($name in @('sts2.dll', 'GodotSharp.dll', 'netstandard.dll') +
             (Get-ChildItem -LiteralPath $runtime -File -Filter 'System*.dll').Name) {
        if ($name -like '*.Native.dll') { continue }
        [Microsoft.CodeAnalysis.MetadataReference]::CreateFromFile((Join-Path $runtime $name))
    }
)
$tree = [Microsoft.CodeAnalysis.CSharp.CSharpSyntaxTree]::ParseText(
    [IO.File]::ReadAllText($source), $null, 'GuanyiPlay.cs', [Text.Encoding]::UTF8)
$options = [Microsoft.CodeAnalysis.CSharp.CSharpCompilationOptions]::new(
    [Microsoft.CodeAnalysis.OutputKind]::DynamicallyLinkedLibrary
).WithOptimizationLevel([Microsoft.CodeAnalysis.OptimizationLevel]::Release).WithDeterministic($true)
$compiler = [Microsoft.CodeAnalysis.CSharp.CSharpCompilation]::Create(
    'GuanyiPlay', [Microsoft.CodeAnalysis.SyntaxTree[]]@($tree), $references, $options)
$buffer = [IO.MemoryStream]::new()
try {
    $result = $compiler.Emit($buffer)
    foreach ($diagnostic in $result.Diagnostics) {
        if ($diagnostic.Severity -in 'Warning', 'Error') { Write-Warning $diagnostic.ToString() }
    }
    if (-not $result.Success) { throw '编译失败。请核对游戏版本及上述错误。' }
    [void][IO.Directory]::CreateDirectory($outputDir)
    [IO.File]::WriteAllBytes((Join-Path $outputDir 'GuanyiPlay.dll'), $buffer.ToArray())
    Copy-Item -LiteralPath $manifest -Destination $outputDir
} finally {
    $buffer.Dispose()
}
Write-Output "已构建 $outputDir"

if ($Install) {
    $mods = Join-Path $GameDir 'mods'
    $destination = Join-Path $mods 'GuanyiPlay'
    $files = @('GuanyiPlay.dll', 'GuanyiPlay.json')
    foreach ($path in @($mods, $destination)) {
        if ((Test-Path -LiteralPath $path) -and
            ((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "安装目录是链接，请检查 $path"
        }
    }
    [void][IO.Directory]::CreateDirectory($destination)
    $existing = @(Get-ChildItem -LiteralPath $destination -Force)
    if ($existing.Count) {
        foreach ($item in $existing) {
            if ($item.Name -notin $files -or $item.PSIsContainer -or $item.LinkType) {
                throw "安装目录有其他文件或链接，已停止安装。请检查 $destination"
            }
        }
        $old = Get-Content -LiteralPath (Join-Path $destination 'GuanyiPlay.json') -Raw | ConvertFrom-Json
        if ($old.id -ne 'GuanyiPlay' -or $old.author -ne 'GuanYi') {
            throw "该目录已被其他 Mod 占用，已停止安装。请检查 $destination"
        }
    }
    foreach ($name in $files) {
        Copy-Item -LiteralPath (Join-Path $outputDir $name) -Destination $destination
    }
    Write-Output "已安装到 $destination，请重启游戏加载。"
}
