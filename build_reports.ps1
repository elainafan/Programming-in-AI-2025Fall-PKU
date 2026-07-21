param(
    [string]$LatexmkPath = "latexmk"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

$labReports = 1..6 | ForEach-Object {
    $directory = Join-Path $root "Lab$_"
    $sources = @(Get-ChildItem -LiteralPath $directory -File -Filter "*.tex")
    if ($sources.Count -ne 1) {
        throw "Expected one LaTeX report in $directory, found $($sources.Count)."
    }
    $sources[0].FullName
}

$reports = @($labReports) + @(
    (Join-Path $root "Final_Project\Task1\Task1.tex"),
    (Join-Path $root "Final_Project\Task2\Task2.tex"),
    (Join-Path $root "Final_Project\Task3\Task3.tex"),
    (Join-Path $root "Final_Project\Bonus\Bonus.tex")
)

$artifactExtensions = @(
    ".aux",
    ".bbl",
    ".bcf",
    ".blg",
    ".fdb_latexmk",
    ".fls",
    ".log",
    ".out",
    ".run.xml",
    ".synctex.gz",
    ".toc",
    ".xdv"
)

$buildArtifacts = foreach ($source in $reports) {
    $directory = Split-Path -Parent $source
    $stem = [IO.Path]::GetFileNameWithoutExtension($source)
    foreach ($extension in $artifactExtensions) {
        Join-Path $directory "$stem$extension"
    }
}

try {
    foreach ($source in $reports) {
        if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
            throw "Missing LaTeX report source: $source"
        }

        $directory = Split-Path -Parent $source
        $stem = [IO.Path]::GetFileNameWithoutExtension($source)

        Push-Location $directory
        try {
            & $LatexmkPath -silent -xelatex -interaction=nonstopmode -halt-on-error -file-line-error "$stem.tex"
            if ($LASTEXITCODE -ne 0) {
                throw "LaTeX build failed for $source"
            }

            $log = Join-Path $directory "$stem.log"
            $layoutWarnings = Select-String -LiteralPath $log -Pattern "Overfull \\hbox|Missing character" -ErrorAction SilentlyContinue
            if ($layoutWarnings) {
                Write-Warning "Layout warnings in $source"
                $layoutWarnings | ForEach-Object { Write-Warning $_.Line }
            }
        }
        finally {
            Pop-Location
        }
    }
}
finally {
    $rootPrefix = [IO.Path]::GetFullPath($root).TrimEnd('\') + '\'
    $buildArtifacts | Sort-Object -Unique | ForEach-Object {
        $artifact = [IO.Path]::GetFullPath($_)
        if (-not $artifact.StartsWith($rootPrefix, [StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to clean a file outside the workspace: $artifact"
        }
        if (Test-Path -LiteralPath $artifact) {
            Remove-Item -LiteralPath $artifact -Force
        }
    }
}

Write-Output "Built $($reports.Count) anonymized reports from LaTeX sources."
