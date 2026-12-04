$ErrorActionPreference = 'Stop'
$laneCache = 'H:\Lane_cache'
$lanePython = Join-Path $laneCache 'env\python.exe'

if (-not (Test-Path -LiteralPath $lanePython -PathType Leaf)) {
    throw "LANE Lab's Conda interpreter is missing at $lanePython."
}

$env:HF_HOME = Join-Path $laneCache 'huggingface'
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME 'hub'
$env:HF_XET_CACHE = Join-Path $env:HF_HOME 'xet'
Remove-Item Env:TRANSFORMERS_CACHE -ErrorAction SilentlyContinue
$env:TORCH_HOME = Join-Path $laneCache 'torch'
$env:GRADIO_TEMP_DIR = Join-Path ([System.IO.Path]::GetTempPath()) 'lane-lab-gradio'
$env:GRADIO_ANALYTICS_ENABLED = 'False'

$laneEntryPoint = 'app.py'
$laneArguments = $args
if ($args.Count -gt 0 -and $args[0] -eq 'cli') {
    $laneEntryPoint = 'run_cli.py'
    $laneArguments = $args | Select-Object -Skip 1
} elseif ($args.Count -gt 0 -and $args[0] -eq 'assignment') {
    $laneEntryPoint = 'run_assignment.py'
    $laneArguments = $args | Select-Object -Skip 1
}

Push-Location -LiteralPath $PSScriptRoot
try {
    & $lanePython -B $laneEntryPoint @laneArguments
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
