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
$env:GRADIO_TEMP_DIR = Join-Path $laneCache 'gradio'
$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:TEMP = Join-Path $laneCache 'temp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null

$laneEntryPoint = 'app.py'
$laneArguments = $args
if ($args.Count -gt 0 -and $args[0] -eq 'cli') {
    $laneEntryPoint = 'run_cli.py'
    $laneArguments = $args | Select-Object -Skip 1
}

Push-Location -LiteralPath $PSScriptRoot
try {
    & $lanePython $laneEntryPoint @laneArguments
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
