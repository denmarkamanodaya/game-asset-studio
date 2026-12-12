# Dot-source this (". .\env.ps1") to keep every cache and tool inside this project folder.
$R = $PSScriptRoot
$env:UV_CACHE_DIR          = "$R\.cache\uv"
$env:UV_PYTHON_INSTALL_DIR = "$R\tools\python"
$env:UV_PYTHON_PREFERENCE  = "only-managed"
$env:HF_HOME               = "$R\models\hf"
$env:TORCH_HOME            = "$R\models\torch"
$env:PIP_CACHE_DIR         = "$R\.cache\pip"
$env:npm_config_cache      = "$R\.cache\npm"
$env:TMP = $env:TEMP       = "$R\.cache\tmp"
New-Item -ItemType Directory -Force $env:TMP | Out-Null
