# Transform2Shape AI — Native Windows TRELLIS.2 Environment Activation
$env:HF_HOME = "G:\t2s_env\cache\huggingface"
$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:TORCH_HOME = "G:\t2s_env\cache\torch"
$env:TRITON_CACHE_DIR = "G:\t2s_env\cache\triton"
$env:PIP_CACHE_DIR = "G:\t2s_env\cache\pip"
$env:TEMP = "G:\t2s_env\tmp"
$env:TMP = "G:\t2s_env\tmp"
$env:CUDA_HOME = "G:\t2s_env\miniforge3\envs\trellis2"
$env:CUDA_PATH = "G:\t2s_env\miniforge3\envs\trellis2"
$env:ATTN_BACKEND = "xformers"
$env:SPARSE_ATTN_BACKEND = "xformers"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$env:OPENCV_IO_ENABLE_OPENEXR = "1"
$env:PYTHONPATH = "G:\t2s_env\vendor\TRELLIS.2"

# Import VS 2022 x64 MSVC toolchain environment for runtime Triton JIT compilation
$vcvars = "G:\t2s_env\vs2022_buildtools\VC\Auxiliary\Build\vcvars64.bat"
if (Test-Path $vcvars) {
    cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
        if ($_ -match "^([^=]+)=(.*)$") {
            [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
        }
    }
}

$TrellisPaths = @(
    "G:\t2s_env\miniforge3\envs\trellis2",
    "G:\t2s_env\miniforge3\envs\trellis2\Scripts",
    "G:\t2s_env\miniforge3\envs\trellis2\Library\bin",
    "G:\t2s_env\miniforge3\envs\trellis2\bin"
)
$env:PATH = ($TrellisPaths -join ";") + ";" + $env:PATH

Write-Host "Activated Transform2Shape TRELLIS.2 Windows environment (G:\t2s_env)" -ForegroundColor Green
Write-Host "CUDA_HOME=$env:CUDA_HOME | ATTN_BACKEND=$env:ATTN_BACKEND | HF_HOME=$env:HF_HOME"
