# One Nsight Systems capture per backend, then kernel / API summaries.  Run from anywhere:  powershell -File backend\bench\nsys_capture.ps1
$R = (Resolve-Path "$PSScriptRoot\..\..").Path; . "$R\env.ps1"
$nsys = (Get-ChildItem "$R\tools" -Recurse -Filter nsys.exe | Where-Object { $_.FullName -match 'target-windows-x64' } | Select-Object -First 1).FullName
$out = "$R\outputs\nsys"; New-Item -ItemType Directory -Force $out | Out-Null
Set-Location "$R\backend\trt\debug"   # any folder works; outputs go to outputs\nsys
foreach ($b in 'pytorch', 'triton-fp16') {
    & $nsys profile --trace=cuda,nvtx,cublas,cuDNN,wddm --sample=none --cpuctxsw=none --force-overwrite=true `
        -o "$out\sdxl_$b" "$R\.venv\Scripts\python.exe" "$R\backend\trt\debug\debug_gen.py" $b 1 | Select-String 'gen_ms|Generated'
    & $nsys stats --report cuda_gpu_kern_sum --report cuda_api_sum --format csv --output "$out\sdxl_$b" "$out\sdxl_$b.nsys-rep" | Out-Null
}
Get-ChildItem $out | Select-Object Name, Length
