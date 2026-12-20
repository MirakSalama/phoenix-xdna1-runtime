$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$project=(Resolve-Path ../..).Path
$base="$project/experiments/122_bionic_combined/final"
$out="$project/experiments/163_integration/phoenix-lfm3-int8-win-x86_64-avx2-0.7.1"
$vswhere = Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio/Installer/vswhere.exe'
$dev = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find 'Common7/Tools/Launch-VsDevShell.ps1' | Select-Object -First 1
& $dev -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Null
Set-Location "$project/experiments/163_integration"
& cl.exe /nologo /MT /O2 /EHsc /std:c++17 /utf-8 "$PSScriptRoot/launcher.cpp" /link /out:launcher.exe
if($LASTEXITCODE){throw 'compile failed'}
New-Item -ItemType Directory $out -Force|Out-Null
Copy-Item "$base/*" $out -Recurse -Force
Copy-Item "$base/llama-server.exe" "$out/phoenix-auto.exe" -Force
Copy-Item launcher.exe "$out/llama-server.exe" -Force
Copy-Item "$PSScriptRoot/bridge.py" $out -Force
(Resolve-Path "$project/dist/Phoenix-AI-Portable-win-x64/App").Path|Set-Content "$out/portable.txt" -Encoding utf8NoBOM
$m=Get-Content "$base/backend-manifest.json" -Raw|ConvertFrom-Json
$m.name='phoenix-lfm3-int8-win-x86_64-avx2'
$m.version='0.7.1'
$m|ConvertTo-Json -Depth 12|Set-Content "$out/backend-manifest.json" -Encoding utf8NoBOM
$d=Get-Content "$base/display-data.json" -Raw|ConvertFrom-Json -NoEnumerate
$d[0][1].displayName='Phoenix LFM3 INT8 (NPU, 1024)'
$d[0][1].description='Local LFM3 QAD Q4_0 with Phoenix portable. Greedy text only, 1024 tokens, one slot. Larger contexts and other models use Phoenix Auto.'
ConvertTo-Json -InputObject $d -Depth 6|Set-Content "$out/display-data.json" -Encoding utf8NoBOM
$a=Get-Content "$base/engine-protocol-server-artifacts.json" -Raw|ConvertFrom-Json
foreach($item in 'phoenix-auto.exe','bridge.py','portable.txt'){
 $a.files+=@{relative_path=$item;executable=($item -eq 'phoenix-auto.exe')}
}
$a|ConvertTo-Json -Depth 7|Set-Content "$out/engine-protocol-server-artifacts.json" -Encoding utf8NoBOM
foreach($file in $a.files){if(!(Test-Path "$out/$($file.relative_path)")){throw $file.relative_path}}
Write-Output 'Staged'
