# Dong goi stl-tex-harness de mang sang may moi (chay o MAY CU).
# Tao 1 file zip gom: code harness + tool mask (bo .venv) + .env/.qa_agent_config.json (neu co).
# O may moi: giai nen -> bam dup 0.cai_dat_may_moi.bat.
#   powershell -ExecutionPolicy Bypass -File pack_for_new_machine.ps1 [-OutZip D:\stl-tex-harness_setup.zip] [-NoSecrets]
param(
    [string]$OutZip = '',
    [switch]$NoSecrets
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $OutZip) { $OutZip = Join-Path (Split-Path -Parent $Root) 'stl-tex-harness_setup.zip' }

$stage = Join-Path $env:TEMP ('stl-tex-harness_pack_' + (Get-Date -Format 'yyyyMMddHHmmss'))
$dst = Join-Path $stage 'stl-tex-harness'
New-Item -ItemType Directory -Force $dst | Out-Null

Write-Host '[1/3] Copy code harness (bo .venv, output, work, cache)...'
$xd = @('.venv', '__pycache__', '.pytest_cache', 'work', 'output', 'testdata', 'packs', '_supervisor_runs', '.git')
$xf = @('*.pyc', '*.log', '*.zip', '*.blend', '*.blend1', '*.psx', 'batch_summary.*', 'setup_log.txt', 'config.local.yaml', '.gpu_checked')
if ($NoSecrets) { $xf += @('.env', '.qa_agent_config.json') }
robocopy $Root $dst /E /XD $xd output_* *.files /XF $xf /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy loi (ma $LASTEXITCODE)" }

Write-Host '[2/3] Copy tool mask vao tools\Batch_AI_Background_Remover_v4.0 ...'
$maskSrc = $null
$m = Select-String -Path (Join-Path $Root 'config.yaml') -Pattern '^\s*tool_dir:\s*"(.+?)"' | Select-Object -First 1
if ($m) { $maskSrc = $m.Matches[0].Groups[1].Value -replace '\\\\', '\' }
if (-not ($maskSrc -and (Test-Path (Join-Path $maskSrc 'core\processor.py')))) {
    $maskSrc = Join-Path $Root 'tools\Batch_AI_Background_Remover_v4.0'
}
if (Test-Path (Join-Path $maskSrc 'core\processor.py')) {
    $maskDst = Join-Path $dst 'tools\Batch_AI_Background_Remover_v4.0'
    robocopy $maskSrc $maskDst /E /XD .venv __pycache__ /XF .gpu_checked *.pyc /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy tool mask loi (ma $LASTEXITCODE)" }
} else {
    Write-Host '  (khong thay tool mask, bo qua)'
}

Write-Host '[3/3] Nen zip...'
if (Test-Path $OutZip) { Remove-Item $OutZip -Force }
Compress-Archive -Path $dst -DestinationPath $OutZip -CompressionLevel Optimal
Remove-Item $stage -Recurse -Force

$mb = [math]::Round((Get-Item $OutZip).Length / 1MB, 1)
Write-Host ''
Write-Host "XONG: $OutZip ($mb MB)"
if (-not $NoSecrets) { Write-Host 'Luu y: zip co chua .env (API key) neu co - dung chia se cong khai.' }
Write-Host 'May moi: giai nen -> bam dup stl-tex-harness\0.cai_dat_may_moi.bat'
