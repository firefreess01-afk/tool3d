# stl-tex-harness - Cai dat ung dung cho may moi
#   tien_ich\chon_app_de_cai.bat         -> mo panel, tick app muon cai roi bam "Cai dat"
#   0.cai_dat_may_moi.bat        -> tu dong cai TAT CA muc con thieu, khong can bam gi (-Auto)
#
# THU TU CAI (1 -> 9), chia theo luong (so buoc tu dong = thu tu trong $Apps):
#   [A] CHUNG          1. Git   2. Python 3.12
#   [B] LUONG MASK     3. Tool tao mask (BiRefNet, .venv rieng + goi GPU)
#   [C] LUONG RENDER   4. Thu vien harness (.venv)   5. Metashape Pro   6. CloudCompare   7. Blender
#   [D] TUY CHON AI    8. Ollama   9. Model qwen2.5vl:7b          (thuoc luong Render, mac dinh KHONG cai)
#
# Tham so:
#   -Auto                    khong hien panel, cai moi muc chua co
#   -Flow all|mask|render    chi cai 1 luong (mac dinh all). Nhom [A] luon duoc cai.
#   -Skip blender,ollama_model   bo qua mot so muc (dung voi -Auto)
#   -MetashapeKey XXXXX-...  kich hoat license Metashape Pro sau khi cai (tuy chon)
#   -WithOllama              cai them nhom [D] (mac dinh KHONG cai)
param(
    [switch]$Auto,
    [ValidateSet('all', 'mask', 'render')][string]$Flow = 'all',
    [switch]$WithOllama,
    [switch]$DryRun,       # chi liet ke se cai gi, khong cai (dung voi -Auto)
    [string[]]$Skip = @(),
    [string]$MetashapeKey = ''
)

$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$OllamaExeDefault = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
$VisionModel = 'qwen2.5vl:7b'
$MetashapeExe = 'C:\Program Files\Agisoft\Metashape Pro\metashape.exe'
# Tool mask: uu tien auto_mask.tool_dir trong config.yaml, neu khong co thi dung ban trong tools\ (giong core/auto_mask.py)
$MaskToolDir = Join-Path $Root 'tools\Batch_AI_Background_Remover_v4.0'
$cfgMask = Select-String -Path (Join-Path $Root 'config.yaml') -Pattern '^\s*tool_dir:\s*"(.+?)"' -ErrorAction SilentlyContinue | Select-Object -First 1
if ($cfgMask) {
    $cfgDir = $cfgMask.Matches[0].Groups[1].Value -replace '\\\\', '\'
    if (Test-Path (Join-Path $cfgDir 'core\processor.py')) { $MaskToolDir = $cfgDir }
}
$LogFile = Join-Path $Root 'setup_log.txt'
$Skip = @($Skip | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })

# ---------- Tu nang quyen Admin o che do Auto (chi 1 hop UAC thay vi moi app 1 lan) ----------
if ($Auto -and -not $DryRun) {
    $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    if (-not $isAdmin) {
        $argList = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$($MyInvocation.MyCommand.Path)`"", '-Auto')
        if ($Skip) { $argList += @('-Skip', ($Skip -join ',')) }
        if ($MetashapeKey) { $argList += @('-MetashapeKey', $MetashapeKey) }
        if ($WithOllama) { $argList += '-WithOllama' }
        $argList += @('-Flow', $Flow)
        try {
            $p = Start-Process powershell -Verb RunAs -ArgumentList $argList -PassThru -Wait
            exit $p.ExitCode
        } catch {
            Write-Host 'Khong co quyen Admin, tiep tuc o quyen thuong (moi app co the hoi UAC rieng).'
        }
    }
}

# ---------- Tien ich ----------
$script:LogBox = $null
function Write-Log([string]$msg) {
    $line = '[{0}] {1}' -f (Get-Date -Format 'HH:mm:ss'), $msg
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
    if ($script:LogBox) {
        $script:LogBox.AppendText("$line`r`n")
        [System.Windows.Forms.Application]::DoEvents()
    } else { Write-Host $line }
}

function Wait-Proc($proc) {
    while (-not $proc.HasExited) {
        Start-Sleep -Milliseconds 300
        if ($script:LogBox) { [System.Windows.Forms.Application]::DoEvents() }
    }
    return $proc.ExitCode
}

function Invoke-Step([string]$exe, [string]$argLine, [string]$workDir = $Root) {
    # Chay lenh trong cua so rieng (de xem tien do), cho xong, tra ve exit code
    $p = Start-Process -FilePath $exe -ArgumentList $argLine -WorkingDirectory $workDir -PassThru
    return (Wait-Proc $p)
}

function Find-Python312 {
    foreach ($p in "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe", 'C:\Program Files\Python312\python.exe', 'C:\Python312\python.exe') {
        if (Test-Path $p) { return $p }
    }
    return $null
}

function Find-Ollama {
    $c = Get-Command ollama -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    if (Test-Path $OllamaExeDefault) { return $OllamaExeDefault }
    return $null
}

function Test-OllamaServer {
    try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}

function Test-OllamaModel {
    try {
        $tags = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3
        return [bool]($tags.models | Where-Object { $_.name -like "$VisionModel*" })
    } catch { return $false }
}

function Test-VenvReady {
    $py = Join-Path $Root '.venv\Scripts\python.exe'
    if (-not (Test-Path $py)) { return $null }
    & $py -c "import numpy, scipy, open3d, trimesh, yaml, dotenv, pydantic, PIL, requests, anthropic" 2>$null
    if ($LASTEXITCODE -eq 0) { return $py }
    return $null
}

# ---------- Danh sach muc cai dat: thu tu trong mang = thu tu cai (1 -> 8) ----------
# Flow: common = ca 2 luong can | mask | render.  Optional = nhom [D], mac dinh khong cai.
$Groups = [ordered]@{
    'common' = '[A] CHUNG - can cho ca 2 luong'
    'mask'   = '[B] LUONG MASK - tach nen anh'
    'render' = '[C] LUONG RENDER - dung 3D + texture'
    'ai'     = '[D] TUY CHON - AI local cho Vision QA (luong Render)'
}
$Apps = @(
    [pscustomobject]@{ Group='common'; Flow='common'; Key='git'; Name='Git'; Id='Git.Git'
        Note='Dong bo code giua cac may (git clone / pull / push)'
        Detect={ $g = Get-Command git -ErrorAction SilentlyContinue; if ($g) { $g.Source } elseif (Test-Path 'C:\Program Files\Git\cmd\git.exe') { 'C:\Program Files\Git\cmd\git.exe' } } }
    [pscustomobject]@{ Group='common'; Flow='common'; Key='python'; Name='Python 3.12'; Id='Python.Python.3.12'
        Note='Nen cho .venv cua ca 2 luong'; Detect={ Find-Python312 } }

    [pscustomobject]@{ Group='mask'; Flow='mask'; Key='masktool'; Name='Tool tao mask (BiRefNet + GPU)'; Id=''
        Note='Can thu muc tools\Batch_AI_Background_Remover_v4.0'
        Detect={ $p = Join-Path $MaskToolDir '.venv\Scripts\python.exe'; if (Test-Path $p) { $p } } }

    [pscustomobject]@{ Group='render'; Flow='render'; Key='venv'; Name='Thu vien harness (.venv)'; Id=''
        Note='requirements.txt: open3d, trimesh, scipy...'; Detect={ Test-VenvReady } }
    [pscustomobject]@{ Group='render'; Flow='render'; Key='metashape'; Name='Agisoft Metashape Pro'; Id='Agisoft.Metashape.Professional'
        Note='Align anh + chieu texture. Can license Pro'; Detect={ if (Test-Path $MetashapeExe) { $MetashapeExe } } }
    [pscustomobject]@{ Group='render'; Flow='render'; Key='cloudcompare'; Name='CloudCompare'; Id='CloudCompare.CloudCompare'
        Note='ICP / chon diem bang tay'; Detect={ $p='C:\Program Files\CloudCompare\CloudCompare.exe'; if (Test-Path $p) { $p } } }
    [pscustomobject]@{ Group='render'; Flow='render'; Key='blender'; Name='Blender (ban moi nhat)'; Id='BlenderFoundation.Blender'
        Note='UV, polish, xuat GLB'
        Detect={ $b = Get-ChildItem 'C:\Program Files\Blender Foundation\Blender *\blender.exe' -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1; if ($b) { $b.FullName } } }

    [pscustomobject]@{ Group='ai'; Flow='render'; Optional=$true; Key='ollama'; Name='Ollama (AI local)'; Id='Ollama.Ollama'
        Note='Chi can neu dung Vision QA offline thay Gemini/Claude'; Detect={ Find-Ollama } }
    [pscustomobject]@{ Group='ai'; Flow='render'; Optional=$true; Key='ollama_model'; Name="Model $VisionModel (~6 GB)"; Id=''
        Note='Can Ollama, GPU >= 8 GB VRAM'; Detect={ if (Test-OllamaModel) { $VisionModel } } }
)
$n = 1; foreach ($a in $Apps) { $a | Add-Member -NotePropertyName Step -NotePropertyValue ($n++) }   # so buoc = thu tu trong mang
function Get-Label($a) { '{0}. {1}' -f $a.Step, $a.Name }
function Test-InFlow($a, [string]$flow) { $flow -eq 'all' -or $a.Flow -eq 'common' -or $a.Flow -eq $flow }

if ($Auto) {
    $Skip += @($Apps | Where-Object { -not (Test-InFlow $_ $Flow) } | ForEach-Object { $_.Key })
    if (-not $WithOllama) { $Skip += @($Apps | Where-Object { $_.Optional } | ForEach-Object { $_.Key }) }
}

# ---------- Cac buoc cai dat ----------
function Confirm-Winget {
    if (Get-Command winget -ErrorAction SilentlyContinue) { return $true }
    Write-Log 'Chua co winget -> thu cai "App Installer" tu Microsoft...'
    try {
        $tmp = Join-Path $env:TEMP 'AppInstaller.msixbundle'
        Invoke-WebRequest -Uri 'https://aka.ms/getwinget' -OutFile $tmp -UseBasicParsing
        Add-AppxPackage -Path $tmp
        $env:Path += ";$env:LOCALAPPDATA\Microsoft\WindowsApps"
    } catch { Write-Log "  -> Khong cai duoc winget: $($_.Exception.Message)" }
    if (Get-Command winget -ErrorAction SilentlyContinue) { return $true }
    Write-Log 'LOI: can winget. Mo Microsoft Store, cai "App Installer" roi chay lai.'
    return $false
}

function Install-Winget($a) {
    Write-Log "Dang cai $($a.Name) ($($a.Id))..."
    $code = Invoke-Step 'winget' "install --id $($a.Id) -e --source winget --silent --accept-package-agreements --accept-source-agreements"
    # 0 = OK; -1978335189 / -1978335135 = da cai / khong co ban moi
    if ($code -eq 0 -or $code -eq -1978335189 -or $code -eq -1978335135) { Write-Log "  -> OK: $($a.Name)"; return $true }
    Write-Log "  -> LOI (ma $code) khi cai $($a.Name)"; return $false
}

function Install-Venv {
    $py = Find-Python312
    if (-not $py) { Write-Log '  -> Chua co Python 3.12, bo qua .venv.'; return }
    $venvPy = Join-Path $Root '.venv\Scripts\python.exe'
    if (-not (Test-Path $venvPy)) {
        Write-Log "Tao .venv bang $py ..."
        & $py -m venv (Join-Path $Root '.venv')
    }
    $req = if (Test-Path (Join-Path $Root 'requirements.lock.txt')) { 'requirements.lock.txt' } else { 'requirements.txt' }
    Write-Log "pip install -r $req (xem cua so den)..."
    [void](Invoke-Step $venvPy '-m pip install --upgrade pip')
    $code = Invoke-Step $venvPy "-m pip install -r $req"
    if ($code -eq 0) { Write-Log '  -> OK: thu vien Python' } else { Write-Log "  -> LOI pip (ma $code)" }
}

function Install-MaskTool {
    if (-not (Test-Path (Join-Path $MaskToolDir 'core\processor.py'))) {
        Write-Log "  -> Khong thay tool mask o $MaskToolDir (copy thu muc tool vao day, hoac tat auto_mask). Bo qua."
        return
    }
    $py = Find-Python312
    if (-not $py) { Write-Log '  -> Chua co Python 3.12, bo qua tool mask.'; return }
    $venvPy = Join-Path $MaskToolDir '.venv\Scripts\python.exe'
    if (-not (Test-Path $venvPy)) {
        Write-Log 'Tao .venv cho tool mask...'
        & $py -m venv (Join-Path $MaskToolDir '.venv')
    }
    Write-Log 'Cai thu vien tool mask (rembg, onnxruntime...)...'
    [void](Invoke-Step $venvPy '-m pip install --upgrade pip' $MaskToolDir)
    $req = if (Test-Path (Join-Path $MaskToolDir 'requirements.lock.txt')) { 'requirements.lock.txt' } else { 'requirements.txt' }
    $code = Invoke-Step $venvPy "-m pip install -r $req" $MaskToolDir
    if ($code -ne 0) { Write-Log "  -> LOI pip tool mask (ma $code)"; return }
    if (Test-Path (Join-Path $MaskToolDir 'core\gpu_setup.py')) {
        Write-Log 'Cai goi GPU cho tool mask (core.gpu_setup)...'
        [void](Invoke-Step $venvPy '-m core.gpu_setup' $MaskToolDir)
    }
    Save-MaskModel $venvPy
    Write-Log '  -> OK: tool mask'
}

function Get-MaskModelName {
    # auto_mask.model: config.local.yaml uu tien hon config.yaml
    foreach ($name in 'config.local.yaml', 'config.yaml') {
        $p = Join-Path $Root $name
        if (-not (Test-Path $p)) { continue }
        $inBlock = $false
        foreach ($line in Get-Content $p -Encoding UTF8) {
            if ($line -match '^auto_mask:') { $inBlock = $true; continue }
            if ($inBlock -and $line -match '^\S') { break }
            if ($inBlock -and $line -match '^\s+model:\s*"?([\w\-\.]+)"?') { return $matches[1] }
        }
    }
    return 'birefnet-general'
}

function Save-MaskModel([string]$venvPy) {
    # Chi tai model ma harness dung (auto_mask.model). Model khac: tool tu tai khi chon trong giao dien.
    $model = Get-MaskModelName
    $have = (Test-Path (Join-Path $env:USERPROFILE ".rembg\models\$model")) -or (Test-Path (Join-Path $env:USERPROFILE ".u2net\$model.onnx"))
    if ($have) { Write-Log "  Model mask '$model' da co san."; return }
    Write-Log "Tai san model mask '$model' cho harness (co the ~1 GB, xem cua so den)..."
    $code = Invoke-Step $venvPy "-c `"from rembg import new_session; new_session('$model'); print('OK')`"" $MaskToolDir
    if ($code -eq 0) { Write-Log "  -> OK: model $model" } else { Write-Log "  -> LOI tai model $model (ma $code) - tool se tu tai lai lan chay dau" }
}

function Install-OllamaModel {
    $exe = Find-Ollama
    if (-not $exe) { Write-Log '  -> Chua co Ollama, bo qua tai model.'; return }
    if (-not (Test-OllamaServer)) {
        Write-Log 'Khoi dong Ollama server...'
        Start-Process $exe -ArgumentList 'serve' -WindowStyle Hidden | Out-Null
        for ($i = 0; $i -lt 30 -and -not (Test-OllamaServer); $i++) { Start-Sleep 1 }
    }
    if (-not (Test-OllamaServer)) { Write-Log '  -> Khong khoi dong duoc Ollama o cong 11434.'; return }
    Write-Log "Dang tai model $VisionModel (~6 GB, xem tien do o cua so den)..."
    $code = Invoke-Step $exe "pull $VisionModel"
    if ($code -eq 0) { Write-Log "  -> OK: $VisionModel" } else { Write-Log "  -> LOI tai model (ma $code)" }
}

function Complete-Setup {
    # .env tu .env.example neu chua co
    $envFile = Join-Path $Root '.env'
    if (-not (Test-Path $envFile) -and (Test-Path (Join-Path $Root '.env.example'))) {
        Copy-Item (Join-Path $Root '.env.example') $envFile
        Write-Log 'Da tao .env tu .env.example (dien API key neu dung Gemini/OpenAI/Claude).'
    }
    if ($MetashapeKey -and (Test-Path $MetashapeExe)) {
        Write-Log 'Kich hoat license Metashape Pro...'
        $code = Invoke-Step $MetashapeExe "--activate $MetashapeKey"
        Write-Log "  -> Metashape --activate ket thuc (ma $code)"
    }
    # Loi tat ngoai Desktop cho Control Panel
    try {
        $lnk = Join-Path ([Environment]::GetFolderPath('Desktop')) 'stl-tex-harness Control Panel.lnk'
        $target = Join-Path $Root '3.render_dung_3d.bat'
        $old = $null
        if (Test-Path $lnk) { $old = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk).TargetPath }
        if ($old -ne $target) {   # chua co, hoac tro toi ten cu / thu muc khac -> tao lai
            $sh = New-Object -ComObject WScript.Shell
            $s = $sh.CreateShortcut($lnk)
            $s.TargetPath = Join-Path $Root '3.render_dung_3d.bat'
            $s.WorkingDirectory = $Root
            $s.Save()
            Write-Log 'Da tao loi tat "stl-tex-harness Control Panel" ngoai Desktop.'
        }
    } catch { }
}

function Install-Selected([object[]]$selected) {
    if (-not $selected) { Write-Log 'Khong co muc nao can cai.'; Complete-Setup; return }
    $needWinget = [bool]($selected | Where-Object { $_.Id })
    if ($needWinget -and -not (Confirm-Winget)) { return }
    $total = $Apps.Count
    $lastGroup = ''
    foreach ($a in $Apps) {   # thu tu co dinh 1 -> 8
        if (-not ($selected | Where-Object { $_.Key -eq $a.Key })) { continue }
        if ($a.Group -ne $lastGroup) { Write-Log ("===== {0} =====" -f $Groups[$a.Group]); $lastGroup = $a.Group }
        Write-Log ("--- Buoc {0}/{1}: {2}" -f $a.Step, $total, $a.Name)
        switch ($a.Key) {
            'venv'         { Install-Venv }
            'masktool'     { Install-MaskTool }
            'ollama_model' { Install-OllamaModel }
            default        { [void](Install-Winget $a) }
        }
    }
    Complete-Setup
}

function Show-Summary {
    Write-Log '========== TRANG THAI =========='
    foreach ($g in $Groups.Keys) {
        Write-Log $Groups[$g]
        foreach ($a in ($Apps | Where-Object { $_.Group -eq $g })) {
            $found = & $a.Detect
            if ($found) { $tag = '[OK]     ' } elseif ($Skip -contains $a.Key) { $tag = '[BO QUA] ' } else { $tag = '[THIEU]  ' }
            Write-Log ("   {0}{1}" -f $tag, (Get-Label $a))
        }
    }
}

# ---------- Che do tu dong ----------
if ($Auto) {
    Write-Log ("===== SETUP MAY MOI (tu dong) - luong: {0} =====" -f $Flow)
    $missing = @($Apps | Where-Object { $Skip -notcontains $_.Key } | Where-Object { -not (& $_.Detect) })
    if ($missing) { Write-Log ("Can cai: " + (($missing | ForEach-Object { Get-Label $_ }) -join ' | ')) }
    if ($DryRun) { Show-Summary; exit 0 }
    Install-Selected $missing
    Show-Summary
    $venvPy = Join-Path $Root '.venv\Scripts\python.exe'
    if ((Test-Path $venvPy) -and (Test-Path (Join-Path $Root 'doctor.py'))) {
        Write-Host ''
        Write-Host '===== KIEM TRA SUC KHOE (doctor.py - chay thu Metashape/Blender) ====='
        & $venvPy (Join-Path $Root 'doctor.py')
    }
    Write-Log "Xong. Nhat ky: $LogFile"
    Write-Host ''
    Write-Host 'Bam Enter de dong...'
    [void][Console]::ReadLine()
    exit 0
}

# ---------- Panel (GUI) ----------
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$form = New-Object System.Windows.Forms.Form
$form.Text = 'stl-tex-harness - Cai dat ung dung'
$form.Size = New-Object System.Drawing.Size(840, 700)
$form.StartPosition = 'CenterScreen'
$form.Font = New-Object System.Drawing.Font('Segoe UI', 9.5)

$title = New-Object System.Windows.Forms.Label
$title.Text = 'Cai theo thu tu 1 -> 8. Chon nhanh 1 luong bang nut ben duoi, hoac tick tung muc.'
$title.Location = New-Object System.Drawing.Point(12, 10); $title.AutoSize = $true
$form.Controls.Add($title)

$list = New-Object System.Windows.Forms.ListView
$list.View = 'Details'; $list.CheckBoxes = $true; $list.FullRowSelect = $true; $list.ShowGroups = $true
$list.Location = New-Object System.Drawing.Point(12, 36); $list.Size = New-Object System.Drawing.Size(800, 330)
[void]$list.Columns.Add('Buoc / Ung dung', 300)
[void]$list.Columns.Add('Trang thai', 100)
[void]$list.Columns.Add('Ghi chu / duong dan', 380)
$LvGroups = @{}
foreach ($g in $Groups.Keys) {
    $lvg = New-Object System.Windows.Forms.ListViewGroup($g, $Groups[$g])
    [void]$list.Groups.Add($lvg); $LvGroups[$g] = $lvg
}
$form.Controls.Add($list)

$log = New-Object System.Windows.Forms.TextBox
$log.Multiline = $true; $log.ScrollBars = 'Vertical'; $log.ReadOnly = $true
$log.Font = New-Object System.Drawing.Font('Consolas', 9)
$log.Location = New-Object System.Drawing.Point(12, 452); $log.Size = New-Object System.Drawing.Size(800, 196)
$form.Controls.Add($log)
$script:LogBox = $log

function Update-Status {
    $list.Items.Clear()
    foreach ($a in $Apps) {
        $found = & $a.Detect
        $item = New-Object System.Windows.Forms.ListViewItem((Get-Label $a), $LvGroups[$a.Group])
        $item.Tag = $a
        if ($found) {
            [void]$item.SubItems.Add('DA CAI'); [void]$item.SubItems.Add([string]$found)
            $item.ForeColor = [System.Drawing.Color]::ForestGreen; $item.Checked = $false
        } elseif ($a.Optional) {
            [void]$item.SubItems.Add('TUY CHON'); [void]$item.SubItems.Add($a.Note)
            $item.ForeColor = [System.Drawing.Color]::DarkOrange; $item.Checked = $false
        } else {
            [void]$item.SubItems.Add('CHUA CO'); [void]$item.SubItems.Add($a.Note)
            $item.ForeColor = [System.Drawing.Color]::Firebrick; $item.Checked = $true
        }
        [void]$list.Items.Add($item)
    }
}

function Select-Flow([string]$flow) {
    # Tick cac muc CHUA CAI cua luong (bo nhom tuy chon AI), bo tick phan con lai
    foreach ($i in $list.Items) {
        $a = $i.Tag
        $installed = $i.SubItems[1].Text -eq 'DA CAI'
        $i.Checked = (-not $installed) -and (-not $a.Optional) -and (Test-InFlow $a $flow)
    }
    Write-Log ("Da chon luong: {0}" -f $flow)
}

function New-Button([string]$text, [int]$x, [int]$y, [int]$w) {
    $b = New-Object System.Windows.Forms.Button
    $b.Text = $text; $b.Size = New-Object System.Drawing.Size($w, 30)
    $b.Location = New-Object System.Drawing.Point($x, $y)
    $form.Controls.Add($b); return $b
}
# Hang 1: chon nhanh theo luong
$btnMask   = New-Button 'Chi luong MASK (1-3)'    12 374 170
$btnRender = New-Button 'Chi luong RENDER (1-2,4-7)' 190 374 190
$btnBoth   = New-Button 'Ca 2 luong (1-7)'         388 374 150
$btnAI     = New-Button '+ AI local (8-9)'         546 374 130
# Hang 2: hanh dong
$btnInstall = New-Button 'CAI DAT MUC DA CHON'     12 412 200
$btnRefresh = New-Button 'Kiem tra lai'            220 412 120
$btnNone    = New-Button 'Bo chon het'             348 412 120

$btnMask.Add_Click({ Select-Flow 'mask' })
$btnRender.Add_Click({ Select-Flow 'render' })
$btnBoth.Add_Click({ Select-Flow 'all' })
$btnAI.Add_Click({
    foreach ($i in $list.Items) { if ($i.Tag.Optional -and $i.SubItems[1].Text -ne 'DA CAI') { $i.Checked = $true } }
    Write-Log 'Da them nhom AI local (8-9).'
})
$btnNone.Add_Click({ foreach ($i in $list.Items) { $i.Checked = $false } })
$btnRefresh.Add_Click({ Update-Status; Write-Log 'Da kiem tra lai trang thai.' })
$btnInstall.Add_Click({
    $selected = @($list.CheckedItems | ForEach-Object { $_.Tag })
    if (-not $selected) { Write-Log 'Chua chon muc nao.'; return }
    $btnInstall.Enabled = $false
    Install-Selected $selected
    Write-Log 'HOAN TAT. Dang kiem tra lai...'
    Update-Status
    $btnInstall.Enabled = $true
})

Update-Status
Write-Log 'San sang. Muc "CHUA CO" cua ca 2 luong da duoc tick san (nhom AI local thi khong).'
[void]$form.ShowDialog()
