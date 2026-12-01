# 짐싹 AI 분석기 설치 (setup.bat이 부른다). 여러 번 실행해도 된다.
# 하는 일: worker.env 만들기 → (GPU면) NVIDIA 드라이버 확인 → Python 3.12 찾기 → .venv 만들기
#          → PyTorch 2.9.1(worker.env의 TORCH_VARIANT) → 나머지 패키지(requirements-lock.txt) → 점검
# 시스템 설정(드라이버, 절전, 방화벽 등)은 바꾸지 않는다.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Fail($msg) {
    Write-Host ""
    Write-Host "[설치 실패] $msg" -ForegroundColor Red
    exit 1
}

function Run($exe, [string[]]$argList, $what) {
    Write-Host "  > $what" -ForegroundColor DarkGray
    & $exe @argList
    if ($LASTEXITCODE -ne 0) { Fail "$what (종료 코드 $LASTEXITCODE)" }
}

Write-Host "=== 짐싹 AI 분석기 설치 ===" -ForegroundColor Cyan
Write-Host "설치 폴더: $Root"
if ($Root -match '[^\x21-\x7E\\:]') {
    Write-Host "[주의] 폴더 경로에 한글이나 띄어쓰기가 있습니다. 문제가 생기면 C:\jimssak_ai 같은 영어 경로로 옮겨 다시 설치하세요." -ForegroundColor Yellow
}

# 1. 설정 파일
if (-not (Test-Path "$Root\worker.env")) {
    Copy-Item "$Root\worker.env.example" "$Root\worker.env"
    Write-Host "[1/6] worker.env를 만들었습니다. 설치가 끝나면 메모장으로 열어 ANALYSIS_WORKER_KEY를 넣으세요."
} else {
    Write-Host "[1/6] worker.env가 이미 있어 그대로 둡니다."
}
$cfg = @{ DEVICE = 'cuda'; TORCH_VARIANT = 'cu128' }
foreach ($line in Get-Content "$Root\worker.env" -Encoding UTF8) {
    $s = $line.Trim()
    if ($s -eq '' -or $s.StartsWith('#') -or -not $s.Contains('=')) { continue }
    $k, $v = $s.Split('=', 2)
    $cfg[$k.Trim()] = $v.Trim().Trim('"').Trim("'")
}
$device = $cfg['DEVICE'].ToLower()
$variant = $cfg['TORCH_VARIANT'].ToLower()
if ($device -notin @('cuda', 'cpu')) { Fail "worker.env의 DEVICE는 cuda 또는 cpu여야 합니다: $device" }
if ($device -eq 'cpu') { $variant = 'cpu' }
if ($variant -notmatch '^(cu\d{3}|cpu)$') { Fail "worker.env의 TORCH_VARIANT 형식이 틀렸습니다(예: cu128): $variant" }
Write-Host "      장치: $device / PyTorch 종류: $variant"

# 2. NVIDIA 드라이버
if ($device -eq 'cuda') {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi) { Fail "nvidia-smi를 찾지 못했습니다. NVIDIA 그래픽 드라이버를 먼저 설치하세요(https://www.nvidia.com/drivers)." }
    Write-Host "[2/6] NVIDIA 드라이버 확인:"
    & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    if ($LASTEXITCODE -ne 0) { Fail "nvidia-smi 실행 실패. 드라이버 설치 상태를 확인하세요." }
} else {
    Write-Host "[2/6] DEVICE=cpu — GPU 확인을 건너뜁니다(시험용)."
}

# 3. Python 3.12
$py = $null
$pyArgs = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    try {
        $null = & py -3.12 -c "import sys" 2>$null
        if ($LASTEXITCODE -eq 0) { $py = 'py'; $pyArgs = @('-3.12') }
    } catch { }
}
if (-not $py -and (Get-Command python -ErrorAction SilentlyContinue)) {
    try {
        $ver = & python -c "import sys;print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($ver -eq '3.12') { $py = 'python' }
    } catch { }
}
if (-not $py) {
    Fail ("Python 3.12를 찾지 못했습니다. https://www.python.org/downloads/ 에서 Python 3.12.x(Windows installer 64-bit)를 설치하고 " +
          "설치 화면 아래 'Add python.exe to PATH'를 체크한 뒤 setup.bat을 다시 실행하세요.")
}
Write-Host "[3/6] Python 3.12 찾음: $py $pyArgs"

# 4. 가상환경
$venvPy = "$Root\.venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Run $py ($pyArgs + @('-m', 'venv', "$Root\.venv")) "가상환경 만들기(.venv)"
}
Run $venvPy @('-m', 'pip', 'install', '--upgrade', 'pip') "pip 업데이트"
Write-Host "[4/6] 가상환경 준비 완료"

# 5. PyTorch → 나머지 패키지 (torch 버전이 바뀌지 않게 고정)
$index = "https://download.pytorch.org/whl/$variant"
Run $venvPy @('-m', 'pip', 'install', 'torch==2.9.1', 'torchvision==0.24.1', '--index-url', $index) "PyTorch 2.9.1 ($variant) 설치 — 2~3GB라 오래 걸릴 수 있어요"
Set-Content -Path "$Root\.venv\torch-constraints.txt" -Value "torch==2.9.1`r`ntorchvision==0.24.1" -Encoding ASCII
$req = "$Root\requirements-lock.txt"
if (-not (Test-Path $req)) { $req = "$Root\requirements-worker.txt" }
Run $venvPy @('-m', 'pip', 'install', '-r', $req, '-c', "$Root\.venv\torch-constraints.txt") "분석기 패키지 설치($(Split-Path -Leaf $req))"
Write-Host "[5/6] 패키지 설치 완료"

# 6. 점검(서버 확인은 키가 있을 때만)
Write-Host "[6/6] 점검을 실행합니다..."
$stArgs = @("$Root\tools\selftest.py")
if (-not $cfg['ANALYSIS_WORKER_KEY']) { $stArgs += '--skip-server' }
& $venvPy @stArgs
$rc = $LASTEXITCODE
Write-Host ""
if ($rc -eq 0) {
    Write-Host "설치와 점검이 끝났습니다." -ForegroundColor Green
    if (-not $cfg['ANALYSIS_WORKER_KEY']) {
        Write-Host "다음: worker.env에 ANALYSIS_WORKER_KEY를 넣고 selftest.bat → start.bat --once 순서로 확인하세요."
    } else {
        Write-Host "다음: start.bat --once 로 실제 작업 하나를 처리해 보세요."
    }
} else {
    Write-Host "점검에서 실패한 항목이 있습니다. logs 폴더의 selftest-*.json 파일을 AI 담당자에게 보내 주세요." -ForegroundColor Yellow
    exit $rc
}
