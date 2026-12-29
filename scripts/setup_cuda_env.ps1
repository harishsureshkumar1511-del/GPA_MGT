# ==============================================================================
# Automated CUDA PyTorch Environment Provisioner for MGT PINN-DAE
# Target: Python 3.12 / 3.11 with PyTorch CUDA 12.4 (torch==2.5.1+cu124)
# Hardware Target: NVIDIA GeForce RTX 3060 Laptop GPU
# ==============================================================================

param(
    [string]$VenvPath = "E:\MGT_PINN\.venv_cuda",
    [string]$PythonVersion = "3.12"
)

$ErrorActionPreference = "Stop"

Write-Host "====================================================================" -ForegroundColor Cyan
Write-Host "MGT PINN-DAE: Dedicated CUDA PyTorch Virtual Environment Setup" -ForegroundColor Cyan
Write-Host "Target Architecture: NVIDIA RTX 3060 (CUDA 12.4 / cu124)" -ForegroundColor Cyan
Write-Host "====================================================================" -ForegroundColor Cyan

# 1. Check Internet Connectivity to PyTorch Wheel Server
Write-Host "[*] Testing connection to https://download.pytorch.org..." -ForegroundColor Yellow
$connected = Test-NetConnection -ComputerName download.pytorch.org -Port 443 -InformationLevel Quiet
if (-not $connected) {
    Write-Host "[!] ERROR: Cannot reach download.pytorch.org. External internet connection required." -ForegroundColor Red
    exit 1
}
Write-Host "[+] Connection established successfully." -ForegroundColor Green

# 2. Provision Virtual Environment
Write-Host "[*] Provisioning isolated Python $PythonVersion environment at: $VenvPath..." -ForegroundColor Yellow
$hasUv = Get-Command uv -ErrorAction SilentlyContinue

if ($hasUv) {
    Write-Host "[+] Found uv package manager. Utilizing high-speed uv provisioner..." -ForegroundColor Green
    uv venv $VenvPath --python $PythonVersion --seed
    $pyCmd = "$VenvPath\Scripts\python.exe"
} else {
    Write-Host "[*] uv not found, using standard py launcher..." -ForegroundColor Yellow
    py -$PythonVersion -m venv $VenvPath
    $pyCmd = "$VenvPath\Scripts\python.exe"
}

if (-not (Test-Path $pyCmd)) {
    Write-Host "[!] ERROR: Virtual environment python executable not found at $pyCmd" -ForegroundColor Red
    exit 1
}

# 3. Install PyTorch with CUDA 12.4 Acceleration and Project Dependencies
Write-Host "[*] Installing PyTorch 2.5.1 with CUDA 12.4 acceleration and dependencies..." -ForegroundColor Yellow

if ($hasUv) {
    Write-Host "[*] Running uv pip install with cu124 index..." -ForegroundColor Cyan
    uv pip install --python $pyCmd torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
    uv pip install --python $pyCmd -r E:\MGT_PINN\requirements.txt
} else {
    $pipCmd = "$VenvPath\Scripts\pip.exe"
    & $pipCmd install --upgrade pip
    & $pipCmd install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
    & $pipCmd install -r E:\MGT_PINN\requirements.txt
}

# 4. Verify CUDA Device Binding and Tensor Execution on RTX 3060
Write-Host "[*] Verifying CUDA GPU device binding and executing hardware test..." -ForegroundColor Yellow
$verifyScript = @"
import sys
import torch
print('=' * 60)
print('CUDA Hardware Verification:')
print('  Python Version:   ', sys.version.split()[0])
print('  PyTorch Version:  ', torch.__version__)
print('  CUDA Available:   ', torch.cuda.is_available())
if torch.cuda.is_available():
    dev_id = 0
    dev_name = torch.cuda.get_device_name(dev_id)
    props = torch.cuda.get_device_properties(dev_id)
    print('  GPU Device Name:  ', dev_name)
    print('  CUDA Capability:  ', f'{props.major}.{props.minor}')
    print('  Total GPU Memory: ', f'{props.total_memory / (1024**2):.1f} MB')
    
    # Tensor operation test
    x = torch.randn(2048, 2048, device='cuda')
    y = torch.matmul(x, x)
    torch.cuda.synchronize()
    print('  CUDA GEMM Test:    SUCCESS (2048x2048 Matmul verified)')
    
    # Verify PINN model loading onto GPU
    sys.path.insert(0, 'E:/MGT_PINN')
    from src.models.pinn_dae import DualHeadMGT_PINN
    model = DualHeadMGT_PINN(in_features=9).to('cuda')
    dummy_in = torch.randn(16, 9, device='cuda')
    latent, health = model(dummy_in)
    print('  PINN-DAE on CUDA:  SUCCESS (Latent shape: ' + str(list(latent.shape)) + ', Health shape: ' + str(list(health.shape)) + ')')
    print('=' * 60)
    print('[+] FULL HARDWARE ACCELERATION READY FOR NVIDIA RTX 3060!')
else:
    print('=' * 60)
    print('[!] CUDA is NOT available. Check NVIDIA driver!')
    sys.exit(1)
"@

& $pyCmd -c $verifyScript

Write-Host "[+] Environment successfully created and validated at: $VenvPath" -ForegroundColor Green
Write-Host "[+] To activate in PowerShell run: & '$VenvPath\Scripts\Activate.ps1'" -ForegroundColor Cyan
Write-Host "[+] To train on GPU run: python src\training\trainer.py --device cuda" -ForegroundColor Cyan
