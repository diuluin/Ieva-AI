@echo off
echo ===============================
echo   CUDA / GPU DIAGNOSTIKA
echo ===============================

echo.
echo [1] Tikrinama NVIDIA driveriu versija...
nvidia-smi
if %errorlevel% neq 0 (
    echo.
    echo !!! NVIDIA driveriai nerasti.
    echo !!! GPU nenaudojamas.
    goto pytorch
)

echo.
echo [2] Tikrinama CUDA versija is nvidia-smi...
for /f "tokens=3" %%a in ('nvidia-smi ^| findstr /C:"CUDA Version"') do set CUDA_VER=%%a
echo Rasta CUDA versija: %CUDA_VER%

echo.
echo [3] Tikrinama ar CUDA versija suderinama su PyTorch...
if "%CUDA_VER%"=="12.6" (
    echo !!! CUDA 12.6 yra per nauja ir NESUDERINAMA su PyTorch.
    echo !!! Reikia driveriu su CUDA 12.1.
)

if "%CUDA_VER%"=="12.5" (
    echo !!! CUDA 12.5 yra per nauja ir NESUDERINAMA su PyTorch.
    echo !!! Reikia driveriu su CUDA 12.1.
)

if "%CUDA_VER%"=="12.4" (
    echo !!! CUDA 12.4 yra per nauja ir NESUDERINAMA su PyTorch.
    echo !!! Reikia driveriu su CUDA 12.1.
)

if "%CUDA_VER%"=="12.3" (
    echo !!! CUDA 12.3 yra per nauja ir NESUDERINAMA su PyTorch.
    echo !!! Reikia driveriu su CUDA 12.1.
)

if "%CUDA_VER%"=="12.2" (
    echo !!! CUDA 12.2 yra per nauja ir NESUDERINAMA su PyTorch.
    echo !!! Reikia driveriu su CUDA 12.1.
)

if "%CUDA_VER%"=="12.1" (
    echo +++ CUDA 12.1 yra suderinama su PyTorch. Viskas gerai.
)

echo.
:pytorch
echo [4] Tikrinama PyTorch CUDA...
python - << "EOF"
import torch
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA version:", torch.version.cuda)
print("GPU count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))
else:
    print("GPU name: NO GPU DETECTED")
EOF

echo.
echo ===============================
echo   DIAGNOSTIKA BAIGTA
echo ===============================
pause
