@echo off
rem Create the Python environment for this folder (Windows): .venv\ with PyTorch + requirements.txt, then check it.
rem Needs internet; takes a few minutes. Safe to re-run.
rem   setup.bat               CPU-only PyTorch (the PyPI default on Windows)
rem   setup.bat --gpu         PyTorch for NVIDIA GPUs (CUDA 12.4) - use this to train attacks at a sensible speed
rem   setup.bat --cuda cu126  PyTorch for a specific CUDA version
setlocal
cd /d "%~dp0"
set TORCH_INDEX=
:parse
if "%~1"=="" goto done
if /i "%~1"=="--gpu" set TORCH_INDEX=https://download.pytorch.org/whl/cu124
if /i "%~1"=="--cuda" (set TORCH_INDEX=https://download.pytorch.org/whl/%~2& shift)
shift
goto parse
:done
echo ^>^> Creating .venv
py -3 -m venv .venv || python -m venv .venv || goto fail
.venv\Scripts\python -m pip install --upgrade pip || goto fail
if not "%TORCH_INDEX%"=="" (.venv\Scripts\python -m pip install torch torchvision --index-url %TORCH_INDEX% || goto fail)
.venv\Scripts\python -m pip install -r requirements.txt || goto fail
type nul > .venv\.installed
.venv\Scripts\python -s check_env.py
goto end
:fail
echo Setup failed. Install Python 3.10-3.13 from https://www.python.org (tick "Add python.exe to PATH") and try again.
exit /b 1
:end
