@echo off
rem Start the web GUI (Windows). Runs setup.bat first if the environment is missing.
rem   run.bat                       open http://127.0.0.1:7860
rem   run.bat --gpu                 (first start only) install PyTorch for NVIDIA GPUs
rem   run.bat --host 0.0.0.0        let other devices on your network open it
rem   run.bat --max-file-size 5mb   largest upload accepted (default 10mb)
setlocal
cd /d "%~dp0"
set SETUP=
set ARGS=
:parse
if "%~1"=="" goto done
if /i "%~1"=="--gpu" (set SETUP=--gpu) else (set ARGS=%ARGS% %1)
shift
goto parse
:done
if not exist .venv\.installed (call setup.bat %SETUP% || goto fail)
.venv\Scripts\python -s website.py %ARGS%
goto end
:fail
pause
:end
