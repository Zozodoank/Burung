@echo off
setlocal EnableExtensions

title AvianAutoStudio // 1440p Smart Router Launcher
cd /d "%~dp0"

echo ============================================================================
echo   AVIAN AUTO STUDIO // WINDOWS 1440P SMART ROUTER
echo ============================================================================
echo.

rem Include standard Windows Python, Deno/Node JS runtimes, and WinGet FFmpeg locations in session PATH
set "PATH=%LOCALAPPDATA%\Programs\Python\Python311;%LOCALAPPDATA%\Programs\Python\Python311\Scripts;%LOCALAPPDATA%\Programs\Python\Python312;%LOCALAPPDATA%\Programs\Python\Python312\Scripts;%ProgramFiles%\Python311;%ProgramFiles%\Python311\Scripts;%ProgramFiles%\Python312;%ProgramFiles%\Python312\Scripts;C:\Python311;C:\Python311\Scripts;%USERPROFILE%\.deno\bin;%ProgramFiles%\nodejs;%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"

for /d %%P in ("%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*") do (
    for /d %%B in ("%%P\ffmpeg*") do (
        if exist "%%B\bin\ffmpeg.exe" call :prepend_path "%%B\bin"
    )
)

rem 1. Check Python availability
set "PY_CMD="
python --version >nul 2>nul
if not errorlevel 1 set "PY_CMD=python"
if defined PY_CMD goto :python_found

py -3 --version >nul 2>nul
if not errorlevel 1 set "PY_CMD=py -3"
if defined PY_CMD goto :python_found

if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if defined PY_CMD goto :python_found

if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if defined PY_CMD goto :python_found

if exist "%ProgramFiles%\Python311\python.exe" set "PY_CMD=%ProgramFiles%\Python311\python.exe"
if defined PY_CMD goto :python_found

goto :err_no_python

:python_found
echo [CHECK] Using Python: %PY_CMD%
if "%PY_CMD%"=="py -3" (
    py -3 --version
) else (
    "%PY_CMD%" --version
)

rem 2. Check FFmpeg and FFprobe availability
ffmpeg -version >nul 2>nul
if errorlevel 1 goto :err_no_ffmpeg

ffprobe -version >nul 2>nul
if errorlevel 1 goto :err_no_ffprobe

echo [CHECK] FFmpeg and FFprobe detected in PATH.

rem 3. Create .venv if missing
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto :venv_ready

echo [SETUP] Creating virtual environment in .venv ...
if "%PY_CMD%"=="py -3" (
    py -3 -m venv .venv
) else (
    "%PY_CMD%" -m venv .venv
)
if errorlevel 1 goto :err_venv

:venv_ready
rem 4. Verify dependencies and install only if missing
"%VENV_PY%" -c "import fastapi, uvicorn, websockets, google.genai, yt_dlp, PIL, imagehash, faster_whisper, edge_tts, kokoro_onnx, soundfile, numpy, pydantic, aiofiles, dotenv" >nul 2>nul
if not errorlevel 1 (
    echo [CHECK] All Python dependencies are already installed in .venv.
    goto :deps_ready
)

echo [SETUP] Installing dependencies from requirements.txt ...
"%VENV_PY%" -m pip install --upgrade pip >nul 2>nul
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :err_pip

:deps_ready
rem 5. Ensure .env exists
if not exist ".env" (
    if exist ".env.example" (
        echo [SETUP] Creating .env from .env.example ...
        copy /Y ".env.example" ".env" >nul
        echo [WARN]  Please edit .env and set your GEMINI_API_KEY before starting a batch.
    )
)

rem 6. Launch browser after short delay, then start Uvicorn bound to 0.0.0.0:8765 for Android LAN access
echo.
echo [LAUNCH] Starting AvianAutoStudio Control Center:
echo          PC Browser     : http://127.0.0.1:8765
"%VENV_PY%" -c "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.connect(('8.8.8.8',80)); ip=s.getsockname()[0]; s.close(); print('         Android Browser: http://' + ip + ':8765')" 2>nul
echo          Note: Allow Python through Windows Firewall if prompted so Android on the same Wi-Fi/Hotspot can connect.
echo          Press CTRL+C in this window to stop the server cleanly.
echo.
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8765"

"%VENV_PY%" -m uvicorn app.main:app --host 0.0.0.0 --port 8765
set "EXIT_CODE=%ERRORLEVEL%"

echo.
echo [STOP] AvianAutoStudio server exited with code %EXIT_CODE%.
pause
exit /b %EXIT_CODE%

:prepend_path
set "PATH=%~1;%PATH%"
goto :eof

:err_no_python
echo [ERROR] Python 3.10+ was not found on this PC.
echo         Run install_prerequisites.bat to install Python 3.11 and FFmpeg automatically,
echo         or download Python 3.11 from https://www.python.org/downloads/
pause
exit /b 1

:err_no_ffmpeg
echo [ERROR] ffmpeg.exe was not found in Windows PATH.
echo         Run install_prerequisites.bat or: winget install --source winget --id Gyan.FFmpeg
pause
exit /b 1

:err_no_ffprobe
echo [ERROR] ffprobe.exe was not found in Windows PATH.
echo         Ensure the full FFmpeg bin folder containing ffmpeg.exe and ffprobe.exe is in PATH.
pause
exit /b 1

:err_venv
echo [ERROR] Failed to create Python virtual environment in .venv.
pause
exit /b 1

:err_pip
echo [ERROR] Dependency installation from requirements.txt failed. Review the output above.
pause
exit /b 1
