@echo off
setlocal EnableExtensions EnableDelayedExpansion

title AvianAutoStudio // Install Python 3.11 ^& FFmpeg + Run Tests
cd /d "%~dp0"

echo ============================================================================
echo   AVIAN AUTO STUDIO // ONE-CLICK WINDOWS PREREQUISITE INSTALLER
echo   Installs: Python 3.11 (recommended for Kokoro-ONNX ^& Faster-Whisper)
echo             Gyan.FFmpeg (ffmpeg.exe ^& ffprobe.exe)
echo             DenoLand.Deno (JS runtime for yt-dlp 1080p/4K YouTube formats)
echo             Microsoft.VCRedist.2015+.x64 (C++ DLLs for Kokoro-ONNX ^& Whisper)
echo ============================================================================
echo.

:: Prepend standard Windows Python & WinGet install paths to current session PATH
set "PATH=%LOCALAPPDATA%\Programs\Python\Python311;%LOCALAPPDATA%\Programs\Python\Python311\Scripts;%LOCALAPPDATA%\Programs\Python\Python312;%LOCALAPPDATA%\Programs\Python\Python312\Scripts;%ProgramFiles%\Python311;%ProgramFiles%\Python311\Scripts;%USERPROFILE%\.deno\bin;%ProgramFiles%\nodejs;%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"

:: 1. Check / Install Python 3.11 using --source winget (avoids msstore certificate error)
set "HAS_PY=0"
python --version >nul 2>nul
if !ERRORLEVEL! EQU 0 set "HAS_PY=1"
if "!HAS_PY!"=="0" (
    py -3 --version >nul 2>nul
    if !ERRORLEVEL! EQU 0 set "HAS_PY=1"
)

if "!HAS_PY!"=="0" (
    echo [STEP 1/2] Python not detected. Installing Python 3.11 via winget ^(--source winget^)...
    where winget >nul 2>nul
    if !ERRORLEVEL! NEQ 0 (
        echo [ERROR] winget was not found on this Windows installation.
        echo         Download Python 3.11 manually: https://www.python.org/downloads/release/python-3119/
        echo         Check "Add python.exe to PATH" during installation.
        pause
        exit /b 1
    )
    winget install --source winget --id Python.Python.3.11 --exact --accept-package-agreements --accept-source-agreements
    if !ERRORLEVEL! NEQ 0 (
        echo [WARN] winget returned exit code !ERRORLEVEL!. Verifying Python install paths...
    )
    :: Refresh session PATH to pick up newly installed Python 3.11 immediately
    set "PATH=%LOCALAPPDATA%\Programs\Python\Python311;%LOCALAPPDATA%\Programs\Python\Python311\Scripts;%ProgramFiles%\Python311;%ProgramFiles%\Python311\Scripts;C:\Python311;C:\Python311\Scripts;%PATH%"
) else (
    echo [STEP 1/2] Python is already installed:
    python --version 2>nul || py -3 --version 2>nul
)

:: 2. Check / Install FFmpeg (Gyan.FFmpeg) using --source winget
echo.
set "HAS_FFMPEG=0"
ffmpeg -version >nul 2>nul
if !ERRORLEVEL! EQU 0 (
    ffprobe -version >nul 2>nul
    if !ERRORLEVEL! EQU 0 set "HAS_FFMPEG=1"
)

if "!HAS_FFMPEG!"=="0" (
    echo [STEP 2/2] FFmpeg/FFprobe not detected. Installing Gyan.FFmpeg via winget ^(--source winget^)...
    where winget >nul 2>nul
    if !ERRORLEVEL! EQU 0 (
        winget install --source winget --id Gyan.FFmpeg --exact --accept-package-agreements --accept-source-agreements
        set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
        for /d %%P in ("%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*") do (
            for /d %%B in ("%%P\ffmpeg*") do (
                if exist "%%B\bin\ffmpeg.exe" set "PATH=%%B\bin;!PATH!"
            )
        )
    ) else (
        echo [WARN] winget not available. Install FFmpeg manually from https://www.gyan.dev/ffmpeg/builds/
    )
) else (
    echo [STEP 2/2] FFmpeg and FFprobe are already installed.
)

echo.
set "HAS_JS=0"
deno --version >nul 2>nul
if !ERRORLEVEL! EQU 0 set "HAS_JS=1"
if "!HAS_JS!"=="0" (
    node --version >nul 2>nul
    if !ERRORLEVEL! EQU 0 set "HAS_JS=1"
)

if "!HAS_JS!"=="0" (
    echo [STEP 3/3] Deno/Node JS runtime not detected. Installing Deno via winget ^(--source winget^)...
    where winget >nul 2>nul
    if !ERRORLEVEL! EQU 0 (
        winget install --source winget --id DenoLand.Deno --exact --accept-package-agreements --accept-source-agreements
        set "PATH=%USERPROFILE%\.deno\bin;%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
    ) else (
        echo [WARN] winget not available. Install Deno or Node.js so yt-dlp unlocks 1080p/4K YouTube streams.
    )
) else (
    echo [STEP 3/3] JavaScript runtime ^(Deno/Node^) is already installed.
)

echo.
if not exist "%SystemRoot%\System32\vcruntime140_1.dll" (
    echo [STEP 4/4] Microsoft VC++ 2015-2022 Redistributable ^(x64^) missing. Installing via winget ^(--source winget^)...
    where winget >nul 2>nul
    if !ERRORLEVEL! EQU 0 (
        winget install --source winget --id Microsoft.VCRedist.2015+.x64 --exact --accept-package-agreements --accept-source-agreements
    ) else (
        echo [WARN] winget not available. Install VC++ Redistributable x64 from https://aka.ms/vs/17/release/vc_redist.x64.exe
    )
) else (
    echo [STEP 4/4] Microsoft VC++ 2015-2022 Redistributable ^(x64^) is already installed.
)

echo.
echo [DONE] Prerequisites step finished. Launching run_tests.bat now...
echo.
call "%~dp0run_tests.bat"
exit /b !ERRORLEVEL!
