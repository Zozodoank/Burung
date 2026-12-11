@echo off
setlocal EnableExtensions EnableDelayedExpansion

title AvianAutoStudio // Install ^& Verification Runner
cd /d "%~dp0"

echo ============================================================================
echo   AVIAN AUTO STUDIO // DEPENDENCY INSTALLER ^& TEST SUITE RUNNER
echo ============================================================================
echo.

:: Include standard Windows Python, Deno/Node JS runtimes, and WinGet FFmpeg locations in session PATH
set "PATH=%LOCALAPPDATA%\Programs\Python\Python311;%LOCALAPPDATA%\Programs\Python\Python311\Scripts;%LOCALAPPDATA%\Programs\Python\Python312;%LOCALAPPDATA%\Programs\Python\Python312\Scripts;%ProgramFiles%\Python311;%ProgramFiles%\Python311\Scripts;%ProgramFiles%\Python312;%ProgramFiles%\Python312\Scripts;C:\Python311;C:\Python311\Scripts;%USERPROFILE%\.deno\bin;%ProgramFiles%\nodejs;%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
for /d %%P in ("%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*") do (
    for /d %%B in ("%%P\ffmpeg*") do (
        if exist "%%B\bin\ffmpeg.exe" set "PATH=%%B\bin;!PATH!"
    )
)

set "PY_CMD="
python --version >nul 2>nul
if !ERRORLEVEL! EQU 0 (
    set "PY_CMD=python"
) else (
    py -3 --version >nul 2>nul
    if !ERRORLEVEL! EQU 0 (
        set "PY_CMD=py -3"
    ) else if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
        set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    ) else if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
        set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    ) else if exist "%ProgramFiles%\Python311\python.exe" (
        set "PY_CMD=%ProgramFiles%\Python311\python.exe"
    )
)

if "!PY_CMD!"=="" (
    echo [ERROR] Python 3.10+ not found on this PC.
    echo         Please double-click install_prerequisites.bat first to install Python 3.11 ^& FFmpeg!
    pause
    exit /b 1
)

echo [CHECK] Using Python: !PY_CMD!
if "!PY_CMD!"=="py -3" (
    py -3 --version
) else (
    "!PY_CMD!" --version
)

if not exist ".venv\Scripts\python.exe" (
    echo [SETUP] Creating virtual environment in .venv ...
    if "!PY_CMD!"=="py -3" (
        py -3 -m venv .venv
    ) else (
        "!PY_CMD!" -m venv .venv
    )
    if !ERRORLEVEL! NEQ 0 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"

echo.
echo [1/3] Installing requirements.txt ...
"%VENV_PY%" -m pip install --upgrade pip
"%VENV_PY%" -m pip install -r requirements.txt
if !ERRORLEVEL! NEQ 0 (
    echo [ERROR] pip install failed.
    pause
    exit /b 1
)

echo.
echo [2/3] Running verify_studio.py (py_compile + SQLite + 160 species + FastAPI boot) ...
"%VENV_PY%" verify_studio.py
if !ERRORLEVEL! NEQ 0 (
    echo [ERROR] verify_studio.py failed.
    pause
    exit /b 1
)

echo.
echo [3/3] Running pytest suite (tests/test_studio.py) ...
"%VENV_PY%" -m pytest -v tests/test_studio.py
set "TEST_EXIT=!ERRORLEVEL!"

echo.
if !TEST_EXIT! EQU 0 (
    echo [PASS] ALL INSTALLATIONS, VERIFICATIONS, AND TESTS PASSED!
) else (
    echo [FAIL] Pytest exited with code !TEST_EXIT!.
)
pause
exit /b !TEST_EXIT!
