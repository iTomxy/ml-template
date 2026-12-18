@echo off

call :dfsCopy "%~dp0_config--nvim" "%LOCALAPPDATA%\nvim"
exit /b %errorlevel%


:dfsCopy
setlocal EnableExtensions DisableDelayedExpansion
set "src=%~f1"
set "dst=%~f2"

if not exist "%dst%\." mkdir "%dst%" 2>nul
if not exist "%dst%\." (
    >&2 echo Could not create destination directory: "%dst%"
    endlocal
    exit /b 1
)

@REM Copy files in this directory, then recurse into each child directory.
for /f "delims=" %%F in ('dir /b /a-d "%src%" 2^>nul') do (
    copy /y /b "%src%\%%F" "%dst%\%%F" >nul
)

@REM Recurse into each child directory.
for /d %%D in ("%src%\*") do (
    if exist "%%~fD\." (
        call :dfsCopy "%%~fD" "%dst%\%%~nxD"
    )
)
endlocal
exit /b 0
