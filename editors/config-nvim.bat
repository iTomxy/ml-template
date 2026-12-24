@echo off

xcopy "%~dp0_config--nvim\*" "%LOCALAPPDATA%\nvim" /E /I /H /Y >nul
