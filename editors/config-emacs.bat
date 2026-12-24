@echo off

for %%F in (.emacs .emacs.el .emacs.elc _emacs _emacs.el _emacs.elc) do (
    if exist "%APPDATA%\%%F" echo Emacs will load "%APPDATA%\%%F" instead of .emacs.d\init.el. 1>&2
)

xcopy "%~dp0_emacs_d\*" "%APPDATA%\.emacs.d" /E /I /H /Y >nul
