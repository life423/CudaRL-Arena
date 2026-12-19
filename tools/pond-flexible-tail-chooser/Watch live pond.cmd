@echo off
setlocal
set "engine=%USERPROFILE%\Godot\Godot.exe"
if exist "%engine%" goto launch
where godot.exe >nul 2>&1 || (echo Select Tadpole Pond in Godot Project Manager and click Run. & pause & exit /b 1)
set "engine=godot.exe"
:launch
start "" "%engine%" --path "%~dp0..\..\flexible-tail-preview"

