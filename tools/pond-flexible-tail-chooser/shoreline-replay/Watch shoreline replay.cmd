@echo off
setlocal
set "engine=%USERPROFILE%\Godot\Godot.exe"
if exist "%engine%" goto launch
where godot.exe >nul 2>&1 || (echo Open project.godot with Godot 4.4 or later. & pause & exit /b 1)
set "engine=godot.exe"
:launch
start "" "%engine%" --path "%~dp0."

