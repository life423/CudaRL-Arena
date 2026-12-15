@echo off
setlocal
set "engine=%USERPROFILE%\Godot\Godot.exe"
if exist "%engine%" goto launch
where godot.exe >nul 2>&1 || (echo Open the registered Tadpole Pond project and press Explore pond. & pause & exit /b 1)
set "engine=godot.exe"
:launch
start "" "%engine%" --path "%~dp0..\..\flexible-tail-preview" --script "%~dp0watch-pond.gd"

