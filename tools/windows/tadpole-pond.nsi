Unicode true
!include "MUI2.nsh"
!include "LogicLib.nsh"
!include "x64.nsh"
!define REGKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\TadpolePond"
Name "Tadpole Pond"
OutFile "${OUTPUT}"
InstallDir "$LOCALAPPDATA\Programs\Tadpole Pond"
RequestExecutionLevel user
ManifestDPIAware true
SetCompressor /SOLID lzma
BrandingText "Tadpole Pond · Swim & Feed"
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

!macro CheckClosed path
  IfFileExists "$INSTDIR\${path}" 0 +6
    ClearErrors
    FileOpen $0 "$INSTDIR\${path}" a
    IfErrors locked
    FileClose $0
    ClearErrors
!macroend

!macro Init prefix
Function ${prefix}.onInit
  SetShellVarContext current
  SetRegView 64
  ${IfNot} ${RunningX64}
    MessageBox MB_OK "Tadpole Pond needs 64-bit Windows." /SD IDOK
    Abort
  ${EndIf}
  !insertmacro CheckClosed "TadpolePond.exe"
  !insertmacro CheckClosed "food_learner\food_live_train.exe"
  Return
  locked:
    MessageBox MB_OK "Close Tadpole Pond and wait for learning to stop before continuing." /SD IDOK
    Abort
FunctionEnd
!macroend
!insertmacro Init ""
!insertmacro Init "un"

; Use the same file list in both directions. Never traverse the user's data.
!macro Item action folder name
  !if "${action}" == "install"
    SetOutPath "$INSTDIR\${folder}"
    File "${PAYLOAD}\${folder}\${name}"
  !else
    Delete "$INSTDIR\${folder}\${name}"
  !endif
!macroend
!macro Contents action
  !insertmacro Item ${action} "." "TadpolePond.exe"
  !insertmacro Item ${action} "." "TadpolePond.pck"
  !insertmacro Item ${action} "." "flexible_tail_live.dll"
  !insertmacro Item ${action} "food_learner" "food_live_train.exe"
  !insertmacro Item ${action} "food_learner" "starts-72.bin"
  !insertmacro Item ${action} "food_learner" "starts-75.bin"
  !insertmacro Item ${action} "food_learner" "base-state.bin"
  !insertmacro Item ${action} "food_learner" "danger-base.bin"
  !insertmacro Item ${action} "live_data" "exploration-deployment.json"
  !insertmacro Item ${action} "live_data" "chooser.bin"
  !insertmacro Item ${action} "live_data" "motor.bin"
  !insertmacro Item ${action} "live_data" "fitted-gait.bin"
  !insertmacro Item ${action} "live_data" "straight-evaluation-starts.bin"
  !insertmacro Item ${action} "." "THIRD-PARTY-NOTICES.txt"
!macroend

Section "Install"
  !insertmacro Contents install
  SetOutPath "$INSTDIR"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  ; A silent /D= staging install must never replace the real user registration.
  StrCmp "$INSTDIR" "$LOCALAPPDATA\Programs\Tadpole Pond" 0 done
  CreateShortcut "$SMPROGRAMS\Tadpole Pond.lnk" "$INSTDIR\TadpolePond.exe"
  WriteRegStr HKCU "${REGKEY}" "DisplayName" "Tadpole Pond"
  WriteRegStr HKCU "${REGKEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${REGKEY}" "Publisher" "CudaRL"
  WriteRegStr HKCU "${REGKEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${REGKEY}" "DisplayIcon" "$INSTDIR\TadpolePond.exe"
  WriteRegStr HKCU "${REGKEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegStr HKCU "${REGKEY}" "QuietUninstallString" '"$INSTDIR\Uninstall.exe" /S'
  WriteRegDWORD HKCU "${REGKEY}" "NoModify" 1
  WriteRegDWORD HKCU "${REGKEY}" "NoRepair" 1
  done:
SectionEnd

Section "Uninstall"
  !insertmacro Contents remove
  StrCmp "$INSTDIR" "$LOCALAPPDATA\Programs\Tadpole Pond" 0 files_only
  Delete "$SMPROGRAMS\Tadpole Pond.lnk"
  DeleteRegKey HKCU "${REGKEY}"
  files_only:
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR\live_data"
  RMDir "$INSTDIR\food_learner"
  RMDir "$INSTDIR"
SectionEnd
