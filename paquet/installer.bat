@echo off
chcp 65001 >nul
title Installation d'Ultimate tracking
cd /d "%~dp0"
set "DEST=%LOCALAPPDATA%\UltimateTracking"
set "PY=%DEST%\python\python.exe"
echo.
echo   Installation d'Ultimate tracking
echo   ================================
echo.
if not exist "%~dp0python\python.exe" (
  echo   Il faut d'abord décompresser le fichier ZIP :
  echo   clic droit sur le ZIP, « Extraire tout », puis relancer ce fichier.
  echo.
  pause
  exit /b
)

rem Si le logiciel tourne encore, on l'arrête (sinon Windows bloque la copie de ses fichiers)
powershell -NoProfile -Command "Get-Process python,pythonw -ErrorAction SilentlyContinue | Where-Object { $_.Path -like ($env:DEST + '*') } | Stop-Process -Force" >nul 2>nul

echo   1/4  Copie des fichiers...
rem Python ne change pas d'une version à l'autre : copié seulement la première fois
if not exist "%PY%" (
  robocopy "%~dp0python" "%DEST%\python" /E /R:2 /W:2 /NFL /NDL /NJH /NJS /NP >nul
  if errorlevel 8 goto copie
)
robocopy "%~dp0programme" "%DEST%\programme" /MIR /XD __pycache__ /R:2 /W:2 /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto copie
copy /y "%~dp0programme\Ultimate tracking.bat" "%DEST%\Ultimate tracking.bat" >nul || goto erreur

rem Les outils de calcul ne sont réinstallés que si la liste a changé
fc /b "%DEST%\programme\requirements.txt" "%DEST%\python\installe.txt" >nul 2>nul
if errorlevel 1 (
  echo   2/4  Outils de calcul : 10 à 20 minutes la première fois, ne ferme pas la fenêtre...
  "%PY%" -m ensurepip --upgrade >nul || goto erreur
  "%PY%" -m pip install --no-warn-script-location --disable-pip-version-check -q --upgrade pip || goto erreur
  "%PY%" -m pip install --no-warn-script-location --disable-pip-version-check torch torchvision --index-url https://download.pytorch.org/whl/cu128 || goto erreur
  "%PY%" -m pip install --no-warn-script-location --disable-pip-version-check -r "%DEST%\programme\requirements.txt" || goto erreur
  copy /y "%DEST%\programme\requirements.txt" "%DEST%\python\installe.txt" >nul
) else (
  echo   2/4  Outils de calcul déjà installés.
)

echo   3/4  Icône sur le bureau...
powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\Ultimate tracking.lnk');$s.TargetPath=$env:DEST+'\Ultimate tracking.bat';$s.WorkingDirectory=$env:DEST;$s.IconLocation=$env:SystemRoot+'\System32\shell32.dll,115';$s.Save()"

echo   4/4  Lancement...
echo.
echo   C'est installé ! La prochaine fois, double-clique sur l'icône
echo   « Ultimate tracking » de ton bureau.
echo.
start "" "%DEST%\Ultimate tracking.bat"
timeout /t 8 >nul
exit /b

:copie
echo.
echo   Impossible de copier les fichiers : ferme le logiciel Ultimate tracking
echo   (sa fenêtre noire), puis relance ce fichier.
echo.
pause
exit /b

:erreur
echo.
echo   L'installation a échoué. Fais une photo de cette fenêtre et envoie-la à Claude.
echo.
pause
