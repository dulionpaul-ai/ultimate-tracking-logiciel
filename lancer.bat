@echo off
chcp 65001 >nul
title Ultimate tracking
cd /d "%~dp0"
set ENV=%LOCALAPPDATA%\UltimateTracking\env

rem --- 1. Python est-il installé ? ---
where py >nul 2>nul
if errorlevel 1 (
  echo.
  echo  Python n'est pas installé.
  echo  Installe-le depuis https://www.python.org/downloads/ ^(version 3.12^),
  echo  puis relance ce fichier.
  echo.
  start https://www.python.org/downloads/
  pause
  exit /b
)

rem --- 2. Première fois : installation (10 à 20 minutes, une seule fois) ---
if not exist "%ENV%\installe.txt" (
  echo  Première utilisation : installation des outils, ça prend 10 à 20 minutes...
  rem Python 3.12 de préférence (celui que PyTorch connaît le mieux)
  py -3.12 -c "1" >nul 2>nul && (py -3.12 -m venv "%ENV%" || goto erreur) || (py -3 -m venv "%ENV%" || goto erreur)
  "%ENV%\Scripts\python" -m pip install --upgrade pip || goto erreur
  rem PyTorch avec prise en charge des cartes graphiques NVIDIA
  "%ENV%\Scripts\python" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 || goto erreur
  "%ENV%\Scripts\python" -m pip install -r requirements.txt || goto erreur
  echo ok> "%ENV%\installe.txt"
)

rem --- 3. Lancement ---
"%ENV%\Scripts\python" -X utf8 -m ultitrack
pause
exit /b

:erreur
echo.
echo  L'installation a échoué. Fais une photo de cette fenêtre et envoie-la à Claude.
pause
