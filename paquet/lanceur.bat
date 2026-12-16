@echo off
chcp 65001 >nul
title Ultimate tracking
cd /d "%~dp0programme"
set "UT_BOUCLE=1"
set "UT_ARGS="
echo.
echo   Ultimate tracking démarre, le navigateur va s'ouvrir.
echo   Laisse cette fenêtre ouverte ; ferme-la pour quitter le logiciel.
echo.
:debut
"%~dp0python\python.exe" -X utf8 -m ultitrack %UT_ARGS%
if %errorlevel%==42 (
  echo.
  echo   Mise à jour installée : redémarrage...
  set "UT_ARGS=--sans-navigateur --relance"
  goto debut
)
echo.
echo   Le logiciel s'est arrêté. Si c'est une erreur, fais une photo de cette fenêtre pour Claude.
pause
