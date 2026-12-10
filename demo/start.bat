@echo off
chcp 65001 >nul
cd /d "%~dp0"
title ixerazone — ИИ-репетитор (не закрывайте это окно)
if not exist "model.gguf" (
  echo Нет файла model.gguf в этой папке. Скачайте его из релиза v1 репозитория.
  pause
  exit /b 1
)
if not exist "llama\llama-server.exe" (
  echo Нет llama\llama-server.exe. Распакуйте llama.cpp для Windows в папку llama.
  pause
  exit /b 1
)
echo Запускаю модель... Через несколько секунд откроется браузер.
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8080/"
llama\llama-server.exe -m model.gguf --host 127.0.0.1 --port 8080 -t 4 -c 4096 --path web
pause
