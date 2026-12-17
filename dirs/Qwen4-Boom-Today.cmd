@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "E:\qwen4-boom-assistant\local-vram6-20261213\integration-pacer-v1"
echo Qwen4-Boom TODAY - local diagnostic chat
python boom_chat_today.py
echo.
echo Session closed. If an error appeared, copy it to ChatGPT.
pause
