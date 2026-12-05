@echo off
chcp 65001 >nul
cd /d %~dp0
echo 正在启动中文语音逐字质检，首次启动需加载模型，请稍候...
start "" http://127.0.0.1:7860
.venv\Scripts\python.exe app.py
pause
