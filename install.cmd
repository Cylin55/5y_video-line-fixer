@echo off
chcp 65001 >nul
cd /d "%~dp0"
where uv >nul 2>nul || (echo 請先安裝 uv： https://docs.astral.sh/uv/ & pause & exit /b 1)
where ffmpeg >nul 2>nul || (echo 請先安裝 ffmpeg 並加入 PATH。 & pause & exit /b 1)
echo [1/3] 建立 Python 3.12 環境...
uv venv --python 3.12 .venv || goto :fail
echo [2/3] 安裝套件（約 6 GB）...
uv pip install --python .venv\Scripts\python.exe --index-strategy unsafe-best-match -r requirements.txt || goto :fail
echo [3/3] 下載模型（Qwen3-TTS 0.6B、Whisper large-v3、Demucs，約 6 GB）...
".venv\Scripts\python.exe" app\download_models.py || goto :fail
echo 安裝完成，執行 start.cmd 啟動。
pause
exit /b 0
:fail
echo 安裝失敗，請看上面的錯誤訊息。
pause
exit /b 1
