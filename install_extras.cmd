@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem 選用：Qwen3-TTS 1.7B 與聯發科 BreezyVoice。請先跑過 install.cmd。
echo [1/4] 下載 Qwen3-TTS 1.7B（約 4.5 GB）...
".venv\Scripts\python.exe" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-TTS-12Hz-1.7B-Base', local_dir='models/Qwen3-TTS-12Hz-1.7B-Base')" || goto :fail
echo [2/4] 取得 BreezyVoice 原始碼...
if not exist engines\BreezyVoice (
  git clone https://github.com/mtkresearch/BreezyVoice.git engines\BreezyVoice || goto :fail
  git -C engines\BreezyVoice checkout d592c9d3e8927a0f53f68616387060dcd32a05ea
)
echo [3/4] 建立 BreezyVoice 專用的 Python 3.10 環境...
uv venv --python 3.10 engines\breezy-venv || goto :fail
uv pip install --python engines\breezy-venv\Scripts\python.exe --index-strategy unsafe-best-match -r requirements-breezy.txt || goto :fail
echo [4/4] 下載 BreezyVoice 模型（約 2.2 GB；注音模型會在第一次生成時自動下載）...
".venv\Scripts\python.exe" -c "from huggingface_hub import snapshot_download; snapshot_download('MediaTek-Research/BreezyVoice', local_dir='models/BreezyVoice')" || goto :fail
echo 完成。重新啟動工具後，模型選單會多出這兩個選項。
pause
exit /b 0
:fail
echo 安裝失敗，請看上面的錯誤訊息。
pause
exit /b 1
