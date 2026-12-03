"""下載模型到本機 models 資料夾（可中斷後重跑）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from huggingface_hub import snapshot_download  # noqa: E402
from app.engine import QWEN_ID, QWEN_DIR, QWEN_FILES, WHISPER_ID, WHISPER_DIR, readiness  # noqa: E402


def main():
    print('下載 Qwen3-TTS…', flush=True)
    snapshot_download(QWEN_ID, local_dir=QWEN_DIR, allow_patterns=[*QWEN_FILES, 'README.md', 'LICENSE*'])
    print('下載 Whisper 辨識模型…', flush=True)
    snapshot_download(WHISPER_ID, local_dir=WHISPER_DIR,
                      allow_patterns=['model.bin', 'config.json', 'tokenizer.json', 'vocabulary.*',
                                      'preprocessor_config.json'])
    print('下載 Demucs 人聲分離模型…', flush=True)
    from demucs.pretrained import get_model
    get_model('htdemucs')
    state = readiness()
    print(state, flush=True)
    if not all(state.values()):
        raise SystemExit('模型不完整，請重新執行。')
    print('模型準備完成。', flush=True)


if __name__ == '__main__':
    main()
