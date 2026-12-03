"""本機模型：Demucs 人聲分離、faster-whisper 辨識、Qwen3-TTS 音色複製。"""
import gc
import os
import json
import random
import re
import subprocess
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get('LINEFIX_MODELS', str(ROOT / 'models')))
QWEN_ID = os.environ.get('LINEFIX_QWEN', 'Qwen/Qwen3-TTS-12Hz-0.6B-Base')
WHISPER_ID = os.environ.get('LINEFIX_WHISPER', 'Systran/faster-whisper-large-v3')
QWEN_DIR = MODELS / QWEN_ID.split('/')[-1]
WHISPER_DIR = MODELS / WHISPER_ID.split('/')[-1]
QWEN_FILES = ('config.json', 'generation_config.json', 'merges.txt', 'model.safetensors',
              'preprocessor_config.json', 'tokenizer_config.json', 'vocab.json',
              'speech_tokenizer/config.json', 'speech_tokenizer/configuration.json',
              'speech_tokenizer/model.safetensors', 'speech_tokenizer/preprocessor_config.json')
WHISPER_FILES = ('model.bin', 'config.json', 'tokenizer.json')
QWEN_MODELS = {'0.6B': MODELS / 'Qwen3-TTS-12Hz-0.6B-Base', '1.7B': MODELS / 'Qwen3-TTS-12Hz-1.7B-Base'}


BREEZY_REPO = ROOT / 'engines' / 'BreezyVoice'
BREEZY_PY = ROOT / 'engines' / 'breezy-venv' / 'Scripts' / 'python.exe'
BREEZY_MODEL = MODELS / 'BreezyVoice'
ZHUYIN = re.compile(r'\[:[^\]]*\]')


def available_models():
    ok = lambda p: p.is_file() and p.stat().st_size > 0
    out = [k for k, d in QWEN_MODELS.items() if all(ok(d / f) for f in QWEN_FILES)]
    if ok(BREEZY_REPO / 'single_inference.py') and ok(BREEZY_PY) and ok(BREEZY_MODEL / 'llm.pt'):
        out.append('BreezyVoice')
    return out

os.environ['TORCH_HOME'] = str(MODELS / 'torch')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('DO_NOT_TRACK', '1')

import numpy as np  # noqa: E402
import torch  # noqa: E402

# ctranslate2（faster-whisper）在 Windows 需要 cuDNN／cuBLAS，借用 PyTorch 內附的 DLL。
_torch_lib = Path(torch.__file__).parent / 'lib'
if os.name == 'nt' and _torch_lib.is_dir():
    os.add_dll_directory(str(_torch_lib))
    os.environ['PATH'] = str(_torch_lib) + os.pathsep + os.environ.get('PATH', '')

from opencc import OpenCC  # noqa: E402

SR = 44100
GEN = dict(language='Chinese', non_streaming_mode=True, do_sample=True, temperature=.9,
           top_k=50, top_p=1., repetition_penalty=1.05, max_new_tokens=1024)


def readiness():
    ok = lambda p: p.is_file() and p.stat().st_size > 0
    return {'語音生成 (Qwen3-TTS)': bool(available_models()),
            '語音辨識 (Whisper)': all(ok(WHISPER_DIR / f) for f in WHISPER_FILES)}


class Engine:
    def __init__(self):
        want = os.environ.get('LINEFIX_DEVICE', 'auto')
        self.device = 'cuda' if (want in ('auto', 'cuda') and torch.cuda.is_available()) else 'cpu'
        self.asr = None
        self.asr_device = None
        self.tts = None
        self.tts_name = None
        self.sep = None
        self.lock = threading.Lock()
        self.t2s = OpenCC('t2s')
        self.s2t = OpenCC('s2tw')

    # ---------- 人聲分離 ----------
    def separate(self, x):
        """x: (n, 2) float32 @44.1k → vocals (n, 2)."""
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
        if self.sep is None:
            self.sep = get_model('htdemucs').eval()
        w = torch.from_numpy(np.ascontiguousarray(x.T))
        ref = w.mean(0)
        mean, std = ref.mean(), ref.std()
        if std < 1e-7:
            raise ValueError('影片音量太低，無法分離人聲。')
        try:
            with torch.inference_mode():
                stems = apply_model(self.sep, ((w - mean) / std)[None], device=self.device,
                                    shifts=0, split=True, overlap=.25, num_workers=0)[0].cpu() * std + mean
        finally:
            self.sep.to('cpu')
            self._free()
        return stems[self.sep.sources.index('vocals')].T.numpy().astype(np.float32)

    # ---------- 辨識 ----------
    def _load_asr(self):
        if self.asr is not None:
            return
        from faster_whisper import WhisperModel
        if self.device == 'cuda':
            try:
                self.asr = WhisperModel(str(WHISPER_DIR), device='cuda', compute_type='int8_float16',
                                        local_files_only=True)
                self.asr_device = 'cuda'
                return
            except Exception:
                self.asr = None
        self.asr = WhisperModel(str(WHISPER_DIR), device='cpu', compute_type='int8', cpu_threads=8,
                                local_files_only=True)
        self.asr_device = 'cpu'

    def _run_asr(self, mono16k, **kw):
        self._load_asr()
        try:
            segs, _ = self.asr.transcribe(mono16k, language='zh', beam_size=5,
                                          condition_on_previous_text=False,
                                          initial_prompt='以下是繁體中文的台詞。', **kw)
            return list(segs)
        except RuntimeError:
            if self.asr_device != 'cuda':
                raise
            # GPU 函式庫載入失敗時退回 CPU
            self.asr = None
            self.device_asr_failed = True
            from faster_whisper import WhisperModel
            self.asr = WhisperModel(str(WHISPER_DIR), device='cpu', compute_type='int8', cpu_threads=8,
                                    local_files_only=True)
            self.asr_device = 'cpu'
            segs, _ = self.asr.transcribe(mono16k, language='zh', beam_size=5,
                                          condition_on_previous_text=False,
                                          initial_prompt='以下是繁體中文的台詞。', **kw)
            return list(segs)

    def _tw(self, text):
        return self.s2t.convert(text).replace('臺', '台').replace(',', '，').replace('?', '？').replace('!', '！')

    @staticmethod
    def _to16k(mono, sr):
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(16000, sr)
        return resample_poly(mono, 16000 // g, sr // g).astype(np.float32)

    def transcribe_segments(self, mono, sr):
        """回傳 [{start,end,text}]，以句為單位。"""
        segs = self._run_asr(self._to16k(mono, sr), word_timestamps=True, vad_filter=True,
                             vad_parameters=dict(min_silence_duration_ms=300))
        out = []
        for s in segs:
            text = self._tw(s.text.strip())
            if not text:
                continue
            words = s.words or []
            a = words[0].start if words else s.start
            b = words[-1].end if words else s.end
            out.append({'start': float(a), 'end': float(b), 'text': text})
        return out

    def transcribe_text(self, mono, sr):
        segs = self._run_asr(self._to16k(mono, sr))
        return self._tw(''.join(s.text for s in segs).strip())

    # ---------- 語音生成 ----------
    def generate_many(self, reference, ref_text, target, seeds, model='0.6B'):
        """逐一產生 (wave, sr, seed)。"""
        if model == 'BreezyVoice':
            yield from self._breezy(reference, ref_text, target, seeds)
            return
        target, ref_text = ZHUYIN.sub('', target), ZHUYIN.sub('', ref_text)
        for seed in seeds:
            wave, sr = self.generate(reference, ref_text, target, seed, model)
            yield wave, sr, seed

    def _breezy(self, reference, ref_text, target, seeds):
        if 'BreezyVoice' not in available_models():
            raise ValueError('尚未安裝 BreezyVoice。')
        import soundfile as sf
        # 讓出顯示卡記憶體給另一個行程
        self.tts = None
        self.tts_name = None
        self._free()
        with tempfile.TemporaryDirectory(prefix='breezy_') as tmp:
            tmp = Path(tmp)
            sf.write(tmp / 'ref.wav', np.asarray(reference, dtype=np.float32), SR, subtype='PCM_16')
            outs = [{'seed': s, 'path': str(tmp / f'out_{k}.wav')} for k, s in enumerate(seeds)]
            (tmp / 'job.json').write_text(json.dumps({
                'model_dir': str(BREEZY_MODEL), 'g2pw_dir': str(MODELS / 'G2PWModel') + os.sep,
                'ref_wav': str(tmp / 'ref.wav'), 'ref_text': ref_text, 'text': target, 'outputs': outs},
                ensure_ascii=False), 'utf-8')
            env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
            env.pop('TORCH_HOME', None)
            proc = subprocess.Popen([str(BREEZY_PY), str(ROOT / 'app' / 'breezy_worker.py'), str(tmp / 'job.json'),
                                     str(BREEZY_REPO)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    env=env, text=True, encoding='utf-8', errors='replace')
            tail, k = [], 0
            for line in proc.stdout:
                tail = (tail + [line.rstrip()])[-25:]
                if line.startswith('DONE '):
                    wave, sr = sf.read(outs[k]['path'], dtype='float32')
                    yield wave.reshape(-1), sr, outs[k]['seed']
                    k += 1
            if proc.wait() != 0 or k < len(outs):
                raise RuntimeError('BreezyVoice 執行失敗：' + ' | '.join(tail[-6:]))

    def generate(self, reference, ref_text, target, seed, model='0.6B'):
        """reference: 單聲道 float32 @44.1k。回傳 (wave, sr)。"""
        if model not in available_models():
            raise ValueError(f'尚未下載 Qwen3-TTS {model} 模型。')
        if self.tts_name != model:
            self.tts = None
            self._free()
            from qwen_tts import Qwen3TTSModel
            if self.device == 'cuda':
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                dev = 'cuda:0'
            else:
                dtype, dev = torch.float32, 'cpu'
            self.tts = Qwen3TTSModel.from_pretrained(str(QWEN_MODELS[model]), device_map=dev, dtype=dtype,
                                                     attn_implementation='eager', local_files_only=True)
            self.tts_name = model
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            waves, sr = self.tts.generate_voice_clone(
                text=self.t2s.convert(target),
                ref_audio=(np.asarray(reference, dtype=np.float32), SR),
                ref_text=self.t2s.convert(ref_text), x_vector_only_mode=False, **GEN)
        if not waves:
            raise ValueError('模型沒有產生聲音，請重試。')
        if len(waves[0]) / sr >= GEN['max_new_tokens'] / 12 - .5:
            raise ValueError('生成長度達到上限，可能沒說完；請縮短台詞再試。')
        return np.asarray(waves[0], dtype=np.float32).reshape(-1), sr

    def _free(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
