"""台詞修正工具：本機網頁服務。"""
import json
import logging
import queue
import re
import secrets
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data' / 'projects'
OUT = ROOT / '輸出'
STATIC = Path(__file__).resolve().parent / 'static'
DATA.mkdir(parents=True, exist_ok=True)
OUT.mkdir(exist_ok=True)

SR = 44100
MAX_SECONDS = 20 * 60
VIDEO_EXT = {'.mp4', '.mov', '.mkv', '.webm', '.m4v', '.avi'}
log = logging.getLogger('linefix')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

JOBS = {}
Q = queue.Queue()
LOCK = threading.RLock()
_ENGINE = None


def engine():
    global _ENGINE
    if _ENGINE is None:
        from .engine import Engine
        _ENGINE = Engine()
    return _ENGINE


# ---------------- 小工具 ----------------
def run(cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode('utf-8', 'replace')[-800:])
    return r.stdout


def new_id():
    return uuid.uuid4().hex[:12]


def pdir(pid):
    if not re.fullmatch(r'[0-9a-f]{12}', pid):
        raise HTTPException(404, '找不到專案。')
    d = DATA / pid
    if not (d / 'project.json').is_file():
        raise HTTPException(404, '找不到專案。')
    return d


def load(pid):
    with LOCK:
        return json.loads((pdir(pid) / 'project.json').read_text('utf-8'))


def save(p):
    with LOCK:
        f = DATA / p['id'] / 'project.json'
        tmp = f.with_suffix('.tmp')
        tmp.write_text(json.dumps(p, ensure_ascii=False, indent=1), 'utf-8')
        tmp.replace(f)


def read_wav(path):
    return sf.read(path, dtype='float32', always_2d=True)[0]


def rms(y):
    return float(np.sqrt(np.mean(np.square(y)))) if len(y) else 0.


def probe(path):
    info = json.loads(run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', path]))
    v = next((s for s in info['streams'] if s['codec_type'] == 'video'), None)
    a = next((s for s in info['streams'] if s['codec_type'] == 'audio'), None)
    return info, v, a


# ---------------- 音訊處理 ----------------
def trim_generated(y, sr):
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if not len(y) or not np.isfinite(y).all():
        raise ValueError('生成結果無效，請重試。')
    win = max(1, round(.015 * sr))
    energy = np.sqrt(np.convolve(y * y, np.ones(win) / win, mode='same'))
    active = np.flatnonzero(energy > max(.0004, float(energy.max()) * .025))
    if not len(active):
        raise ValueError('生成結果沒有聲音，請重試或換一句當音色參考。')
    y = y[max(0, active[0] - round(.02 * sr)):min(len(y), active[-1] + round(.06 * sr))].copy()
    fade = min(round(.008 * sr), len(y) // 4)
    if fade:
        y[:fade] *= np.linspace(0, 1, fade)
        y[-fade:] *= np.linspace(1, 0, fade)
    return y.astype(np.float32)


def atempo(y, tempo, workdir):
    """不變調的變速（tempo>1 變快）。"""
    a, b = workdir / 'tempo_in.wav', workdir / 'tempo_out.wav'
    sf.write(a, y, SR, subtype='FLOAT')
    run(['ffmpeg', '-v', 'error', '-y', '-i', a, '-filter:a', f'atempo={tempo:.5f}', '-c:a', 'pcm_f32le', b])
    out = read_wav(b).mean(axis=1)
    a.unlink(missing_ok=True)
    b.unlink(missing_ok=True)
    return out.astype(np.float32)


def render(p, d, extra=None):
    """原始音訊 + 已套用的修正 → (n,2) 混音。"""
    audio = read_wav(d / 'audio.wav')
    vocals = read_wav(d / 'vocals.wav')
    bg = audio - vocals
    voc = vocals.copy()
    edits = list(p['edits'])
    if extra:
        edits = [e for e in edits if not overlaps(e, extra)] + [extra]
    f = round(.012 * SR)
    for e in edits:
        voice = read_wav(d / 'cands' / e['cand_id'] / 'voice.wav').mean(axis=1)
        i = round(e['start'] * SR)
        j = min(len(voc), max(round(e['end'] * SR), i + len(voice)))
        voice = voice[:max(0, len(voc) - i)]
        for track in ([voc] if e.get('keep_bg', True) else [voc, bg]):
            a0 = max(0, i - f)
            track[a0:i] *= np.linspace(1, 0, i - a0)[:, None]
            track[i:j] = 0
            b1 = min(len(track), j + f)
            track[j:b1] *= np.linspace(0, 1, b1 - j)[:, None]
        voc[i:i + len(voice)] += voice[:, None]
    mix = voc + bg
    peak = float(np.max(np.abs(mix))) if len(mix) else 0
    if peak > .99:
        mix *= .99 / peak
    return mix


def overlaps(a, b):
    return a['start'] < b['slot_end'] - .01 and b['start'] < a['slot_end'] - .01


def mux(video, wav, dest, sample_rate=48000):
    run(['ffmpeg', '-v', 'error', '-y', '-i', video, '-i', wav, '-map', '0:v:0', '-map', '1:a:0',
         '-c:v', 'copy', '-c:a', 'aac', '-b:a', '256k', '-ar', sample_rate, '-movflags', '+faststart',
         '-shortest', dest])


def refresh_current(p, d):
    mix = render(p, d)
    sf.write(d / 'current.wav', mix, SR, subtype='PCM_24')
    mux(d / p['preview_video'], d / 'current.wav', d / 'current.mp4')
    p['rev'] = p.get('rev', 0) + 1


# ---------------- 工作佇列 ----------------
def submit(kind, **payload):
    jid = new_id()
    JOBS[jid] = {'id': jid, 'kind': kind, 'status': 'queued', 'stage': '排隊中', 'error': '', 'result': None}
    Q.put((jid, kind, payload))
    return JOBS[jid]


def worker():
    while True:
        jid, kind, payload = Q.get()
        job = JOBS[jid]
        job['status'] = 'running'
        t = time.time()
        try:
            job['result'] = {'import': job_import, 'generate': job_generate}[kind](job, **payload)
            job['status'] = 'done'
            job['stage'] = '完成'
        except ValueError as e:
            job.update(status='error', error=str(e))
        except Exception as e:  # noqa: BLE001
            log.exception('job failed')
            msg = str(e)
            if 'out of memory' in msg.lower():
                msg = '顯示卡記憶體不足，請先關閉其他佔用顯卡的程式（例如 ComfyUI）再試。'
            job.update(status='error', error='處理失敗：' + msg[-400:])
        job['seconds'] = round(time.time() - t, 1)


def job_import(job, pid):
    d = DATA / pid
    p = json.loads((d / 'project.json').read_text('utf-8'))
    src = d / p['source']
    job['stage'] = '讀取影片'
    info, v, a = probe(src)
    if not a:
        raise ValueError('這支影片沒有聲音軌。')
    dur = float(info['format'].get('duration') or 0)
    if dur <= 0 or dur > MAX_SECONDS:
        raise ValueError('影片長度需在 20 分鐘以內。')
    p.update(duration=dur, has_video=bool(v), audio_rate=int(a.get('sample_rate') or 48000),
             width=v and v.get('width'), height=v and v.get('height'))
    run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-map', '0:a:0', '-ac', '2', '-ar', SR,
         '-c:a', 'pcm_f32le', d / 'audio.wav'])
    audio = read_wav(d / 'audio.wav')
    p['duration'] = len(audio) / SR
    # 瀏覽器無法播放的編碼先轉一份預覽檔；輸出時仍使用原始畫面。
    p['preview_video'] = p['source']
    if v and (v.get('codec_name') != 'h264' or v.get('pix_fmt') not in ('yuv420p', 'yuvj420p')
              or src.suffix.lower() not in ('.mp4', '.mov', '.m4v')):
        job['stage'] = '建立預覽影片'
        run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-map', '0:v:0', '-an', '-c:v', 'libx264', '-preset',
             'veryfast', '-crf', '22', '-pix_fmt', 'yuv420p', '-vf', 'scale=-2:min(720\\,ih)', d / 'proxy.mp4'])
        p['preview_video'] = 'proxy.mp4'
    job['stage'] = '分離人聲與背景音'
    vocals = engine().separate(audio)
    sf.write(d / 'vocals.wav', vocals, SR, subtype='FLOAT')
    job['stage'] = '辨識台詞'
    segs = engine().transcribe_segments(vocals.mean(axis=1), SR)
    out = []
    for k, g in enumerate(segs):
        a = max(0, g['start'] - .03, segs[k - 1]['end'] if k else 0)
        b = min(p['duration'], g['end'] + .2, segs[k + 1]['start'] - .02 if k + 1 < len(segs) else p['duration'])
        if b - a < .1:
            a, b = g['start'], g['end']
        out.append({'id': new_id(), 'start': round(a, 3), 'end': round(b, 3), 'text': g['text'], 'fixed': ''})
    p['segments'] = out
    mono = vocals.mean(axis=1)
    n = max(1, int(p['duration'] * 100))
    p['peaks'] = [round(float(np.max(np.abs(b))) if len(b) else 0, 3) for b in np.array_split(mono, n)]
    p['edits'] = []
    job['stage'] = '準備預覽'
    refresh_current(p, d)
    p['ready'] = True
    save(p)
    return {'project_id': pid}


def job_generate(job, pid, s):
    d = DATA / pid
    p = load(pid)
    eng = engine()
    job['stage'] = '準備音色參考'
    vocals = read_wav(d / 'vocals.wav')
    dur = p['duration']
    start, end = s['start'], s['end']
    if not (0 <= start < end <= dur + .01) or end - start < .15:
        raise ValueError('選取範圍不正確。')
    ra, rb = s['ref_start'], s['ref_end']
    if rb - ra > 12:
        rb = ra + 12
    if rb - ra < 1:
        raise ValueError('音色參考至少要 1 秒，請改選較長的一句當音色參考。')
    later = [g['start'] for g in p['segments'] if g['start'] >= rb - .05]
    rb = min(rb + .35, min(later + [dur]) - .02) if min(later + [dur]) - .02 > rb else rb
    ref = vocals[round(ra * SR):round(rb * SR)].mean(axis=1)
    tail = min(round(.03 * SR), len(ref) // 4)
    ref[-tail:] *= np.linspace(1, 0, tail)
    ref = np.concatenate([ref, np.zeros(round(.3 * SR), dtype=np.float32)])
    if rms(ref) < 1e-4:
        raise ValueError('音色參考範圍幾乎沒有人聲，請重新選取。')
    slot = end - start
    nxt = min([g['start'] for g in p['segments'] if g['start'] >= end - .05] + [dur])
    room = max(slot, nxt - start - .08)
    target_rms = rms(vocals[round(start * SR):round(end * SR)])
    from scipy.signal import resample_poly
    from math import gcd
    cands = []
    model = s.get('model') or '0.6B'
    seeds = [secrets.randbelow(2 ** 31 - 1) for _ in range(s['count'])]
    job['stage'] = f'生成版本 1／{s["count"]}' + ('（載入 BreezyVoice）' if model == 'BreezyVoice' else '')
    for k, (wave, sr, seed) in enumerate(eng.generate_many(ref, s['ref_text'], s['new_text'], seeds, model)):
        wave = trim_generated(wave, sr)
        g = gcd(SR, sr)
        voice = resample_poly(wave, SR // g, sr // g).astype(np.float32)
        natural = len(voice) / SR
        cid = new_id()
        cdir = d / 'cands' / cid
        cdir.mkdir(parents=True)
        tempo = 1.
        if s['fit']:
            tempo = float(np.clip(natural / slot, .85, 1.25))
        if natural / tempo > room:
            tempo = natural / room
        note = ''
        if tempo > 1.45:
            tempo = 1.45
            note = '新台詞比原句長很多，已加速到上限仍超出，後面可能蓋到下一句；建議縮短台詞或拉長選取範圍。'
        if abs(tempo - 1) > .03:
            voice = atempo(voice, tempo, cdir)
        else:
            tempo = 1.
        gain = float(np.clip(target_rms / max(rms(voice), 1e-8), .2, 5)) if target_rms > 1e-4 else 1.
        voice = voice * gain
        peak = float(np.max(np.abs(voice)))
        if peak > .98:
            voice *= .98 / peak
        fade = min(round(.008 * SR), len(voice) // 4)
        if fade:
            voice[-fade:] *= np.linspace(1, 0, fade)
        sf.write(cdir / 'voice.wav', voice, SR, subtype='PCM_24')
        job['stage'] = f'檢查版本 {k + 1}／{s["count"]} 的咬字'
        try:
            heard = eng.transcribe_text(voice, SR)
        except Exception:  # noqa: BLE001
            log.exception('asr check failed')
            heard = ''
        cand = {'id': cid, 'label': chr(65 + len(cands)), 'start': start, 'end': end,
                'slot_end': max(end, start + len(voice) / SR), 'duration': round(len(voice) / SR, 3),
                'natural': round(natural, 3), 'tempo': round(tempo, 3), 'seed': seed, 'note': note,
                'model': s.get('model') or '0.6B', 'heard': heard, 'new_text': s['new_text'], 'ref_text': s['ref_text'],
                'keep_bg': s['keep_bg'], 'segment_id': s.get('segment_id'), 'cand_id': cid}
        mix = render(p, d, extra=cand)
        a0 = max(0, round((start - 2.5) * SR))
        b0 = min(len(mix), round((cand['slot_end'] + 2.5) * SR))
        sf.write(cdir / 'mixed.wav', mix, SR, subtype='PCM_16')
        mux(d / p['preview_video'], cdir / 'mixed.wav', cdir / 'preview.mp4')
        sf.write(cdir / 'context.wav', mix[a0:b0], SR, subtype='PCM_16')
        (cdir / 'mixed.wav').unlink(missing_ok=True)
        (cdir / 'cand.json').write_text(json.dumps(cand, ensure_ascii=False), 'utf-8')
        cands.append(cand)
        job['stage'] = f'生成版本 {min(k + 2, s["count"])}／{s["count"]}'
    return {'candidates': cands}


# ---------------- API ----------------
app = FastAPI(title='台詞修正工具')
threading.Thread(target=worker, daemon=True).start()


@app.get('/api/health')
def health():
    from .engine import readiness, available_models
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''
    return {'models': readiness(), 'tts': available_models(), 'gpu': gpu, 'ffmpeg': bool(shutil.which('ffmpeg'))}


@app.get('/api/projects')
def projects():
    out = []
    for f in DATA.glob('*/project.json'):
        try:
            p = json.loads(f.read_text('utf-8'))
            if p.get('ready'):
                out.append({k: p.get(k) for k in ('id', 'name', 'duration', 'created')} | {'edits': len(p['edits'])})
        except Exception:  # noqa: BLE001
            continue
    return sorted(out, key=lambda x: -x['created'])


@app.post('/api/projects')
async def upload(request: Request, name: str):
    """直接以 request body 串流上傳影片。"""
    ext = Path(name).suffix.lower()
    if ext not in VIDEO_EXT | {'.wav', '.mp3', '.m4a'}:
        raise HTTPException(400, '不支援的檔案格式。')
    pid = new_id()
    d = DATA / pid
    d.mkdir(parents=True)
    src = d / ('source' + ext)
    with src.open('wb') as f:
        async for chunk in request.stream():
            f.write(chunk)
    p = {'id': pid, 'name': Path(name).name, 'source': src.name, 'created': time.time(), 'ready': False,
         'segments': [], 'edits': []}
    save(p)
    return submit('import', pid=pid)


@app.get('/api/projects/{pid}')
def project(pid: str):
    return load(pid)


@app.delete('/api/projects/{pid}')
def delete_project(pid: str):
    shutil.rmtree(pdir(pid))
    return {'ok': True}


@app.get('/api/projects/{pid}/current.mp4')
def current(pid: str):
    return FileResponse(pdir(pid) / 'current.mp4', media_type='video/mp4')


@app.get('/api/projects/{pid}/original.mp4')
def original(pid: str):
    d = pdir(pid)
    f = d / 'original.mp4'
    if not f.exists():
        p = load(pid)
        sf.write(d / 'orig.wav', read_wav(d / 'audio.wav'), SR, subtype='PCM_16')
        mux(d / p['preview_video'], d / 'orig.wav', f)
        (d / 'orig.wav').unlink(missing_ok=True)
    return FileResponse(f, media_type='video/mp4')


def cand_dir(pid, cid):
    if not re.fullmatch(r'[0-9a-f]{12}', cid):
        raise HTTPException(404, '找不到版本。')
    c = pdir(pid) / 'cands' / cid
    if not c.is_dir():
        raise HTTPException(404, '找不到版本。')
    return c


@app.get('/api/projects/{pid}/cands/{cid}/{name}')
def cand_file(pid: str, cid: str, name: str):
    if name not in ('preview.mp4', 'voice.wav', 'context.wav'):
        raise HTTPException(404)
    return FileResponse(cand_dir(pid, cid) / name)


class SegmentIn(BaseModel):
    start: float
    end: float
    text: str = Field(default='', max_length=500)


@app.put('/api/projects/{pid}/segments/{sid}')
def put_segment(pid: str, sid: str, body: SegmentIn):
    with LOCK:
        p = load(pid)
        seg = next((g for g in p['segments'] if g['id'] == sid), None)
        if not seg:
            raise HTTPException(404, '找不到這句台詞。')
        seg.update(start=round(body.start, 3), end=round(body.end, 3), text=body.text)
        save(p)
    return seg


@app.post('/api/projects/{pid}/segments')
def add_segment(pid: str, body: SegmentIn):
    with LOCK:
        p = load(pid)
        seg = {'id': new_id(), 'start': round(body.start, 3), 'end': round(body.end, 3), 'text': body.text,
               'fixed': '', 'manual': True}
        p['segments'].append(seg)
        p['segments'].sort(key=lambda g: g['start'])
        save(p)
    return seg


@app.delete('/api/projects/{pid}/segments/{sid}')
def del_segment(pid: str, sid: str):
    with LOCK:
        p = load(pid)
        p['segments'] = [g for g in p['segments'] if g['id'] != sid]
        save(p)
    return {'ok': True}


class GenIn(BaseModel):
    start: float
    end: float
    ref_start: float
    ref_end: float
    ref_text: str = Field(min_length=1, max_length=300)
    new_text: str = Field(min_length=1, max_length=150)
    keep_bg: bool = True
    fit: bool = True
    count: int = Field(default=2, ge=1, le=4)
    segment_id: str | None = None
    model: str = '0.6B'


@app.post('/api/projects/{pid}/generate')
def generate(pid: str, body: GenIn):
    pdir(pid)
    from .engine import readiness
    if not all(readiness().values()):
        raise HTTPException(400, '模型尚未下載完成。')
    return submit('generate', pid=pid, s=body.model_dump())


@app.get('/api/jobs/{jid}')
def job(jid: str):
    if jid not in JOBS:
        raise HTTPException(404, '找不到工作。')
    return JOBS[jid]


class ApplyIn(BaseModel):
    cand_id: str


@app.post('/api/projects/{pid}/apply')
def apply(pid: str, body: ApplyIn):
    c = cand_dir(pid, body.cand_id)
    cand = json.loads((c / 'cand.json').read_text('utf-8'))
    with LOCK:
        p = load(pid)
        p['edits'] = [e for e in p['edits'] if not overlaps(e, cand)] + [cand]
        p['edits'].sort(key=lambda e: e['start'])
        for g in p['segments']:
            if g['id'] == cand.get('segment_id'):
                g['fixed'] = cand['new_text']
        refresh_current(p, DATA / pid)
        save(p)
    return p


@app.delete('/api/projects/{pid}/edits/{cid}')
def undo(pid: str, cid: str):
    with LOCK:
        p = load(pid)
        gone = [e for e in p['edits'] if e['id'] == cid]
        p['edits'] = [e for e in p['edits'] if e['id'] != cid]
        for e in gone:
            for g in p['segments']:
                if g['id'] == e.get('segment_id'):
                    g['fixed'] = ''
        refresh_current(p, DATA / pid)
        save(p)
    return p


@app.post('/api/projects/{pid}/export')
def export(pid: str):
    d = pdir(pid)
    with LOCK:
        p = load(pid)
        mix = render(p, d)
        sf.write(d / 'export.wav', mix, SR, subtype='PCM_24')
        stem = re.sub(r'[\\/:*?"<>|]', '_', Path(p['name']).stem)[:80]
        stamp = time.strftime('%m%d-%H%M%S')
        src = d / p['source']
        if p.get('has_video'):
            dest = OUT / f'{stem}_修正版_{stamp}{src.suffix if src.suffix.lower() in (".mp4", ".mov", ".m4v", ".mkv") else ".mp4"}'
            try:
                mux(src, d / 'export.wav', dest, p.get('audio_rate') or 48000)
            except RuntimeError:
                dest = dest.with_suffix('.mp4')
                mux(d / p['preview_video'], d / 'export.wav', dest, 48000)
        else:
            dest = OUT / f'{stem}_修正版_{stamp}.wav'
            shutil.copyfile(d / 'export.wav', dest)
        wav = OUT / f'{stem}_修正版_{stamp}_聲音.wav'
        shutil.copyfile(d / 'export.wav', wav)
        (d / 'export.wav').unlink(missing_ok=True)
    return {'file': dest.name, 'path': str(dest), 'wav': wav.name, 'url': f'/api/exports/{dest.name}'}


@app.get('/api/exports/{name}')
def export_file(name: str):
    f = OUT / Path(name).name
    if not f.is_file():
        raise HTTPException(404)
    return FileResponse(f, filename=f.name)


@app.post('/api/open-output')
def open_output():
    subprocess.Popen(['explorer', str(OUT)])
    return {'ok': True}


app.mount('/', StaticFiles(directory=STATIC, html=True), name='static')
