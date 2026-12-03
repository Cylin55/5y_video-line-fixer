"""由 BreezyVoice 專用的 Python 3.10 環境執行：讀取工作檔，生成多個版本後結束。
用法：python breezy_worker.py <job.json> <BreezyVoice 原始碼資料夾>"""
import json
import os
import random
import sys
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    job = json.loads(Path(sys.argv[1]).read_text('utf-8'))
    repo = Path(sys.argv[2])
    sys.path.insert(0, str(here / 'breezy_stubs'))
    sys.path.insert(0, str(repo / 'third_party' / 'Matcha-TTS'))
    sys.path.insert(0, str(repo))
    os.chdir(repo)

    import numpy as np
    import soundfile as sf
    import torch
    import single_inference as si
    from cosyvoice.utils.file_utils import load_wav
    from g2pw import G2PWConverter

    cosy = si.CustomCosyVoice(job['model_dir'])
    # num_workers=0：Windows 上多行程 DataLoader 會卡住
    conv = G2PWConverter(model_dir=job['g2pw_dir'], num_workers=0)
    prompt = load_wav(job['ref_wav'], 16000)
    ref = cosy.frontend.text_normalize_new(job['ref_text'], split=False)
    text = cosy.frontend.text_normalize_new(job['text'], split=False)
    ref_b = si.get_bopomofo_rare(ref, conv)
    text_b = si.get_bopomofo_rare(text, conv)
    print('TEXT', text_b, flush=True)
    for item in job['outputs']:
        seed = item['seed']
        random.seed(seed)
        np.random.seed(seed % (2 ** 32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        out = cosy.inference_zero_shot_no_normalize(text_b, ref_b, prompt)
        wave = out['tts_speech'].squeeze(0).detach().cpu().numpy().astype('float32')
        sf.write(item['path'], wave, 22050, subtype='FLOAT')
        print('DONE', item['path'], flush=True)


if __name__ == '__main__':
    main()
