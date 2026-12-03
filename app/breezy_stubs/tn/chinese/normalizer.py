"""WeTextProcessing 在 Windows 無法安裝（需要 pynini），這裡提供最小替代：只把阿拉伯數字轉成中文數字。"""


class Normalizer:
    def __init__(self, *args, **kwargs):
        pass

    def normalize(self, text):
        try:
            import cn2an
            return cn2an.transform(text, 'an2cn')
        except Exception:
            return text
