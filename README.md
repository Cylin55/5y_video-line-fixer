# 台詞修正工具

影片裡有一句台詞說錯了，不用重拍：在瀏覽器裡點那一句、改成正確的字，工具會用原本說話者的音色重新生成那一句，再輸出修正後的影片。全部在本機執行，影片不會上傳到任何地方。

## 功能

- 匯入影片後自動分離人聲與背景音，辨識出每一句台詞和時間點。
- 點選說錯的那一句，輸入正確的台詞，一次生成兩個版本試聽比較。
- 新句子會自動貼合原句長度、對齊音量，可選擇保留背景音。
- 修正可以隨時還原，原始影片不會被改動。
- 輸出時畫面不重新編碼（`-c:v copy`），只替換聲音。

工具只換聲音，不會修改嘴型。

## 語音模型

| 模型 | 說明 |
|---|---|
| Qwen3-TTS 0.6B | 預設，`install.cmd` 會安裝 |
| Qwen3-TTS 1.7B | 選用，`install_extras.cmd` 安裝 |
| BreezyVoice（聯發科） | 選用，台灣口音，可用注音指定讀音，例如 `銀行[:ㄏㄤ2]` |

## 需求

- Windows 10/11
- NVIDIA 顯示卡，建議 12 GB 以上顯示記憶體（在 RTX 4070 Ti 上開發）
- [uv](https://docs.astral.sh/uv/)、[ffmpeg](https://ffmpeg.org/)（需在 PATH 裡）、git
- 硬碟空間：基本安裝約 12 GB，加上選用模型約 25 GB

## 安裝與啟動

1. 執行 `install.cmd`：建立環境、安裝套件、下載基本模型。
2. （選用）執行 `install_extras.cmd`：加裝 Qwen 1.7B 與 BreezyVoice。
3. 執行 `start.cmd`，瀏覽器會自動開啟 http://127.0.0.1:8770 。

## 使用提醒

- 「影片裡實際說的」那一欄要和聲音一字不差，多寫的字會被唸進新句子裡。
- BreezyVoice 每次生成都會重新載入模型，速度比 Qwen 慢。
- BreezyVoice 原本的文字正規化套件在 Windows 無法安裝，這裡改用只轉換阿拉伯數字的簡化版；日期、金額建議直接寫成國字。

## 資料夾

| 路徑 | 內容 |
|---|---|
| `app/` | 伺服器、模型引擎與介面 |
| `models/` | 下載的模型（不在版本庫內） |
| `engines/` | BreezyVoice 原始碼與專用環境（不在版本庫內） |
| `data/` | 匯入的專案資料（不在版本庫內） |
| `輸出/` | 輸出的影片（不在版本庫內） |

## 致謝

構想來自 [toufuim/audio-repair-lab](https://github.com/toufuim/audio-repair-lab)。使用的模型與套件：[Qwen3-TTS](https://huggingface.co/Qwen)、[BreezyVoice](https://github.com/mtkresearch/BreezyVoice)、[faster-whisper](https://github.com/SYSTRAN/faster-whisper)、[Demucs](https://github.com/facebookresearch/demucs)。各模型有自己的授權條款，使用前請自行確認。
