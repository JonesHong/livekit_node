# LiveKit Agents: Faster-Whisper Streaming + VAD 實作規格

本文件總結了 `ASRHub` 專案的實作經驗，並結合 `livekit-agents` 架構，規劃如何使用 `faster-whisper` 和 VAD 打造「類串流 (Pseudo-Streaming)」或「真串流」的轉譯服務。

## 1. 核心目標

在 `livekit-agents` 的標準架構下，實作一個自定義的 `STT` 類別 (`FasterWhisperSTT`)，達成以下目標：
1.  **低延遲體驗**：使用者說話時能盡快獲得回應。
2.  **準確斷句**：利用 VAD (Voice Activity Detection) 精準切分語句。
3.  **高效運算**：使用 `faster-whisper` 進行快速推論。
4.  **標準整合**：完全符合 `livekit.agents.stt` 介面規範。

---

## 2. ASRHub 專案經驗總結

我們在 `ASRHub` 中學到了以下關鍵技術點，這些將直接應用於新的實作中：

### 2.1 VAD 斷句策略 (成功經驗)
*   **工具**：Silero VAD (準確度高、延遲低)。
*   **邏輯**：
    *   **Start of Speech**: 當 VAD 信心值 > 閾值 (如 0.5) 時，標記為說話開始。
    *   **End of Speech**: 當連續靜音時間 > `silence_threshold` (如 500ms) 時，視為語句結束。
    *   **Buffer**: 需要 `pre_roll` (預錄，如 200ms) 以避免切到字首，和 `tail_padding` (尾部填充) 以保留語氣。
*   **應用**：在 `livekit-agents` 中，我們可以使用 `livekit-plugins-silero` 或將現有的 VAD 邏輯封裝進 `RecognizeStream`。

### 2.2 Faster-Whisper 轉譯特性
*   **本質**：Whisper 是 Seq2Seq 模型，本質上是處理「整段音訊」。
*   **偽串流 (Pseudo-Streaming)**：
    *   **作法**：累積音訊 -> VAD 斷句 -> 送出整段轉譯 -> 輸出結果。
    *   **優點**：準確度最高，實作最簡單。
    *   **缺點**：使用者必須講完一句話才能看到字。
*   **真串流 (True Streaming / Partial Results)**：
    *   **作法**：使用 Sliding Window 或不斷對「增長的 Buffer」進行推論。
    *   **挑戰**：需要處理重複字詞、狀態維護，且 `faster-whisper` 原生不支援狀態快取 (KV Cache) 的串流模式（需依賴重複推論）。
    *   **建議**：初期先實作 **「VAD 觸發的偽串流」** (Segment-based)，這符合我們在 `ASRHub` 的成功模式，且效能與準確度平衡最好。

### 2.3 音訊處理
*   **格式**：LiveKit 傳入的是 `rtc.AudioFrame` (通常 16kHz/48kHz)，Whisper 需要 16kHz mono float32。
*   **轉換**：必須在 `push_frame` 中進行 Resampling 和型別轉換 (int16 -> float32)。

---

## 3. 系統架構設計

### 3.1 類別結構

我們將繼承 `livekit.agents.stt.STT` 並實作 `FasterWhisperSTT`。

```python
from livekit.agents import stt
from livekit import rtc
import numpy as np

class FasterWhisperSTT(stt.STT):
    def __init__(self, model_size="base", device="cpu", ...):
        super().__init__(streaming=True, interim_results=False) # 初期先做 False
        # 初始化 Faster-Whisper 模型
        self._model = WhisperModel(model_size, device=device, ...)

    def stream(self) -> "FasterWhisperStream":
        return FasterWhisperStream(self)
```

### 3.2 Stream 處理流程 (`FasterWhisperStream`)

這是核心邏輯所在，負責接收 Frame、VAD 判斷、Buffer 管理與推論。

**流程圖：**
1.  `push_frame(frame)`: 接收音訊幀。
2.  **Resample**: 轉為 16kHz。
3.  **VAD Check**:
    *   若 **Speech Start**: 發送 `START_OF_SPEECH` 事件。
    *   若 **Speech Ongoing**: 將音訊 append 到 Buffer。
    *   若 **Speech End** (Silence Timeout):
        1.  發送 `END_OF_SPEECH` 事件。
        2.  觸發 **Inference** (將 Buffer 送入 Whisper)。
        3.  發送 `FINAL_TRANSCRIPT` 事件。
        4.  清空 Buffer。

### 3.3 VAD 整合方案

建議使用 `livekit-agents` 內建的 VAD 機制，或者在 Stream 內部整合 Silero VAD。

**方案 A：內部整合 (推薦，掌控度高)**
在 `FasterWhisperStream` 內部維護一個 VAD 實例 (如 `SileroVAD`) 和一個 `AudioBuffer`。

```python
class FasterWhisperStream(stt.RecognizeStream):
    def __init__(self, stt_instance):
        self._vad = SileroVAD() # 或使用我們現有的 VAD 服務
        self._buffer = [] # 存放 float32 audio data

    async def push_frame(self, frame):
        # 1. 轉換 frame 為 numpy array (float32, 16kHz)
        audio_chunk = self._convert(frame)
        
        # 2. VAD 判斷
        is_speech = self._vad.process(audio_chunk)
        
        # 3. 狀態機邏輯 (參考 ASRHub SessionEffects)
        if is_speech and not self._speaking:
            self._speaking = True
            yield stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH)
        
        if self._speaking:
            self._buffer.append(audio_chunk)
            
        if not is_speech and self._speaking and self._is_silence_timeout():
            self._speaking = False
            yield stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH)
            
            # 4. 執行轉譯
            text = await self._run_inference(np.concatenate(self._buffer))
            yield stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[stt.SpeechData(text=text, ...)]
            )
            self._buffer = []
```

---

## 4. 實作步驟 (Next Steps)

請依照以下順序進行開發：

### 階段 1: 基礎建設 (Infrastructure)
1.  **建立檔案結構**：在專案中建立 `src/agents/stt/faster_whisper.py`。
2.  **模型載入**：實作 `FasterWhisperSTT.__init__`，確保模型能正確載入 (考慮 GPU/CPU 設定)。
3.  **音訊轉換**：實作 `_convert_frame` 工具函數，處理 `rtc.AudioFrame` 到 `np.array(float32)` 的轉換 (包含 Resampling)。

### 階段 2: 串流邏輯 (Stream Logic)
1.  **實作 `FasterWhisperStream`**：繼承 `stt.RecognizeStream`。
2.  **整合 VAD**：將 `ASRHub` 中的 VAD 邏輯 (Silero) 移植進來，或使用 `livekit-plugins-silero`。
3.  **實作 Buffer 機制**：處理 `pre_roll` 和 `tail_padding` (這對斷句品質很重要)。

### 階段 3: 推論與事件 (Inference & Events)
1.  **實作 `_run_inference`**：呼叫 `self._stt._model.transcribe`。注意要在 `ThreadPoolExecutor` 中執行，避免阻塞 `asyncio` loop。
2.  **事件發送**：正確發送 `START_OF_SPEECH`, `END_OF_SPEECH`, `FINAL_TRANSCRIPT`。

### 階段 4: 整合測試
1.  **建立 Agent**：寫一個簡單的 `Worker` 使用這個 Custom STT。
2.  **連線測試**：使用 LiveKit Client 連線，說話測試斷句和轉譯反應速度。

---

## 5. 關鍵注意事項

1.  **Thread Blocking**: `faster-whisper` 的推論是 CPU/GPU 密集的 Blocking 操作。**絕對不能**直接在 `async def` 中呼叫，必須使用 `loop.run_in_executor`。
2.  **VAD Sensitivity**: VAD 的閾值調整至關重要。太靈敏會一直切斷句子，太遲鈍會導致延遲。建議保留 `ASRHub` 中的參數配置 (threshold=0.5, silence_duration=0.5s)。
3.  **Memory Management**: 確保 `aclose()` 被呼叫時，Buffer 被清空，避免 Memory Leak。

---

## 6. 參考資料
*   `ASRHub/src/store/sessions/sessions_effect.py`: VAD 與 Buffer 邏輯的黃金參考。
*   `ASRHub/src/provider/whisper/faster_whisper_provider.py`: 模型參數與呼叫方式參考。
*   `LIVEKIT_CUSTOM_STT_TTS_SPEC.md`: 介面規範參考。
