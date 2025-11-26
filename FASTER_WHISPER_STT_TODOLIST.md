# Faster-Whisper STT 偽串流實作 TodoList (修訂版)

## 目標
在 livekit-agents 架構下，使用 **StreamAdapter + Silero VAD + Faster-Whisper** 實現「靜音斷句 → 批次轉譯」的偽串流 STT。

---

## 重要發現：使用 StreamAdapter 而非自己實作串流

經過 DeepWiki 調查 `livekit/agents` 架構後，發現：

### 正確架構
```
Audio Frames
    ↓
[StreamAdapter] ←── 內建，不需自己寫
    ↓
[Silero VAD] ←── 使用 livekit-plugins-silero
    ↓ (VAD 偵測到 END_OF_SPEECH)
[FasterWhisperSTT._recognize_impl] ←── 只需實作這個！
    ↓
SpeechEvent (FINAL_TRANSCRIPT)
```

### 原本錯誤的理解 vs 正確做法

| 原本計畫 | 正確做法 |
|---------|---------|
| 自己實作 `RecognizeStream._run` | 只需實作 `_recognize_impl` |
| 自己寫 VAD 狀態機 | 使用 `StreamAdapter` + `silero.VAD` |
| `streaming=True` | `streaming=False`，讓框架處理 |
| 自己管理 AudioBuffer | 用 `rtc.combine_audio_frames()` |

---

## 階段 1: 專案基礎建設

### 1.1 專案初始化
- [ ] 建立專案目錄結構
  ```
  src/
  ├── stt/
  │   ├── __init__.py
  │   └── faster_whisper_stt.py  # 主要 STT 類別
  └── main.py                     # Agent 入口
  ```
- [ ] 建立 `pyproject.toml` 依賴
  ```toml
  [project]
  dependencies = [
      "livekit-agents>=0.12.0",
      "livekit-plugins-silero",      # VAD
      "faster-whisper",
      "numpy",
  ]
  ```

### 1.2 模型載入
- [ ] 實作模型載入邏輯
  ```python
  from faster_whisper import WhisperModel

  class FasterWhisperSTT(stt.STT):
      def __init__(
          self,
          *,
          model_size: str = "base",
          device: str = "cpu",  # or "cuda"
          compute_type: str = "int8",
          language: str = "zh",
      ):
          super().__init__(
              capabilities=stt.STTCapabilities(
                  streaming=False,  # 重要：設為 False！
                  interim_results=False,
              )
          )
          self._model = WhisperModel(model_size, device=device, compute_type=compute_type)
          self._language = language
  ```

---

## 階段 2: 實作 _recognize_impl (核心)

### 2.1 音訊格式轉換
- [ ] 實作 AudioBuffer → numpy array 轉換
  ```python
  from livekit import rtc
  import numpy as np

  def _audio_buffer_to_numpy(buffer: stt.AudioBuffer) -> np.ndarray:
      # 合併所有 AudioFrame
      combined = rtc.combine_audio_frames(buffer)

      # 取得原始 bytes (int16 PCM)
      audio_bytes = combined.data.tobytes()

      # 轉為 int16 numpy array
      audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)

      # 轉為 float32 並正規化到 [-1, 1] (Whisper 需要)
      audio_float32 = audio_int16.astype(np.float32) / 32768.0

      return audio_float32
  ```

### 2.2 實作 _recognize_impl
- [ ] 完整實作批次辨識方法
  ```python
  async def _recognize_impl(
      self,
      buffer: stt.AudioBuffer,
      *,
      language: str | None = None,
      conn_options: APIConnectOptions,
  ) -> stt.SpeechEvent:
      # 1. 轉換音訊格式
      audio = _audio_buffer_to_numpy(buffer)

      # 2. 在 executor 中執行推論 (避免阻塞)
      loop = asyncio.get_event_loop()
      segments, info = await loop.run_in_executor(
          None,
          lambda: self._model.transcribe(
              audio,
              language=language or self._language,
              beam_size=5,
              vad_filter=False,  # VAD 已由 StreamAdapter 處理
          )
      )

      # 3. 組合結果
      text = " ".join(segment.text for segment in segments)

      # 4. 回傳 SpeechEvent
      return stt.SpeechEvent(
          type=stt.SpeechEventType.FINAL_TRANSCRIPT,
          alternatives=[
              stt.SpeechData(
                  text=text.strip(),
                  language=info.language or self._language,
                  confidence=1.0,
              )
          ],
      )
  ```

### 2.3 必要屬性
- [ ] 實作 `model` 和 `provider` 屬性
  ```python
  @property
  def model(self) -> str:
      return self._model_size

  @property
  def provider(self) -> str:
      return "faster-whisper"
  ```

---

## 階段 3: Agent 整合

### 3.1 使用 StreamAdapter 包裝
- [ ] 在 Agent 中正確配置
  ```python
  from livekit.agents import Agent, AgentSession
  from livekit.plugins import silero
  from src.stt import FasterWhisperSTT

  class VoiceAgent(Agent):
      def __init__(self):
          super().__init__(
              instructions="你是一個語音助手...",
          )

      async def on_enter(self):
          # STT 會自動被 StreamAdapter 包裝
          # 因為 streaming=False 且有提供 VAD
          session = AgentSession(
              stt=FasterWhisperSTT(model_size="base"),
              vad=silero.VAD.load(),  # 關鍵：提供 VAD
              # llm=...,
              # tts=...,
          )
          await session.start()
  ```

### 3.2 或手動包裝 (更明確的控制)
- [ ] 手動使用 StreamAdapter
  ```python
  from livekit.agents import stt

  # 手動包裝
  batch_stt = FasterWhisperSTT(model_size="base")
  streaming_stt = stt.StreamAdapter(
      stt=batch_stt,
      vad=silero.VAD.load(),
  )
  ```

---

## 階段 4: 完整類別實作

### 4.1 完整 FasterWhisperSTT 類別
- [ ] 建立 `src/stt/faster_whisper_stt.py`
  ```python
  from __future__ import annotations

  import asyncio
  from typing import Union

  import numpy as np
  from faster_whisper import WhisperModel
  from livekit import rtc
  from livekit.agents import stt, APIConnectOptions
  from livekit.agents.types import NOT_GIVEN, NotGivenOr


  class FasterWhisperSTT(stt.STT):
      def __init__(
          self,
          *,
          model_size: str = "base",
          device: str = "cpu",
          compute_type: str = "int8",
          language: str = "zh",
      ):
          super().__init__(
              capabilities=stt.STTCapabilities(
                  streaming=False,
                  interim_results=False,
              )
          )
          self._model_size = model_size
          self._device = device
          self._language = language
          self._model: WhisperModel | None = None
          self._compute_type = compute_type

      def _ensure_model(self) -> WhisperModel:
          if self._model is None:
              self._model = WhisperModel(
                  self._model_size,
                  device=self._device,
                  compute_type=self._compute_type,
              )
          return self._model

      @property
      def model(self) -> str:
          return self._model_size

      @property
      def provider(self) -> str:
          return "faster-whisper"

      async def _recognize_impl(
          self,
          buffer: stt.AudioBuffer,
          *,
          language: NotGivenOr[str] = NOT_GIVEN,
          conn_options: APIConnectOptions,
      ) -> stt.SpeechEvent:
          model = self._ensure_model()

          # 轉換音訊
          audio = self._buffer_to_numpy(buffer)

          # 在 executor 中執行 (非阻塞)
          loop = asyncio.get_event_loop()
          lang = language if language is not NOT_GIVEN else self._language

          segments, info = await loop.run_in_executor(
              None,
              lambda: model.transcribe(
                  audio,
                  language=lang,
                  beam_size=5,
                  vad_filter=False,
              )
          )

          # 組合文字
          text = " ".join(seg.text for seg in segments).strip()

          return stt.SpeechEvent(
              type=stt.SpeechEventType.FINAL_TRANSCRIPT,
              alternatives=[
                  stt.SpeechData(
                      text=text,
                      language=info.language or lang,
                      confidence=1.0,
                  )
              ],
          )

      @staticmethod
      def _buffer_to_numpy(buffer: stt.AudioBuffer) -> np.ndarray:
          combined = rtc.combine_audio_frames(buffer)
          audio_bytes = combined.data.tobytes()
          audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
          return audio_int16.astype(np.float32) / 32768.0

      async def aclose(self) -> None:
          self._model = None
  ```

---

## 階段 5: 測試

### 5.1 單元測試
- [ ] 測試音訊轉換
- [ ] 測試 _recognize_impl 回傳正確 SpeechEvent
- [ ] 測試 lazy model loading

### 5.2 整合測試
- [ ] 測試 StreamAdapter 包裝後的串流行為
- [ ] 測試 VAD 斷句觸發轉譯
- [ ] 測量端到端延遲

### 5.3 LiveKit 連線測試
- [ ] 連接 LiveKit 伺服器
- [ ] 真實語音輸入測試
- [ ] 多輪對話測試

---

## 階段 6: 效能優化

### 6.1 模型優化
- [ ] 評估不同 model_size (tiny/base/small/medium)
- [ ] 評估 GPU vs CPU 效能
- [ ] 調整 compute_type (int8/float16/float32)

### 6.2 VAD 參數調整
- [ ] 調整 silero VAD 參數 (如有需要)
  - `min_speech_duration`
  - `min_silence_duration`
  - `threshold`

### 6.3 錯誤處理
- [ ] 轉譯失敗的處理
- [ ] 空音訊的處理
- [ ] 模型載入失敗的處理

---

## 關鍵技術參數

| 參數 | 值 | 說明 |
|------|-----|------|
| `streaming` | `False` | 讓 StreamAdapter 處理串流 |
| `interim_results` | `False` | 批次轉譯不支援中間結果 |
| `vad_filter` | `False` | VAD 已由 StreamAdapter 處理 |
| Whisper sample_rate | 16000 Hz | Whisper 標準 |
| AudioFrame format | int16 PCM | LiveKit 標準 |

---

## 架構流程圖

```
┌─────────────────────────────────────────────────────────────┐
│                    LiveKit Agent                            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Audio Frames (from room)                                   │
│        │                                                    │
│        ▼                                                    │
│  ┌─────────────────┐                                        │
│  │  StreamAdapter  │ ◄── 內建，自動包裝 non-streaming STT   │
│  └────────┬────────┘                                        │
│           │                                                 │
│           ▼                                                 │
│  ┌─────────────────┐                                        │
│  │   Silero VAD    │ ◄── livekit-plugins-silero            │
│  └────────┬────────┘                                        │
│           │                                                 │
│           │ START_OF_SPEECH ──► emit SpeechEvent            │
│           │ (累積音訊中...)                                  │
│           │ END_OF_SPEECH ──┐                               │
│           │                 │                               │
│           ▼                 ▼                               │
│  ┌─────────────────────────────────────┐                    │
│  │  FasterWhisperSTT._recognize_impl   │ ◄── 你只需寫這個！ │
│  │  - rtc.combine_audio_frames()       │                    │
│  │  - numpy 轉換                        │                    │
│  │  - model.transcribe()               │                    │
│  └────────┬────────────────────────────┘                    │
│           │                                                 │
│           ▼                                                 │
│  SpeechEvent(FINAL_TRANSCRIPT)                              │
│           │                                                 │
│           ▼                                                 │
│       LLM / TTS Pipeline                                    │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 與原始規格的對照

| 原始規格要求 | 實際實作 |
|-------------|---------|
| 實作 `CustomSTT(stt.STT)` | ✅ `FasterWhisperSTT(stt.STT)` |
| 實作 `RecognizeStream` | ❌ 不需要！用 StreamAdapter |
| VAD 整合 | ✅ 使用 `silero.VAD` + StreamAdapter |
| 音訊轉換 | ✅ `rtc.combine_audio_frames()` + numpy |
| 事件發送 | ✅ 透過 `_recognize_impl` 回傳 SpeechEvent |

---

## 參考資源

- [LiveKit Agents STT Interface](https://docs.livekit.io/agents/build/stt/)
- [StreamAdapter 原始碼](https://github.com/livekit/agents/blob/main/livekit-agents/livekit/agents/stt/stream_adapter.py)
- [Silero VAD Plugin](https://github.com/livekit/agents/tree/main/livekit-plugins/livekit-plugins-silero)
- [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper)
