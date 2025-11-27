"""
Faster-Whisper STT Plugin for LiveKit Agents

此模組實作了基於 faster-whisper 的批次 STT。
設計為與 StreamAdapter + Silero VAD 搭配使用，達成偽串流效果。

架構流程:
    Audio Frames → StreamAdapter → Silero VAD → FasterWhisperSTT._recognize_impl
                                                        ↓
                                              SpeechEvent (FINAL_TRANSCRIPT)
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import List

import numpy as np
from livekit import rtc
from livekit.agents import stt, APIConnectOptions
from livekit.agents.types import NOT_GIVEN, NotGivenOr

# Type alias for clarity
AudioBuffer = List[rtc.AudioFrame] | rtc.AudioFrame


class FasterWhisperSTT(stt.STT):
    """
    使用 faster-whisper 的批次語音轉文字實作。

    此類別設計為 non-streaming (streaming=False)，
    當與 StreamAdapter + VAD 搭配時，框架會自動處理：
    1. VAD 偵測語音起止
    2. 在 END_OF_SPEECH 時呼叫 _recognize_impl
    3. 發送適當的 SpeechEvent

    Usage:
        from livekit.agents import stt
        from livekit.plugins import silero

        # 方法 1: 讓框架自動包裝
        session = AgentSession(
            stt=FasterWhisperSTT(model_size="base"),
            vad=silero.VAD.load(),
        )

        # 方法 2: 手動包裝
        streaming_stt = stt.StreamAdapter(
            stt=FasterWhisperSTT(model_size="base"),
            vad=silero.VAD.load(),
        )
    """

    def __init__(
        self,
        *,
        model_size: str = "base",
        device: str = "cuda",
        compute_type: str = "float16",
        language: str = "zh",
        beam_size: int = 5,
        num_workers: int = 1,
    ) -> None:
        """
        初始化 FasterWhisperSTT。

        Args:
            model_size: Whisper 模型大小 (tiny, base, small, medium, large-v2, large-v3)
            device: 運算裝置 ("cpu" 或 "cuda")
            compute_type: 運算精度 ("int8", "float16", "float32")
            language: 預設語言代碼 (如 "zh", "en", "ja")
            beam_size: Beam search 大小，影響準確度與速度
            num_workers: 模型載入時的 worker 數量
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=False,  # 關鍵：設為 False，讓 StreamAdapter 處理串流
                interim_results=False,  # 批次轉譯不支援中間結果
            )
        )

        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._language = language
        self._beam_size = beam_size
        self._num_workers = num_workers

        # Lazy loading - 模型會在第一次使用時載入
        self._model = None

        # 使用獨立的 executor 避免阻塞 asyncio loop
        self._executor = ThreadPoolExecutor(max_workers=1)

    def _ensure_model(self):
        """確保模型已載入 (lazy loading)。"""
        if self._model is None:
            # Import here to avoid loading at module level
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
                num_workers=self._num_workers,
            )
        return self._model

    @property
    def model(self) -> str:
        """回傳模型名稱。"""
        return self._model_size

    @property
    def provider(self) -> str:
        """回傳提供者名稱。"""
        return "faster-whisper"

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        """
        執行批次語音辨識。

        此方法會在 StreamAdapter 偵測到 END_OF_SPEECH 時被呼叫。

        Args:
            buffer: 包含語音資料的 AudioBuffer (單個或多個 AudioFrame)
            language: 語言代碼，若未提供則使用預設值
            conn_options: API 連線選項 (此實作中未使用，因為是本地推論)

        Returns:
            包含轉譯結果的 SpeechEvent
        """
        model = self._ensure_model()

        # 1. 轉換音訊格式
        audio = self._buffer_to_numpy(buffer)

        # 2. 決定使用的語言
        lang = language if language is not NOT_GIVEN else self._language

        # 3. 在 executor 中執行推論 (避免阻塞 asyncio loop)
        loop = asyncio.get_running_loop()

        def _transcribe():
            segments, info = model.transcribe(
                audio,
                language=lang,
                beam_size=self._beam_size,
                vad_filter=False,  # VAD 已由 StreamAdapter/Silero 處理
                without_timestamps=True,  # 不需要時間戳記，加速處理
                initial_prompt=f"這是繁體中文的應用場景，語言永遠只有繁體中文，強制把語言轉換成繁體中文。",
                # 防止幻覺的關鍵參數
                temperature=0.0,  # 使用 0.0 獲得最確定的結果（降低隨機性）
                condition_on_previous_text=False,  # 不依賴前文，避免累積錯誤
                no_speech_threshold=0.8,  # 提高閾值，更嚴格判斷是否有語音（原 0.6）
                compression_ratio_threshold=2.4,  # 壓縮率閾值，過濾重複文字
                log_prob_threshold=-1.0,  # 對數概率閾值，過濾低信心結果
            )
            # segments 是 generator，需要消耗它
            text_parts = [segment.text for segment in segments]
            return text_parts, info

        text_parts, info = await loop.run_in_executor(
            self._executor,
            _transcribe,
        )

        # 4. 組合結果
        text = "".join(text_parts).strip()

        # 5. 處理空結果
        if not text:
            text = ""

        # 6. 回傳 SpeechEvent
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[
                stt.SpeechData(
                    text=text,
                    language=info.language if info.language else lang,
                    confidence=info.language_probability if hasattr(info, 'language_probability') else 1.0,
                )
            ],
        )

    @staticmethod
    def _buffer_to_numpy(buffer: AudioBuffer) -> np.ndarray:
        """
        將 AudioBuffer 轉換為 numpy array。

        Args:
            buffer: LiveKit AudioBuffer (單個或多個 AudioFrame)

        Returns:
            float32 numpy array，正規化到 [-1, 1]，適用於 Whisper
        """
        # 合併所有 AudioFrame
        combined = rtc.combine_audio_frames(buffer)

        # 取得原始 bytes (int16 PCM)
        audio_bytes = combined.data.tobytes()

        # 轉為 int16 numpy array
        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)

        # 轉為 float32 並正規化到 [-1, 1] (Whisper 需要此格式)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0

        return audio_float32

    async def aclose(self) -> None:
        """釋放資源。"""
        self._executor.shutdown(wait=False)
        self._model = None
