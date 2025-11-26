"""
Tests for FasterWhisperSTT

這些測試驗證：
1. STT 類別正確初始化
2. 音訊轉換邏輯正確
3. _recognize_impl 回傳正確格式

注意：完整測試需要安裝 faster-whisper 和模型檔案
"""

import numpy as np
import pytest


class TestAudioConversion:
    """測試音訊格式轉換邏輯。"""

    def test_int16_to_float32_conversion(self):
        """測試 int16 PCM 轉換為 float32 [-1, 1]。"""
        # 模擬 int16 PCM 資料
        int16_data = np.array([0, 16384, -16384, 32767, -32768], dtype=np.int16)

        # 轉換為 float32
        float32_data = int16_data.astype(np.float32) / 32768.0

        # 驗證範圍
        assert float32_data.min() >= -1.0
        assert float32_data.max() <= 1.0

        # 驗證特定值
        assert float32_data[0] == 0.0  # 0 -> 0
        assert abs(float32_data[1] - 0.5) < 0.01  # 16384 -> ~0.5
        assert abs(float32_data[2] - (-0.5)) < 0.01  # -16384 -> ~-0.5
        assert float32_data[3] > 0.99  # 32767 -> ~1.0
        assert float32_data[4] == -1.0  # -32768 -> -1.0

    def test_empty_audio(self):
        """測試空音訊處理。"""
        empty_data = np.array([], dtype=np.int16)
        float32_data = empty_data.astype(np.float32) / 32768.0
        assert len(float32_data) == 0


class TestFasterWhisperSTTInit:
    """測試 FasterWhisperSTT 初始化。"""

    def test_import(self):
        """測試模組可以正確 import。"""
        from src.stt import FasterWhisperSTT
        assert FasterWhisperSTT is not None

    def test_default_init(self):
        """測試預設參數初始化。"""
        from src.stt import FasterWhisperSTT

        stt = FasterWhisperSTT()

        # 驗證屬性
        assert stt.model == "base"
        assert stt.provider == "faster-whisper"

        # 驗證 capabilities
        assert stt.capabilities.streaming is False
        assert stt.capabilities.interim_results is False

    def test_custom_init(self):
        """測試自訂參數初始化。"""
        from src.stt import FasterWhisperSTT

        stt = FasterWhisperSTT(
            model_size="tiny",
            device="cpu",
            compute_type="float32",
            language="en",
            beam_size=3,
        )

        assert stt.model == "tiny"
        assert stt._language == "en"
        assert stt._beam_size == 3

    def test_lazy_model_loading(self):
        """測試 lazy model loading - 模型不會在 init 時載入。"""
        from src.stt import FasterWhisperSTT

        stt = FasterWhisperSTT()

        # 模型應該還沒載入
        assert stt._model is None


class TestBufferToNumpy:
    """測試 _buffer_to_numpy 靜態方法。"""

    def test_buffer_to_numpy_basic(self):
        """
        測試基本的 buffer 轉換。

        注意：此測試需要 livekit 套件，如果沒有安裝會跳過。
        """
        pytest.importorskip("livekit")

        from livekit import rtc
        from src.stt import FasterWhisperSTT

        # 建立模擬 AudioFrame
        # 16kHz, mono, 160 samples (10ms)
        sample_rate = 16000
        num_channels = 1
        samples_per_channel = 160

        # 建立 int16 音訊資料
        audio_data = np.zeros(samples_per_channel, dtype=np.int16)

        # 建立 AudioFrame
        frame = rtc.AudioFrame(
            data=audio_data.tobytes(),
            sample_rate=sample_rate,
            num_channels=num_channels,
            samples_per_channel=samples_per_channel,
        )

        # 轉換
        result = FasterWhisperSTT._buffer_to_numpy([frame])

        # 驗證
        assert result.dtype == np.float32
        assert len(result) == samples_per_channel


class TestIntegration:
    """整合測試。"""

    @pytest.mark.skip(reason="需要安裝 faster-whisper 和模型")
    async def test_recognize_impl(self):
        """
        測試 _recognize_impl 方法。

        此測試需要：
        1. 安裝 faster-whisper
        2. 下載 Whisper 模型
        """
        pytest.importorskip("faster_whisper")
        pytest.importorskip("livekit")

        from livekit import rtc
        from livekit.agents import APIConnectOptions
        from src.stt import FasterWhisperSTT

        stt = FasterWhisperSTT(model_size="tiny")

        # 建立靜音 AudioFrame (用於基本測試)
        sample_rate = 16000
        samples = np.zeros(16000, dtype=np.int16)  # 1 秒靜音

        frame = rtc.AudioFrame(
            data=samples.tobytes(),
            sample_rate=sample_rate,
            num_channels=1,
            samples_per_channel=len(samples),
        )

        # 執行辨識
        result = await stt._recognize_impl(
            [frame],
            conn_options=APIConnectOptions(),
        )

        # 驗證回傳格式
        from livekit.agents import stt as stt_module
        assert result.type == stt_module.SpeechEventType.FINAL_TRANSCRIPT
        assert len(result.alternatives) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
