# LiveKit Agents 本地端 STT/TTS 整合規格

## 1. 架構概述

LiveKit Agents 使用 STT-LLM-TTS Pipeline 架構，你需要實作兩個核心組件：

- **STT (Speech-to-Text)**: 將音訊轉為文字
- **TTS (Text-to-Speech)**: 將文字轉為音訊

## 2. STT 實作規格

### 2.1 必須實作的類別

```python
from livekit.agents import stt
from livekit import rtc
from typing import AsyncIterable, Optional

class CustomSTT(stt.STT):
    def __init__(self, *, sample_rate: int = 16000, num_channels: int = 1):
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,  # 是否支援串流
                interim_results=True  # 是否支援中間結果
            )
        )
        self._sample_rate = sample_rate
        self._num_channels = num_channels

    @property
    def label(self) -> str:
        return "custom-stt"

    def stream(self) -> "RecognizeStream":
        """建立串流辨識 stream"""
        return CustomRecognizeStream(self)
```

### 2.2 RecognizeStream 實作

```python
class CustomRecognizeStream(stt.RecognizeStream):
    def __init__(self, stt_instance):
        super().__init__()
        self._stt = stt_instance
        self._closed = False

    async def push_frame(self, frame: rtc.AudioFrame):
        """接收音訊幀並處理"""
        if self._closed:
            return
        # 將 frame 傳送到你的本地端 STT 服務
        # frame.data 包含音訊數據
        # frame.sample_rate, frame.num_channels 包含格式資訊

    async def flush(self):
        """處理緩衝的音訊"""
        pass

    async def end_input(self):
        """標記輸入結束"""
        pass

    async def aclose(self):
        """關閉 stream"""
        self._closed = True
```

### 2.3 輸出事件格式

你的 STT 需要產生 `SpeechEvent`：

```python
# 事件類型
stt.SpeechEventType.START_OF_SPEECH  # 開始說話
stt.SpeechEventType.INTERIM_TRANSCRIPT  # 中間結果
stt.SpeechEventType.FINAL_TRANSCRIPT  # 最終結果
stt.SpeechEventType.END_OF_SPEECH  # 結束說話

# 事件結構
event = stt.SpeechEvent(
    type=stt.SpeechEventType.FINAL_TRANSCRIPT,
    alternatives=[
        stt.SpeechData(
            text="辨識的文字內容",
            language="zh-TW",
            confidence=0.95,
            start_time=0.0,
            end_time=2.5
        )
    ]
)
```

## 3. TTS 實作規格

### 3.1 必須實作的類別

```python
from livekit.agents import tts
from livekit import rtc

class CustomTTS(tts.TTS):
    def __init__(
        self,
        *,
        sample_rate: int = 24000,
        num_channels: int = 1
    ):
        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=True  # 是否支援串流合成
            ),
            sample_rate=sample_rate,
            num_channels=num_channels
        )

    @property
    def label(self) -> str:
        return "custom-tts"

    def stream(self) -> "SynthesizeStream":
        """建立串流合成 stream"""
        return CustomSynthesizeStream(self)
```

### 3.2 SynthesizeStream 實作

```python
class CustomSynthesizeStream(tts.SynthesizeStream):
    def __init__(self, tts_instance):
        super().__init__()
        self._tts = tts_instance
        self._closed = False

    async def push_text(self, text: str):
        """接收要合成的文字"""
        if self._closed:
            return
        # 將文字傳送到你的本地端 TTS 服務
        # 產生音訊並透過 yield 回傳

    async def flush(self):
        """處理緩衝的文字"""
        pass

    async def end_input(self):
        """標記輸入結束"""
        pass

    async def aclose(self):
        """關閉 stream"""
        self._closed = True
```

### 3.3 輸出音訊格式

你的 TTS 需要產生 `SynthesizedAudio`：

```python
synthesized = tts.SynthesizedAudio(
    frame=rtc.AudioFrame(
        data=audio_bytes,  # PCM 格式音訊數據
        sample_rate=24000,
        num_channels=1,
        samples_per_channel=len(audio_bytes) // 2  # 16-bit
    ),
    request_id="unique-id",
    segment_id="segment-id",
    delta_text=text_chunk,  # 對應的文字片段
    is_final=False  # 是否為最後一個片段
)
```

## 4. 整合到 Agent

```python
from livekit.agents import Agent, ModelSettings

class CustomAgent(Agent):
    def __init__(self):
        super().__init__(
            stt=CustomSTT(),
            tts=CustomTTS(),
            # ... 其他配置
        )

    # 可選：覆寫 stt_node 進行前處理/後處理
    async def stt_node(
        self,
        audio: AsyncIterable[rtc.AudioFrame],
        model_settings: ModelSettings
    ) -> Optional[AsyncIterable[stt.SpeechEvent]]:
        # 音訊前處理
        async def filtered_audio():
            async for frame in audio:
                # 你的音訊處理邏輯
                yield frame

        # 使用預設實作
        async for event in Agent.default.stt_node(self, filtered_audio(), model_settings):
            # 文字後處理
            yield event

    # 可選：覆寫 tts_node 進行前處理/後處理
    async def tts_node(
        self,
        text: AsyncIterable[str],
        model_settings: ModelSettings
    ) -> AsyncIterable[rtc.AudioFrame]:
        # 文字前處理
        async for frame in Agent.default.tts_node(self, text, model_settings):
            # 音訊後處理
            yield frame
```

## 5. 關鍵技術要點

### 5.1 音訊格式
- **輸入 STT**: `rtc.AudioFrame` (通常 16kHz, 單聲道, 16-bit PCM)
- **輸出 TTS**: `rtc.AudioFrame` (通常 24kHz, 單聲道, 16-bit PCM)

### 5.2 串流處理
- STT 需要處理即時音訊串流，建議使用 VAD (Voice Activity Detection)
- TTS 需要支援文字串流輸入，逐句合成音訊

### 5.3 非同步操作
- 所有方法都是 `async`，需要正確處理 asyncio
- 使用 `AsyncIterable` 進行串流數據傳遞

## 6. 本地端服務通訊

你需要決定如何與本地端 STT/TTS 服務通訊：

### 選項 A: HTTP/REST API
```python
import aiohttp

async def call_local_stt(audio_data: bytes):
    async with aiohttp.ClientSession() as session:
        async with session.post(
            'http://localhost:8000/stt',
            data=audio_data
        ) as response:
            return await response.json()
```

### 選項 B: gRPC
```python
import grpc

async def call_local_tts(text: str):
    async with grpc.aio.insecure_channel('localhost:50051') as channel:
        stub = TTSServiceStub(channel)
        response = await stub.Synthesize(SynthesizeRequest(text=text))
        return response.audio
```

### 選項 C: WebSocket
```python
import websockets

async def stream_to_stt(audio_stream):
    async with websockets.connect('ws://localhost:8765') as ws:
        async for frame in audio_stream:
            await ws.send(frame.data)
            result = await ws.recv()
            yield parse_result(result)
```

## 7. 下一步行動

1. 確認你的本地端 STT/TTS 服務的 API 介面
2. 選擇通訊方式 (HTTP/gRPC/WebSocket)
3. 實作 `CustomSTT` 和 `CustomTTS` 類別
4. 測試串流處理和延遲效能
5. 整合到 LiveKit Agent

## 8. 重要注意事項

### 8.1 效能考量
- **延遲**: STT/TTS 的延遲直接影響使用者體驗，建議 <300ms
- **緩衝**: 適當的音訊緩衝可以平衡延遲與穩定性
- **並行**: 使用 asyncio 確保不阻塞主事件循環

### 8.2 錯誤處理
- 網路連線失敗的重試機制
- 音訊格式不匹配的處理
- 服務超時的回退策略

### 8.3 資源管理
- 正確關閉所有 streams (`aclose()`)
- 管理連線池避免資源洩漏
- 監控記憶體使用

## 9. 測試建議

```python
# 測試 STT
async def test_stt():
    stt = CustomSTT()
    stream = stt.stream()

    # 模擬音訊輸入
    async for event in stream:
        if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
            print(f"辨識結果: {event.alternatives[0].text}")

    await stream.aclose()

# 測試 TTS
async def test_tts():
    tts = CustomTTS()
    stream = tts.stream()

    await stream.push_text("你好，世界")
    await stream.flush()

    # 收集音訊幀
    frames = []
    async for audio in stream:
        frames.append(audio.frame)

    await stream.aclose()
    return frames
```

## 10. 參考資源

- [LiveKit Agents 官方文件](https://docs.livekit.io/agents/)
- [STT API 參考](https://docs.livekit.io/reference/python/livekit/agents/stt/stt.html)
- [TTS API 參考](https://docs.livekit.io/reference/python/livekit/agents/tts/tts.html)
- [Pipeline Nodes 說明](https://docs.livekit.io/agents/build/nodes/)
