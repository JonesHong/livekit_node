# LiveKit Voice Agent (STT + TTS)

LiveKit Agent 整合本地端 STT (Faster-Whisper) 和 TTS (IndexTTS) 實作。

## 功能

### STT (語音轉文字)
- 使用 Faster-Whisper 進行本地端語音辨識
- 透過 Silero VAD + StreamAdapter 實現偽串流辨識
- 支援多種 Whisper 模型大小 (tiny, base, small, medium, large)
- 支援 CPU 和 CUDA 運算

### TTS (文字轉語音)
- 使用 IndexTTS 進行本地端語音合成
- 支援 v1 和 v2 版本 (推薦 v2)
- 串流音訊生成，即時回應
- 自動繁簡轉換
- 支援多種參考音訊

## 安裝

建議使用 `uv`（會自動處理本機 `libs/index-tts` workspace 依賴）：

```bash
uv sync
```

如果需要 dev 依賴：

```bash
uv sync --extra dev
```

仍可用 pip（但必須先安裝本機 `indextts`）：

```bash
pip install -e libs/index-tts
pip install -e .
```

## 設定

複製 `.env.example` 為 `.env` 並填入 LiveKit 設定：

```bash
cp .env.example .env
```

編輯 `.env`：

```
LIVEKIT_URL=wss://your-project.livekit.cloud
LIVEKIT_API_KEY=your-api-key
LIVEKIT_API_SECRET=your-api-secret
```

## 執行

```bash
uv run -m src.main dev
```

## 性能優化

### 模型預載入 (Prewarming)
所有模型 (STT, TTS, VAD) 在 Worker 啟動時預載入，避免首次使用延遲：
- ✅ Silero VAD 預載入
- ✅ FasterWhisper STT 預載入 (large-v3)
- ✅ IndexTTS 預載入 (v2)

### STT 性能優化
- **compute_type**: `float16` (相比 `float32` 快 2-3 倍)
- **beam_size**: `1` (greedy decoding，相比預設 `beam_size=5` 快約 5 倍)
- **預期延遲**: 即時轉譯 (< 1 秒，取決於語音長度)

### TTS 性能優化
- **use_fp16**: `True` (GPU 半精度加速)
- **串流生成**: 即時音訊合成
- **非阻塞推理**: ThreadPoolExecutor 避免阻塞事件循環

## 架構

### STT 流程
```
Audio Frames → StreamAdapter → Silero VAD → FasterWhisperSTT
                                                   ↓
                                    SpeechEvent (FINAL_TRANSCRIPT)
```

### TTS 流程
```
Text → IndexTTSTTS → Stream Generator → Audio Chunks → SynthesizedAudio
                           ↓
                    (繁簡轉換 + Token切分)
```

### 完整對話流程
```
用戶語音 → STT → 文字 → Agent處理 → 回應文字 → TTS → 語音輸出
```

## Agent 回應範例

```python
from livekit.agents import Agent

class VoiceAgent(Agent):
    async def on_user_turn_completed(self, turn_ctx, new_message):
        if new_message and new_message.text_content:
            # 使用 session.say() 進行 TTS 回應
            response_text = f"您剛才說：{new_message.text_content}"
            self.session.say(response_text)
```

## TTS 使用範例

### 基本配置

```python
from src.tts import IndexTTSTTS
from livekit.agents import AgentSession

session = AgentSession(
    tts=IndexTTSTTS(
        version="v2",                    # v1 或 v2
        ref_audio_path="path/to/ref.wav", # 參考音訊
        device="cuda",                    # cpu 或 cuda
        segmentation_method="token",      # token 或 word
    ),
)
```

### TTS 參數說明

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `version` | 模型版本 (v1/v2) | v2 |
| `ref_audio_path` | 參考音訊檔案路徑 (必須) | - |
| `device` | 運算裝置 (cpu/cuda) | cuda |
| `use_fp16` | 是否使用半精度 (GPU 推薦) | True |
| `use_simplification` | 自動繁簡轉換 | True |
| `segmentation_method` | v2 切分方法 (token/word) | token |
| `max_tokens_per_segment` | Token 切分參數 | 68 |
| `pre_speed_factor` | 參考音訊變速倍率 (實驗性) | 1.0 |

### 版本差異

| 特性 | V1 | V2 |
|------|----|----|
| 採樣率 | 24000 Hz | 22050 Hz |
| 切分方法 | 僅手動 | Token/Word 自動 |
| 串流 API | `infer_stream()` | `infer(stream_return=True)` |
| 推薦度 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

## 授權

MIT
