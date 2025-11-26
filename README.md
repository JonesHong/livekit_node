# LiveKit Faster-Whisper STT

LiveKit Agent 整合 Faster-Whisper 的本地端語音轉文字 (STT) 實作。

## 功能

- 使用 Faster-Whisper 進行本地端語音辨識
- 透過 Silero VAD + StreamAdapter 實現偽串流辨識
- 支援多種 Whisper 模型大小 (tiny, base, small, medium, large)
- 支援 CPU 和 CUDA 運算

## 安裝

```bash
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
python -m src.main dev
```

## 架構

```
Audio Frames → StreamAdapter → Silero VAD → FasterWhisperSTT
                                                   ↓
                                    SpeechEvent (FINAL_TRANSCRIPT)
```

## 授權

MIT
