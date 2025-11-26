# IndexTTS LiveKit Agent TTS 實作 TodoList

## 📋 專案概述

基於 LiveKit Agents 框架實作 IndexTTS 本地端文字轉語音 (TTS) 整合。
參考成功的 FasterWhisperSTT 實作經驗，實現串流式音訊生成。

---

## 🔍 關鍵發現與架構決策

### 從 test_streaming.py 分析的 IndexTTS 使用模式

#### 1. **版本差異**
- **V2 (推薦)**:
  - 使用 `IndexTTS2.infer()` 方法
  - 參數: `stream_return=True` 啟用串流
  - 採樣率: 22050 Hz
  - 支援兩種切分方法:
    - `token` 切分 (自動): `max_text_tokens_per_segment=68`
    - `word` 切分 (手動): 需要自行切分文本

- **V1**:
  - 使用 `IndexTTS.infer_stream()` 方法 (需先套用 streaming patch)
  - 採樣率: 24000 Hz
  - 僅支援手動文本切分

**決策**: 優先實作 V2，V1 作為可選後備

#### 2. **音訊格式轉換鏈**
```
Torch Tensor (int16) → NumPy Array → 正規化 float32 → int16 PCM → AudioFrame
```

關鍵代碼 (test_streaming.py:406-408):
```python
audio_np = audio_chunk.cpu().numpy().squeeze()
audio_normalized = audio_np.astype(np.float32) / 32767.0  # 正規化到 [-1, 1]
```

LiveKit 需要:
```python
audio_bytes = (audio_normalized * 32767.0).astype(np.int16).tobytes()
```

#### 3. **串流生成模式**
- 生成器 (Generator) 模式: `for audio_chunk in tts_model.infer(...)`
- 每個 chunk 為獨立音訊片段
- 支援即時播放 (邊生成邊播放)
- 短片段過濾: `if duration < 0.05: continue` (跳過過短片段)

#### 4. **變速處理雙階段策略**
- **階段 1 (預處理)**: 參考音檔加速 `--pre_speed_ref`
  - 作用: 影響 TTS 模型生成速度
  - 實作: 使用 pyrubberband 或 librosa time stretch
  - 時機: 模型推理前

- **階段 2 (後處理)**: 播放加速 `--speed`
  - 作用: DSP 處理已生成音訊
  - 實作: 同樣使用 time stretch
  - 時機: 音訊送入播放器前

**決策**: LiveKit TTS 實作階段 1 (讓 Agent 控制語速)，階段 2 可作為可選功能

#### 5. **多執行緒架構**
- 主執行緒: TTS 生成 (異步生成器)
- 播放執行緒: AudioPlayer (test_streaming.py:122-180)
- 通訊機制: `queue.Queue` + threading.Event

**決策**: LiveKit 框架已處理音訊播放，我們只需專注生成

---

## 📁 專案結構

```
livekit_node/
├── src/
│   ├── stt/
│   │   └── faster_whisper_stt.py  # ✅ 已完成 (參考範例)
│   └── tts/
│       ├── __init__.py             # 📝 待建立
│       └── index_tts.py            # 📝 待建立 (核心實作)
├── tests/
│   └── test_index_tts.py           # 📝 待建立
├── libs/
│   └── index-tts/                  # ✅ 已存在 (IndexTTS 原始庫)
├── pyproject.toml                  # 📝 需更新依賴
├── README.md                       # 📝 需更新
└── .env                            # ✅ 已存在
```

---

## ✅ 實作步驟

### **階段 1: 環境準備與依賴安裝** (15 分鐘)

#### Task 1.1: 更新 `pyproject.toml` 依賴
```toml
dependencies = [
    # 現有依賴
    "livekit-agents>=0.12.0",
    "livekit-plugins-silero>=0.7.0",
    "faster-whisper>=1.0.0",
    "numpy>=1.24.0",
    "python-dotenv>=1.0.0",

    # 新增 IndexTTS 依賴
    "torch>=2.0.0",
    "pyrubberband>=0.3.0",  # 可選: 語速控制
    "librosa>=0.10.0",      # 可選: 音訊處理
    "opencc-python-reimplemented>=0.1.7",  # 繁簡轉換
]
```

**驗證點**:
- `pip install -e .` 無錯誤
- `python -c "import torch; from indextts.infer_v2 import IndexTTS2"` 成功

---

### **階段 2: 核心 TTS 類別實作** (60 分鐘)

#### Task 2.1: 建立 `src/tts/__init__.py`
```python
"""IndexTTS integration for LiveKit Agents."""
from .index_tts import IndexTTSTTS

__all__ = ["IndexTTSTTS"]
```

#### Task 2.2: 實作 `src/tts/index_tts.py` - 基礎結構

**參考**: FasterWhisperSTT 的成功模式

```python
"""
IndexTTS 文字轉語音實作

此模組展示如何將 IndexTTS (v1/v2) 整合到 LiveKit Agent TTS 框架。
使用串流生成器模式實現即時音訊合成。
"""

import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Optional, AsyncIterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from livekit.agents import tts
from livekit import rtc

logger = logging.getLogger(__name__)


class IndexTTSTTS(tts.TTS):
    """
    IndexTTS 本地端 TTS 實作。

    特性:
    1. 支援 v1 和 v2 版本 (預設 v2)
    2. 串流音訊生成 (streaming=True)
    3. 懶加載模型 (首次呼叫時載入)
    4. 非阻塞推理 (使用 ThreadPoolExecutor)
    5. 自動繁簡轉換 (可選)
    """

    def __init__(
        self,
        *,
        version: str = "v2",              # "v1" 或 "v2"
        model_dir: Optional[str] = None,  # 模型路徑
        ref_audio_path: str,               # 參考音訊路徑 (必須)
        device: str = "cuda",              # "cpu" 或 "cuda"
        use_fp16: bool = True,             # 是否使用半精度
        use_simplification: bool = True,   # 自動繁簡轉換
        segmentation_method: str = "token", # v2: "token" 或 "word"
        max_tokens_per_segment: int = 68,  # token 切分參數
        pre_speed_factor: float = 1.0,     # 參考音檔變速 (1.0 = 不變速)
    ):
        # 版本驗證
        if version not in ["v1", "v2"]:
            raise ValueError(f"Unsupported version: {version}")

        # 採樣率依版本決定
        sample_rate = 22050 if version == "v2" else 24000

        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=True  # 支援串流
            ),
            sample_rate=sample_rate,
            num_channels=1  # 單聲道
        )

        # 配置參數
        self._version = version
        self._model_dir = model_dir
        self._ref_audio_path = ref_audio_path
        self._device = device
        self._use_fp16 = use_fp16
        self._use_simplification = use_simplification
        self._segmentation_method = segmentation_method
        self._max_tokens = max_tokens_per_segment
        self._pre_speed_factor = pre_speed_factor

        # 懶加載模型 (參考 FasterWhisperSTT 模式)
        self._model = None
        self._executor = ThreadPoolExecutor(max_workers=1)

        # 繁簡轉換器 (懶加載)
        self._cc = None

        logger.info(
            f"IndexTTSTTS initialized: version={version}, "
            f"sample_rate={sample_rate}, device={device}"
        )

    @property
    def label(self) -> str:
        return f"index-tts-{self._version}"

    def _ensure_model(self):
        """懶加載模型 (僅在首次呼叫時載入)"""
        if self._model is not None:
            return self._model

        logger.info("Loading IndexTTS model (first call)...")

        # 設定 IndexTTS 路徑
        index_tts_dir = Path(__file__).parent.parent.parent / "libs" / "index-tts"
        sys.path.append(str(index_tts_dir))
        sys.path.append(str(index_tts_dir / "indextts"))

        if self._version == "v2":
            from indextts.infer_v2 import IndexTTS2

            model_dir = self._model_dir or str(index_tts_dir / "checkpoints_v2")
            config_path = str(Path(model_dir) / "config.yaml")

            self._model = IndexTTS2(
                cfg_path=config_path,
                model_dir=model_dir,
                use_fp16=self._use_fp16,
                use_cuda_kernel=False,
                use_deepspeed=False,
                use_accel=False,
                use_torch_compile=False
            )
        else:  # v1
            from indextts.infer import IndexTTS
            from indextts.infer_streaming_patch import add_streaming_to_indextts

            model_dir = self._model_dir or str(index_tts_dir / "checkpoints_v1.5")
            config_path = str(Path(model_dir) / "config.yaml")

            self._model = IndexTTS(
                model_dir=model_dir,
                cfg_path=config_path,
                use_fp16=self._use_fp16,
                use_cuda_kernel=False
            )
            self._model = add_streaming_to_indextts(self._model)

        logger.info("IndexTTS model loaded successfully")
        return self._model

    def _ensure_opencc(self):
        """懶加載繁簡轉換器"""
        if self._cc is None and self._use_simplification:
            from opencc import OpenCC
            self._cc = OpenCC('t2s')
        return self._cc

    def _convert_text(self, text: str) -> str:
        """文本預處理 (繁簡轉換)"""
        if self._use_simplification:
            cc = self._ensure_opencc()
            return cc.convert(text)
        return text

    def _process_ref_audio_speed(self) -> str:
        """
        處理參考音訊變速 (階段 1: 預處理)

        如果 pre_speed_factor != 1.0，則:
        1. 讀取原始參考音訊
        2. 使用 time stretch 變速
        3. 儲存到臨時檔案
        4. 返回臨時檔案路徑

        Returns:
            實際使用的參考音訊路徑
        """
        # TODO: 實作變速邏輯 (可選功能)
        # 目前直接返回原始路徑
        return self._ref_audio_path

    def stream(self) -> "IndexTTSSynthesizeStream":
        """建立串流合成 stream"""
        return IndexTTSSynthesizeStream(self)


class IndexTTSSynthesizeStream(tts.SynthesizeStream):
    """
    IndexTTS 串流合成實作。

    工作流程:
    1. push_text: 接收文本並加入緩衝區
    2. flush: 觸發 TTS 生成 (主要邏輯)
    3. end_input: 標記輸入結束
    4. aclose: 關閉並清理資源
    """

    def __init__(self, tts_instance: IndexTTSTTS):
        super().__init__()
        self._tts = tts_instance
        self._buffer = []  # 文本緩衝區
        self._closed = False
        self._segment_counter = 0

    async def push_text(self, text: str):
        """
        接收要合成的文字。

        策略: 累積文本到緩衝區，等待 flush() 觸發生成。
        """
        if self._closed:
            logger.warning("Cannot push text to closed stream")
            return

        if not text.strip():
            return

        self._buffer.append(text)
        logger.debug(f"Buffered text: {text[:50]}...")

    async def flush(self):
        """
        處理緩衝的文字並生成音訊。

        這是核心方法，會:
        1. 合併緩衝區文本
        2. 調用 IndexTTS 生成音訊
        3. 轉換格式並發送 SynthesizedAudio 事件
        """
        if self._closed or not self._buffer:
            return

        # 合併文本
        full_text = " ".join(self._buffer)
        self._buffer.clear()

        logger.info(f"Flushing TTS: {len(full_text)} chars")

        # 文本預處理
        processed_text = self._tts._convert_text(full_text)

        # 確保模型已載入
        model = self._tts._ensure_model()

        # 準備參考音訊
        ref_audio_path = self._tts._process_ref_audio_speed()

        # 非阻塞生成 (關鍵: 使用 run_in_executor)
        loop = asyncio.get_running_loop()

        # 建立生成器
        if self._tts._version == "v2":
            generator = await loop.run_in_executor(
                self._tts._executor,
                lambda: self._create_v2_generator(model, ref_audio_path, processed_text)
            )
        else:
            generator = await loop.run_in_executor(
                self._tts._executor,
                lambda: model.infer_stream(ref_audio_path, processed_text, verbose=False)
            )

        # 迭代音訊片段
        chunk_id = 0
        async for audio_chunk in self._iterate_generator(generator):
            if self._closed:
                break

            chunk_id += 1

            # 轉換格式: Tensor → NumPy → int16 PCM
            audio_data = self._convert_audio_chunk(audio_chunk)

            if audio_data is None or len(audio_data) < 100:
                continue  # 跳過過短片段

            # 建立 AudioFrame
            frame = rtc.AudioFrame(
                data=audio_data,
                sample_rate=self._tts.sample_rate,
                num_channels=1,
                samples_per_channel=len(audio_data) // 2  # 16-bit = 2 bytes
            )

            # 發送合成音訊事件
            synthesized = tts.SynthesizedAudio(
                frame=frame,
                request_id=f"{self._segment_counter}",
                segment_id=f"{self._segment_counter}_{chunk_id}",
                delta_text="",  # IndexTTS 不提供對應文本
                is_final=False
            )

            self._event_ch.send_nowait(synthesized)
            logger.debug(f"Sent audio chunk {chunk_id}: {len(audio_data)} bytes")

        # 發送最終片段標記
        self._segment_counter += 1

    def _create_v2_generator(self, model, ref_audio_path: str, text: str):
        """建立 V2 生成器 (在執行緒池中呼叫)"""
        kwargs = {
            "spk_audio_prompt": ref_audio_path,
            "text": text,
            "output_path": None,
            "stream_return": True,
            "interval_silence": 150,
            "verbose": False,
            "use_emo_text": False,
            "emo_vector": None
        }

        if self._tts._segmentation_method == "token":
            kwargs["max_text_tokens_per_segment"] = self._tts._max_tokens

        return model.infer(**kwargs)

    async def _iterate_generator(self, generator):
        """將同步生成器轉為異步迭代器"""
        loop = asyncio.get_running_loop()

        while True:
            try:
                # 在執行緒池中獲取下一個片段
                chunk = await loop.run_in_executor(
                    self._tts._executor,
                    lambda: next(generator)
                )
                yield chunk
            except StopIteration:
                break
            except Exception as e:
                logger.error(f"Error in TTS generation: {e}")
                break

    def _convert_audio_chunk(self, audio_chunk) -> Optional[bytes]:
        """
        轉換音訊格式: Torch Tensor → int16 PCM bytes

        參考 test_streaming.py:406-408
        """
        try:
            # 處理列表格式
            if isinstance(audio_chunk, list):
                if len(audio_chunk) == 0:
                    return None
                audio_chunk = torch.cat(audio_chunk, dim=-1)

            # Tensor → NumPy
            audio_np = audio_chunk.cpu().numpy().squeeze()

            # 正規化到 [-1, 1]
            audio_normalized = audio_np.astype(np.float32) / 32767.0

            # 轉回 int16 PCM
            audio_int16 = (audio_normalized * 32767.0).astype(np.int16)

            return audio_int16.tobytes()

        except Exception as e:
            logger.error(f"Audio conversion failed: {e}")
            return None

    async def end_input(self):
        """標記輸入結束"""
        logger.debug("End of input")

    async def aclose(self):
        """關閉 stream 並清理資源"""
        self._closed = True
        self._buffer.clear()
        logger.debug("Stream closed")
```

**驗證點**:
- 代碼無語法錯誤
- 可以 import: `from src.tts import IndexTTSTTS`
- 結構參考 FasterWhisperSTT 成功模式

---

### **階段 3: Agent 整合測試** (30 分鐘)

#### Task 3.1: 更新 `src/main.py` 加入 TTS

```python
from src.tts import IndexTTSTTS

# 在 entrypoint() 中
session = AgentSession(
    stt=FasterWhisperSTT(...),
    vad=silero.VAD.load(...),
    tts=IndexTTSTTS(
        version="v2",
        ref_audio_path="libs/index-tts/examples/Joneshong.wav",
        device="cuda",
        use_fp16=True,
    ),
)
```

#### Task 3.2: 修改 `VoiceAgent` 加入語音回應

```python
class VoiceAgent(Agent):
    async def on_user_turn_completed(self, turn_ctx, new_message):
        if new_message and new_message.text_content:
            logger.info(f"User said: {new_message.text_content}")

            # 簡單回應測試
            response_text = f"您剛才說: {new_message.text_content}"
            await self.say(response_text)
```

**驗證點**:
- `python -m src.main dev` 啟動無錯誤
- 模型懶加載成功 (首次語音輸入時載入)
- 能夠接收語音並回應語音

---

### **階段 4: 單元測試** (20 分鐘)

#### Task 4.1: 建立 `tests/test_index_tts.py`

```python
"""IndexTTSTTS 單元測試"""
import pytest
import asyncio
from src.tts import IndexTTSTTS


@pytest.mark.asyncio
async def test_initialization():
    """測試初始化"""
    tts = IndexTTSTTS(
        version="v2",
        ref_audio_path="libs/index-tts/examples/voice_03.wav",
        device="cpu",  # CI 環境使用 CPU
    )
    assert tts.label == "index-tts-v2"
    assert tts.sample_rate == 22050


@pytest.mark.asyncio
async def test_stream_creation():
    """測試串流建立"""
    tts = IndexTTSTTS(
        version="v2",
        ref_audio_path="libs/index-tts/examples/voice_03.wav",
        device="cpu",
    )
    stream = tts.stream()
    assert stream is not None
    await stream.aclose()


@pytest.mark.asyncio
async def test_text_conversion():
    """測試繁簡轉換"""
    tts = IndexTTSTTS(
        version="v2",
        ref_audio_path="libs/index-tts/examples/voice_03.wav",
        use_simplification=True,
    )
    result = tts._convert_text("測試繁體中文")
    assert result is not None  # OpenCC 可能需要安裝


@pytest.mark.asyncio
async def test_audio_generation():
    """測試音訊生成 (需要模型)"""
    tts = IndexTTSTTS(
        version="v2",
        ref_audio_path="libs/index-tts/examples/voice_03.wav",
        device="cpu",
    )

    stream = tts.stream()

    # 收集生成的音訊
    audio_chunks = []

    async def collect_audio():
        async for event in stream:
            audio_chunks.append(event)

    # 啟動收集任務
    collect_task = asyncio.create_task(collect_audio())

    # 推送文本
    await stream.push_text("你好，這是測試。")
    await stream.flush()
    await stream.end_input()
    await stream.aclose()

    # 等待收集完成
    await collect_task

    assert len(audio_chunks) > 0, "Should generate at least one audio chunk"
```

**驗證點**:
- `pytest tests/test_index_tts.py` 通過
- 至少通過基礎初始化測試

---

### **階段 5: 文檔與優化** (15 分鐘)

#### Task 5.1: 更新 `README.md`

```markdown
## TTS 整合

使用 IndexTTS 進行本地端語音合成:

```python
from src.tts import IndexTTSTTS

session = AgentSession(
    tts=IndexTTSTTS(
        version="v2",                    # v1 或 v2
        ref_audio_path="path/to/ref.wav", # 參考音訊
        device="cuda",                    # cpu 或 cuda
        segmentation_method="token",      # token 或 word
    ),
)
```

### 參數說明

- `version`: 模型版本 (v1/v2)
- `ref_audio_path`: 參考音訊檔案路徑 (必須)
- `device`: 運算裝置
- `use_fp16`: 是否使用半精度 (GPU 推薦)
- `segmentation_method`: v2 切分方法
- `pre_speed_factor`: 參考音訊變速倍率 (實驗性)
```

#### Task 5.2: 效能優化檢查清單

- [ ] 模型懶加載 (首次呼叫時載入)
- [ ] ThreadPoolExecutor 非阻塞推理
- [ ] 過短片段過濾 (< 0.05s)
- [ ] 記憶體管理 (清理緩衝區)
- [ ] 例外處理完整
- [ ] 日誌記錄清晰

---

## 🎯 實作重點與注意事項

### ✅ 從 FasterWhisperSTT 學到的成功經驗

1. **懶加載模式**
   ```python
   self._model = None  # 初始化時不載入

   def _ensure_model(self):
       if self._model is not None:
           return self._model
       # 載入模型...
   ```

2. **非阻塞推理**
   ```python
   loop = asyncio.get_running_loop()
   result = await loop.run_in_executor(self._executor, blocking_function)
   ```

3. **清晰的日誌**
   ```python
   logger.info("Model loaded successfully")
   logger.debug(f"Generated chunk: {len(data)} bytes")
   ```

### ⚠️ IndexTTS 特殊注意事項

1. **音訊格式轉換**
   - IndexTTS 輸出: `torch.Tensor` (int16 範圍)
   - LiveKit 需要: `bytes` (int16 PCM)
   - 中間步驟: 正規化到 `[-1, 1]` 然後還原

2. **版本差異處理**
   - V2: `infer(stream_return=True)` + token/word 切分
   - V1: `infer_stream()` + 需要 streaming patch
   - 建議優先實作 V2

3. **參考音訊管理**
   - 必須存在且可讀取
   - 建議在初始化時驗證路徑
   - 變速功能可選實作

4. **文本切分策略**
   - Token 切分: 自動 (推薦)
   - Word 切分: 需手動實作 `split_text_smart()`
   - 影響串流延遲和音訊質量

### 🐛 潛在問題與解決方案

#### 問題 1: 模型載入過慢
**原因**: IndexTTS 模型較大 (~1-2GB)
**解決**:
- 使用 prewarm 函數預載入
- 顯示載入進度
- 考慮使用小模型測試

#### 問題 2: 記憶體洩漏
**原因**: Torch 模型未正確清理
**解決**:
- 在 `aclose()` 中清理緩衝區
- 定期呼叫 `torch.cuda.empty_cache()`
- 限制同時處理的文本數量

#### 問題 3: 音訊播放卡頓
**原因**: 生成速度 < 播放速度
**解決**:
- 調整 `max_tokens_per_segment` (減少可提升速度)
- 使用 GPU + FP16
- 考慮預生成緩衝

#### 問題 4: 繁簡轉換錯誤
**原因**: OpenCC 未安裝或配置錯誤
**解決**:
- 加入 try-except 處理
- 提供降級方案 (不轉換)
- 在初始化時檢查依賴

---

## 📊 驗收標準

### 功能驗收
- [ ] 可以初始化 IndexTTSTTS (v2)
- [ ] 可以建立 SynthesizeStream
- [ ] 接收文本並生成音訊
- [ ] 音訊格式正確 (int16 PCM, 22050 Hz)
- [ ] 串流模式正常運作
- [ ] 與 Agent 整合無錯誤

### 效能驗收
- [ ] 首次回應延遲 < 3s (GPU)
- [ ] 生成速度 > 1.0x (實時)
- [ ] 記憶體使用穩定 (無洩漏)
- [ ] CPU/GPU 使用率合理

### 代碼品質
- [ ] 遵循 FasterWhisperSTT 代碼風格
- [ ] 完整的錯誤處理
- [ ] 清晰的日誌記錄
- [ ] 完整的註解說明

---

## 🚀 後續優化方向

### Phase 2: 進階功能 (可選)
- [ ] V1 版本支援
- [ ] 參考音訊變速功能
- [ ] Word 切分模式
- [ ] 多參考音訊切換
- [ ] 情緒向量支援

### Phase 3: 效能優化
- [ ] 模型量化 (減少記憶體)
- [ ] 批次處理優化
- [ ] 音訊緩衝池
- [ ] CUDA kernel 優化

### Phase 4: 生產就緒
- [ ] 完整單元測試覆蓋
- [ ] 整合測試 (E2E)
- [ ] 效能基準測試
- [ ] 監控和告警
- [ ] Docker 容器化

---

## 📚 參考資源

- **成功案例**: `src/stt/faster_whisper_stt.py` (FasterWhisperSTT)
- **IndexTTS 使用範例**: `libs/index-tts/test_streaming.py`
- **LiveKit TTS 規格**: `LIVEKIT_CUSTOM_STT_TTS_SPEC.md` (第 3 節)
- **LiveKit Agents 文件**: https://docs.livekit.io/agents

---

## ⏱️ 預估時間

| 階段 | 預估時間 | 累計時間 |
|------|---------|---------|
| 階段 1: 環境準備 | 15 分鐘 | 15 分鐘 |
| 階段 2: 核心實作 | 60 分鐘 | 75 分鐘 |
| 階段 3: Agent 整合 | 30 分鐘 | 105 分鐘 |
| 階段 4: 單元測試 | 20 分鐘 | 125 分鐘 |
| 階段 5: 文檔優化 | 15 分鐘 | 140 分鐘 |

**總計**: ~2.5 小時 (首次實作)

---

## ✨ 結論

本 TodoList 基於成功的 FasterWhisperSTT 實作經驗，並深入分析 IndexTTS 的使用模式。
核心策略是「簡單、可靠、可擴展」，優先實作 V2 版本的基礎功能，然後逐步優化。

關鍵成功因素:
1. ✅ 參考成功案例 (FasterWhisperSTT)
2. ✅ 理解 IndexTTS 串流模式 (test_streaming.py)
3. ✅ 遵循 LiveKit TTS 規範
4. ✅ 階段性驗證，降低風險

準備好了嗎？讓我們開始實作！🚀
