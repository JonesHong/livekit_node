"""
IndexTTS 文字轉語音實作

此模組展示如何將 IndexTTS (v1/v2) 整合到 LiveKit Agent TTS 框架。
使用串流生成器模式實現即時音訊合成。
"""

# ==================== 1. 環境初始化 (使用 runtime_setup) ====================
import sys
import os
from pathlib import Path

# 載入 runtime_setup 來設定 FFmpeg 和環境變數
index_tts_dir = Path(__file__).parent.parent.parent / "libs" / "index-tts"
sys.path.insert(0, str(index_tts_dir))

import runtime_setup
env_paths = runtime_setup.initialize(str(index_tts_dir / "__init__.py"))
INDEX_TTS_DIR = env_paths["INDEX_TTS_DIR"]

# 設定 Python Path
sys.path.append(INDEX_TTS_DIR)
sys.path.append(os.path.join(INDEX_TTS_DIR, "indextts"))

# ==================== 2. 標準導入 ====================
import asyncio
import logging
from typing import Optional, AsyncIterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch  # 必須在 runtime_setup 之後導入
from livekit.agents import tts, DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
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

        # 參考音訊驗證
        if not os.path.exists(ref_audio_path):
            raise FileNotFoundError(f"Reference audio not found: {ref_audio_path}")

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
            f"sample_rate={sample_rate}, device={device}, ref_audio={os.path.basename(ref_audio_path)}"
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
        sys.path.insert(0, str(index_tts_dir))
        sys.path.insert(0, str(index_tts_dir / "indextts"))

        if self._version == "v2":
            from indextts.infer_v2 import IndexTTS2

            model_dir = self._model_dir or str(index_tts_dir / "checkpoints_v2")
            config_path = str(Path(model_dir) / "config.yaml")

            if not os.path.exists(config_path):
                raise FileNotFoundError(f"Config file not found: {config_path}")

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

            if not os.path.exists(config_path):
                raise FileNotFoundError(f"Config file not found: {config_path}")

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

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> "IndexTTSSynthesizeStream":
        """建立串流合成 stream"""
        return IndexTTSSynthesizeStream(self, conn_options=conn_options)

    def synthesize(self, text: str) -> "ChunkedStream":
        """
        同步合成方法 (LiveKit TTS 介面要求)

        Note: 此方法為相容性實作，實際串流生成由 stream() 方法處理
        """
        # 建立 stream 並返回
        return self.stream()


class IndexTTSSynthesizeStream(tts.SynthesizeStream):
    """
    IndexTTS 串流合成實作。

    工作流程:
    1. push_text: 接收文本並加入緩衝區
    2. flush: 觸發 TTS 生成 (主要邏輯)
    3. end_input: 標記輸入結束
    4. aclose: 關閉並清理資源
    """

    def __init__(
        self,
        tts_instance: IndexTTSTTS,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ):
        super().__init__(tts=tts_instance, conn_options=conn_options)
        self._tts = tts_instance
        self._buffer = []  # 文本緩衝區
        self._closed = False
        self._segment_counter = 0

    def push_text(self, text: str):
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

        # 建立生成器 (在執行緒池中執行)
        def create_generator():
            if self._tts._version == "v2":
                return self._create_v2_generator(model, ref_audio_path, processed_text)
            else:
                return model.infer_stream(ref_audio_path, processed_text, verbose=False)

        generator = await loop.run_in_executor(
            self._tts._executor,
            create_generator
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
                logger.error(f"Error in TTS generation: {e}", exc_info=True)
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
            logger.error(f"Audio conversion failed: {e}", exc_info=True)
            return None

    def end_input(self):
        """標記輸入結束"""
        logger.debug("End of input")

    async def aclose(self):
        """關閉 stream 並清理資源"""
        self._closed = True
        self._buffer.clear()
        logger.debug("Stream closed")

    async def _run(self):
        """
        SynthesizeStream 的主迴圈 (抽象方法實作)

        Note: IndexTTS 使用主動推送模式 (push_text + flush)，
        不需要背景迴圈，所以這個方法為空實作
        """
        pass
