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
        version: str = "v1",                        # "v1" 或 "v2" (預設使用 v1.5 以獲得更快速度)
        model_dir: Optional[str] = None,            # 模型路徑
        ref_audio_path: str,                        # 參考音訊路徑 (必須)
        device: str = "cuda",                       # "cpu" 或 "cuda"
        use_fp16: bool = True,                      # 是否使用半精度
        use_simplification: bool = True,            # 自動繁簡轉換
        segmentation_method: str = "token",         # "token" 或 "word" (v2 專用)
        max_text_tokens_per_segment: int = 25,      # 統一參數名稱 (v1/v2 通用)
        pre_speed_factor: float = 1.0,              # [預處理] 參考音檔加速倍率 (TTS生成前先加速參考音檔)
        post_speed_factor: float = 1.0,             # [後處理] 播放加速倍率 (生成後才加速音頻)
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
        self._max_text_tokens_per_segment = max_text_tokens_per_segment  # 統一參數名稱
        self._pre_speed_factor = pre_speed_factor
        self._post_speed_factor = post_speed_factor

        # 懶加載模型 (參考 FasterWhisperSTT 模式)
        self._model = None
        self._executor = ThreadPoolExecutor(max_workers=1)

        # 繁簡轉換器 (懶加載)
        self._cc = None

        # 預處理後的參考音檔路徑 (如果有變速則為臨時檔案)
        self._processed_ref_audio_path = None
        self._temp_ref_file = None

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

    def _apply_time_stretch(self, audio: np.ndarray, sample_rate: int, speed_factor: float) -> np.ndarray:
        """
        音訊變速處理 (統一的 time stretch 實作)

        Args:
            audio: 音訊數據 (NumPy array, float32 or int16)
            sample_rate: 採樣率
            speed_factor: 變速倍率 (>1.0 加速, <1.0 減速)

        Returns:
            變速後的音訊數據 (保持輸入格式)
        """
        if abs(speed_factor - 1.0) < 0.01:
            return audio  # 不需要變速

        try:
            # 確保是 float32 格式
            input_dtype = audio.dtype
            if input_dtype == np.int16:
                audio_float = audio.astype(np.float32) / 32767.0
            else:
                audio_float = audio.astype(np.float32)

            # 優先使用 pyrubberband (音質更好)
            try:
                import pyrubberband as pyrb
                audio_stretched = pyrb.time_stretch(
                    audio_float,
                    sample_rate,
                    speed_factor,
                    rbargs={'-c': 6}  # Crispness 6 for speech
                )
            except ImportError:
                # 降級使用 librosa
                import librosa
                audio_stretched = librosa.effects.time_stretch(
                    audio_float,
                    rate=speed_factor
                )

            # 轉換回原始格式
            if input_dtype == np.int16:
                return np.clip(audio_stretched * 32767.0, -32767.0, 32767.0).astype(np.int16)
            else:
                return audio_stretched.astype(input_dtype)

        except Exception as e:
            logger.warning(f"Time stretch failed (factor={speed_factor}): {e}, using original audio")
            return audio

    def _process_ref_audio_speed(self) -> str:
        """
        處理參考音訊變速 (階段 1: 預處理)

        如果 pre_speed_factor != 1.0，則:
        1. 讀取原始參考音訊
        2. 使用統一的 time stretch 方法變速
        3. 儲存到臨時檔案
        4. 返回臨時檔案路徑

        Returns:
            實際使用的參考音訊路徑
        """
        # 如果已經處理過，直接返回
        if self._processed_ref_audio_path is not None:
            return self._processed_ref_audio_path

        # 如果不需要變速，直接返回原始路徑
        if abs(self._pre_speed_factor - 1.0) < 0.01:
            self._processed_ref_audio_path = self._ref_audio_path
            return self._ref_audio_path

        logger.info(f"Applying pre-speed factor {self._pre_speed_factor}x to reference audio...")

        try:
            import tempfile
            import soundfile as sf

            # 1. 讀取原始參考音檔
            audio, sample_rate = sf.read(self._ref_audio_path)
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)  # 轉單聲道

            # 2. 使用統一的變速方法
            audio_fast = self._apply_time_stretch(audio, sample_rate, self._pre_speed_factor)

            # 3. 寫入暫存檔 (delete=False 讓 TTS 可以讀取)
            tf = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            sf.write(tf.name, audio_fast, sample_rate)
            tf.close()

            self._temp_ref_file = tf
            self._processed_ref_audio_path = tf.name

            logger.info(f"Pre-speed processing complete: {tf.name}")
            return tf.name

        except Exception as e:
            logger.error(f"Pre-speed processing failed: {e}", exc_info=True)
            # 如果失敗，回退到原始音檔
            self._processed_ref_audio_path = self._ref_audio_path
            return self._ref_audio_path

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> "IndexTTSSynthesizeStream":
        """建立串流合成 stream"""
        return IndexTTSSynthesizeStream(self, conn_options=conn_options)

    def synthesize(self, text: str) -> "ChunkedStream":
        """
        同步合成方法 (LiveKit TTS 介面要求)

        直接使用 IndexTTS 串流生成（無需 StreamAdapter）
        IndexTTS v2 會自動處理 token 分段（max_tokens_per_segment=68）
        """
        # 創建一個 stream 實例
        stream = self.stream()
        # 推送文本並標記結束（一次性處理）
        stream.push_text(text)
        stream.end_input()
        # 返回 stream（它是 ChunkedStream 的子類）
        return stream

    async def aclose(self) -> None:
        """清理資源，包括臨時參考音檔"""
        # 清理暫存檔
        if self._temp_ref_file is not None:
            try:
                if not self._temp_ref_file.closed:
                    self._temp_ref_file.close()

                if os.path.exists(self._temp_ref_file.name):
                    os.remove(self._temp_ref_file.name)
                    logger.info(f"Cleaned up temporary reference audio: {self._temp_ref_file.name}")
            except Exception as e:
                logger.warning(f"Failed to clean up temporary file: {e}")
            finally:
                self._temp_ref_file = None
                self._processed_ref_audio_path = None

        # 關閉執行緒池
        if self._executor:
            self._executor.shutdown(wait=True)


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
        接收要合成的文字（LiveKit TTS 介面方法）

        重要：此方法由 LiveKit 框架調用，我們不應直接使用。
        在新的實作中，文本會自動通過 _input_ch 傳遞到 _run()。
        """
        # 這個方法由父類 SynthesizeStream 處理（tts.py:367-378）
        # 父類會將文本發送到 _input_ch，我們的 _run() 從那裡讀取
        self._mark_started()  # 標記開始時間（用於 metrics）
        super().push_text(text)  # 調用父類實作
        logger.debug(f"Text pushed to input channel: {text[:50]}...")

    async def _process_and_synthesize(self):
        """
        處理緩衝的文字並生成音訊（內部方法）

        這是核心方法，由 _run() 調用，會:
        1. 合併緩衝區文本
        2. 調用 IndexTTS 生成音訊
        3. 轉換格式並發送 SynthesizedAudio 事件到 _event_ch

        注意：每次調用處理一個段（segment）
        """
        if self._closed or not self._buffer:
            logger.debug("Processing skipped: stream closed or no buffered text")
            return

        # 合併文本
        full_text = " ".join(self._buffer)
        self._buffer.clear()

        logger.info(f"Processing TTS segment {self._segment_counter + 1}: {len(full_text)} chars")

        # 文本預處理
        processed_text = self._tts._convert_text(full_text)

        # 確保模型已載入
        model = self._tts._ensure_model()

        # 準備參考音訊
        ref_audio_path = self._tts._process_ref_audio_speed()

        # 非阻塞生成 (關鍵: 在執行緒池中創建生成器，但不等待完成)
        loop = asyncio.get_running_loop()

        # 建立生成器 (統一方法)
        generator = self._create_generator(model, ref_audio_path, processed_text)

        # 迭代音訊片段並直接發送
        chunk_id = 0
        import time
        last_chunk_time = time.time()
        
        async for audio_chunk in self._iterate_generator(generator):
            if self._closed:
                break

            chunk_id += 1
            current_time = time.time()
            time_since_last = current_time - last_chunk_time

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
            # 注意：StreamAdapter 會處理 is_final，這裡我們只需發送數據
            synthesized = tts.SynthesizedAudio(
                frame=frame,
                request_id=f"{self._segment_counter}",
                segment_id=f"{self._segment_counter}_{chunk_id}",
                delta_text="",
                is_final=False
            )
            
            self._event_ch.send_nowait(synthesized)
            logger.debug(
                f"Sent audio chunk {chunk_id}: {len(audio_data)} bytes "
                f"(gap: {time_since_last:.2f}s)"
            )
            last_chunk_time = current_time

        # 發送最終片段標記 (StreamAdapter 可能需要這個來知道流何時結束)
        self._segment_counter += 1
        logger.info(f"Completed sending audio frames for segment {self._segment_counter}")

    def _create_generator(self, model, ref_audio_path: str, text: str):
        """
        建立 TTS 生成器 (V1/V2 統一介面)

        Args:
            model: IndexTTS 模型實例
            ref_audio_path: 參考音檔路徑
            text: 待合成文字

        Returns:
            生成器物件
        """
        if self._tts._version == "v2":
            # V2 使用 infer() 方法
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

            # 統一使用 max_text_tokens_per_segment 參數
            if self._tts._segmentation_method == "token":
                kwargs["max_text_tokens_per_segment"] = self._tts._max_text_tokens_per_segment

            return model.infer(**kwargs)
        else:
            # V1 使用 infer_stream() 方法
            return model.infer_stream(
                ref_audio_path,
                text,
                verbose=True,
                max_text_tokens_per_segment=self._tts._max_text_tokens_per_segment
            )

    async def _iterate_generator(self, generator):
        """將同步生成器轉為異步迭代器"""
        loop = asyncio.get_running_loop()

        def safe_next(gen):
            """安全的 next() 包裝，避免 StopIteration 傳遞到 Future"""
            try:
                return next(gen)
            except StopIteration:
                return None  # 返回 None 表示結束

        while True:
            try:
                # 在執行緒池中獲取下一個片段
                chunk = await loop.run_in_executor(
                    self._tts._executor,
                    safe_next,
                    generator
                )
                
                # None 表示生成器已結束
                if chunk is None:
                    break
                    
                yield chunk
            except Exception as e:
                logger.error(f"Error in TTS generation: {e}", exc_info=True)
                break

    def _convert_audio_chunk(self, audio_chunk) -> Optional[bytes]:
        """
        轉換音訊格式: Torch Tensor → int16 PCM bytes

        包含後處理變速 (如果 post_speed_factor != 1.0)

        Index TTS 輸出格式：
        - v1/v2: torch.clamp(32767 * wav, -32767.0, 32767.0) (已經是 int16 範圍)
        - 所以直接轉換為 int16 即可，不需要再次正規化
        """
        try:
            # 處理列表格式
            if isinstance(audio_chunk, list):
                if len(audio_chunk) == 0:
                    return None
                audio_chunk = torch.cat(audio_chunk, dim=-1)

            # Tensor → NumPy (int16 範圍)
            audio_np = audio_chunk.cpu().numpy().squeeze().astype(np.int16)

            # [後處理] 播放加速 (使用統一的變速方法)
            audio_np = self._tts._apply_time_stretch(
                audio_np,
                self._tts.sample_rate,
                self._tts._post_speed_factor
            )

            return audio_np.tobytes()

        except Exception as e:
            logger.error(f"Audio conversion failed: {e}", exc_info=True)
            return None

    def end_input(self):
        """
        標記輸入結束（LiveKit TTS 介面方法）

        此方法由父類 SynthesizeStream 處理（tts.py:390-393）
        父類會執行 flush() 並關閉 _input_ch，觸發 _run() 完成處理
        """
        # 不需要額外的 _input_ended 標誌
        # 父類會調用 flush() 並關閉 _input_ch
        # 我們的 _run() 會從 _input_ch 的關閉狀態知道輸入已結束
        super().end_input()  # 調用父類實作
        logger.debug("End of input signal sent to input channel")

    async def aclose(self):
        """關閉 stream 並清理資源"""
        self._closed = True
        self._buffer.clear()
        logger.debug("Stream closed")

    async def _run(self):
        """
        SynthesizeStream 的主迴圈 (抽象方法實作)

        正確的串流處理模式（遵循 LiveKit 官方規則）:
        1. 從 _input_ch 讀取輸入（文本或 flush 信號）
        2. 累積文本直到收到 flush 信號
        3. 處理累積的文本並生成音頻幀
        4. 當 _input_ch 關閉時（end_input() 被調用），完成處理並返回

        關鍵：_run() 在返回前會確保所有音頻幀都已發送到 _event_ch，
        LiveKit 框架會自動在 _run() 完成後關閉 _event_ch (tts.py:271)
        """
        logger.debug("TTS stream _run() started")

        try:
            # 主迴圈：從 input channel 讀取並處理
            async for item in self._input_ch:
                # 檢查是否為 flush 信號
                if isinstance(item, self._FlushSentinel):
                    # Flush 信號：處理累積的文本並生成音頻
                    if self._buffer and not self._closed:
                        logger.debug(f"Flush signal received, processing {len(self._buffer)} buffered items")
                        await self._process_and_synthesize()
                    else:
                        logger.debug("Flush signal received but no text to process")
                else:
                    # 文本輸入：添加到緩衝區
                    self._buffer.append(item)
                    logger.debug(f"Buffered text: '{item}' (total: {len(self._buffer)} items)")

            # _input_ch 已關閉（end_input() 被調用）
            # 處理任何剩餘的緩衝文本
            if self._buffer and not self._closed:
                logger.debug(f"Input ended, processing final {len(self._buffer)} buffered items")
                await self._process_and_synthesize()

        except Exception as e:
            logger.error(f"Error in TTS stream _run(): {e}", exc_info=True)
            raise
        finally:
            logger.debug("TTS stream _run() finished - all audio frames sent")
