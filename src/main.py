"""
LiveKit Agent with Faster-Whisper STT and IndexTTS

此模組展示如何將 FasterWhisperSTT 和 IndexTTS 整合到 LiveKit Agent 中。
使用 Silero VAD 進行語音活動檢測，IndexTTS v1.5 提供中文 TTS。

IndexTTS 變速功能:
    pre_speed_factor:  參考音檔預加速 (TTS 模仿的速度)
    post_speed_factor: 播放後製加速 (DSP 時間拉伸)

簡繁轉換保險 (使用 OpenCC):
    STT 辨識結果 → LLM 輸入：強制簡轉繁 (s2t)
    LLM 輸出結果 → TTS 輸入：強制簡轉繁 (s2t)
    確保語音識別和 LLM 產生的簡體字正確轉換為繁體字

Usage:
    python -m src.main dev

Environment Variables (從 .env 載入):
    LIVEKIT_URL: LiveKit 伺服器 URL
    LIVEKIT_API_KEY: API Key
    LIVEKIT_API_SECRET: API Secret

Dependencies:
    pip install opencc-python-reimplemented  # 簡繁轉換
"""

import logging
from pathlib import Path

from dotenv import load_dotenv

# 載入 .env 檔案
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)

from livekit import rtc
from livekit.agents import (
    JobContext,
    JobProcess,
    WorkerOptions,
    WorkerOptions,
    cli,
    tts,
)
from livekit.agents.pipeline import VoicePipelineAgent
from livekit.plugins import silero

from src.stt import FasterWhisperSTT
from src.tts import IndexTTSTTS

# OpenCC 用於簡繁轉換
try:
    import opencc
    s2t_converter = opencc.OpenCC('s2t')  # 簡體轉繁體
    logger_opencc = logging.getLogger(__name__)
    logger_opencc.info("OpenCC s2t converter initialized successfully")
except ImportError:
    s2t_converter = None
    logger_opencc = logging.getLogger(__name__)
    logger_opencc.warning("OpenCC not available, simplified-to-traditional conversion will be disabled")


def s2t_convert(text: str) -> str:
    """
    簡體轉繁體轉換

    Args:
        text: 輸入文字（可能包含簡體中文）

    Returns:
        繁體中文文字
    """
    if s2t_converter is None:
        return text

    try:
        return s2t_converter.convert(text)
    except Exception as e:
        logger_opencc.warning(f"s2t conversion failed: {e}, using original text")
        return text

# 設定 logging
logging.basicConfig(level=logging.INFO)
# 關閉第三方套件的 DEBUG 日誌
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("numba").setLevel(logging.WARNING)
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("torio").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def _create_stt_instance():
    """建立 FasterWhisper STT 實例（統一配置）"""
    return FasterWhisperSTT(
        model_size="turbo",  # tiny, base, small, medium, large, large-v3, turbo
        device="cuda",
        compute_type="float16",  # float32, float16, int8, int8_float16
        language="zh",
        beam_size=1,  # 使用 greedy decoding 加速
    )


def _create_tts_instance():
    """建立 IndexTTS 實例（統一配置）"""
    return IndexTTSTTS(
        version="v1",  # "v1" 或 "v2"
        ref_audio_path="libs/index-tts/examples/阿璋.wav",
        device="cuda",
        use_fp16=True,
        # 串流參數 (統一的參數名稱，v1/v2 通用):
        max_text_tokens_per_segment=20,  # 進一步降低以確保更頻繁的 chunk 發送（原 30）
        # 變速參數 (可選):
        pre_speed_factor=1.2,   # 參考音檔加速 1.2x (TTS 會模仿更快的語速)
        post_speed_factor=1.0,  # 播放時減速 1.0x (稍微放慢以提高清晰度)
    )


def _create_vad_instance():
    """建立 Silero VAD 實例（統一配置）"""
    return silero.VAD.load(
        min_speech_duration=0.3,  # 提高至 0.3 秒，過濾短暫噪音（原 0.1）
        min_silence_duration=0.8,  # 提高至 0.8 秒，確保語音結束（原 0.5）
        # 這些參數會讓 VAD 更保守，減少誤觸發
    )


def _create_echo_llm():
    """
    建立簡單的回音 LLM (用於測試)
    包含 STT→LLM 和 LLM→TTS 的簡繁轉換保險
    """
    from livekit.agents import llm
    from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS

    class EchoLLM(llm.LLM):
        """簡單的回音 LLM，將使用者輸入原樣返回（附帶簡繁轉換）"""

        def __init__(self):
            super().__init__()

        def chat(
            self,
            *,
            chat_ctx: llm.ChatContext,
            fnc_ctx=None,
            conn_options=DEFAULT_API_CONNECT_OPTIONS,
            **kwargs,
        ) -> "llm.LLMStream":
            return _EchoLLMStream(
                chat_ctx=chat_ctx,
                fnc_ctx=fnc_ctx,
                conn_options=conn_options,
            )

    class _EchoLLMStream(llm.LLMStream):
        def __init__(self, chat_ctx: llm.ChatContext, fnc_ctx, conn_options):
            super().__init__(
                llm=EchoLLM(),
                chat_ctx=chat_ctx,
                fnc_ctx=fnc_ctx,
                conn_options=conn_options,
            )

        async def aclose(self):
            pass

        async def _run(self):
            # 取得最後一則使用者訊息
            user_msg = None
            for msg in reversed(self._chat_ctx.messages):
                if msg.role == "user":
                    user_msg = msg.content
                    break

            if user_msg:
                # 【保險 1】STT 辨識結果 → LLM 輸入：強制簡轉繁
                user_msg_traditional = s2t_convert(user_msg)

                # 生成 LLM 回應
                response = f"您剛才說：{user_msg_traditional}"

                # 【保險 2】LLM 輸出 → TTS 輸入：強制簡轉繁
                response_traditional = s2t_convert(response)

                self._event_ch.send_nowait(
                    llm.ChatChunk(
                        request_id="echo-llm",
                        choices=[
                            llm.Choice(
                                delta=llm.ChoiceDelta(content=response_traditional, role="assistant"),
                                index=0,
                            )
                        ]
                    )
                )

    return EchoLLM()


async def entrypoint(ctx: JobContext) -> None:
    """
    Agent 入口點。

    此函數會在每個新的 Job 開始時被呼叫。
    """
    logger.info(f"Connecting to room: {ctx.room.name}")

    # 連接到房間
    await ctx.connect()

    logger.info("Connected to room, starting voice assistant")

    # 使用預載入的模型（如果可用）
    # 如果 prewarm 沒有執行，則建立新實例（fallback）
    stt_instance = ctx.proc.userdata.get("stt")
    if stt_instance is None:
        logger.warning("STT not prewarmed, loading now (will cause delay)...")
        stt_instance = _create_stt_instance()

    tts_instance = ctx.proc.userdata.get("tts")
    if tts_instance is None:
        logger.warning("TTS not prewarmed, loading now (will cause delay)...")
        tts_instance = _create_tts_instance()

    vad_instance = ctx.proc.userdata.get("vad")
    if vad_instance is None:
        logger.warning("VAD not prewarmed, loading now...")
        vad_instance = _create_vad_instance()

    # 建立 VoicePipelineAgent
    # 新版 API 將所有元件整合在一起

    # IndexTTS v1.5 使用 infer_stream() 方法實現串流合成
    # 不需要額外的 StreamAdapter（basic.SentenceTokenizer 不支持中文）
    # 直接使用 IndexTTS 的 stream() 方法實現串流合成

    assistant = VoicePipelineAgent(
        vad=vad_instance,
        stt=stt_instance,
        llm=_create_echo_llm(),  # 使用簡單的回音 LLM
        tts=tts_instance,        # 直接使用 IndexTTS（已支持串流）
    )

    # 啟動 assistant
    assistant.start(ctx.room)

    logger.info("Voice assistant started")


def prewarm(proc: JobProcess) -> None:
    """
    預熱函數，在 Worker 啟動時呼叫。

    可用於預載入模型等耗時操作。
    """
    try:
        # 1. 預載入 Silero VAD
        logger.info("Prewarming: Loading Silero VAD model...")
        proc.userdata["vad"] = _create_vad_instance()
        logger.info("Prewarming: Silero VAD loaded successfully")

        # 2. 預載入 FasterWhisper STT
        logger.info("Prewarming: Loading FasterWhisper STT model...")
        stt_instance = _create_stt_instance()
        # 觸發模型載入
        _ = stt_instance._ensure_model()
        proc.userdata["stt"] = stt_instance
        logger.info("Prewarming: FasterWhisper STT loaded successfully")

        # 3. 預載入 IndexTTS
        logger.info("Prewarming: Loading IndexTTS model...")
        tts_instance = _create_tts_instance()
        # 觸發模型載入
        _ = tts_instance._ensure_model()
        proc.userdata["tts"] = tts_instance
        logger.info("Prewarming: IndexTTS loaded successfully")

    except Exception as e:
        logger.error(f"Prewarming failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            num_idle_processes=1,  # 至少要有 1 個 idle process 才會執行 prewarm
            initialize_process_timeout=60.0,  # 增加至 60 秒以容納 IndexTTS v2 載入時間 (~20s)
        ),
    )
