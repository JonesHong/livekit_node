"""
LiveKit Agent with Faster-Whisper STT

此模組展示如何將 FasterWhisperSTT 整合到 LiveKit Agent 中。
使用 StreamAdapter + Silero VAD 實現偽串流語音辨識。

Usage:
    python -m src.main dev

Environment Variables (從 .env 載入):
    LIVEKIT_URL: LiveKit 伺服器 URL
    LIVEKIT_API_KEY: API Key
    LIVEKIT_API_SECRET: API Secret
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
    cli,
)
from livekit.agents.pipeline import VoicePipelineAgent
from livekit.plugins import silero

from src.stt import FasterWhisperSTT
from src.tts import IndexTTSTTS

# 設定 logging
logging.basicConfig(level=logging.INFO)
# 關閉第三方套件的 DEBUG 日誌
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("numba").setLevel(logging.WARNING)
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("torio").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def _create_echo_llm():
    """
    建立簡單的回音 LLM (用於測試)
    """
    from livekit.agents import llm
    from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS

    class EchoLLM(llm.LLM):
        """簡單的回音 LLM，將使用者輸入原樣返回"""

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
                response = f"您剛才說：{user_msg}"
                self._event_ch.send_nowait(
                    llm.ChatChunk(
                        request_id="echo-llm",
                        choices=[
                            llm.Choice(
                                delta=llm.ChoiceDelta(content=response, role="assistant"),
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
        stt_instance = FasterWhisperSTT(
            model_size="large-v3",
            device="cuda",
            compute_type="float16",  # 使用 float16 加速
            language="zh",
            beam_size=1,  # 使用 greedy decoding 加速
        )

    tts_instance = ctx.proc.userdata.get("tts")
    if tts_instance is None:
        logger.warning("TTS not prewarmed, loading now (will cause delay)...")
        tts_instance = IndexTTSTTS(
            version="v2",
            ref_audio_path="libs/index-tts/examples/Joneshong.wav",
            device="cuda",
            use_fp16=True,
            segmentation_method="token",
        )

    vad_instance = ctx.proc.userdata.get("vad")
    if vad_instance is None:
        logger.warning("VAD not prewarmed, loading now...")
        vad_instance = silero.VAD.load(
            min_speech_duration=0.1,
            min_silence_duration=0.5,
        )

    # 建立 VoicePipelineAgent
    # 新版 API 將所有元件整合在一起
    assistant = VoicePipelineAgent(
        vad=vad_instance,
        stt=stt_instance,
        llm=_create_echo_llm(),  # 使用簡單的回音 LLM
        tts=tts_instance,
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
        proc.userdata["vad"] = silero.VAD.load()
        logger.info("Prewarming: Silero VAD loaded successfully")

        # 2. 預載入 FasterWhisper STT
        logger.info("Prewarming: Loading FasterWhisper STT model...")
        stt_instance = FasterWhisperSTT(
            model_size="large-v3",
            device="cuda",
            compute_type="float16",  # 使用 float16 加速推理 (相比 float32 快 2-3 倍)
            language="zh",
            beam_size=1,  # 使用 greedy decoding 加速 (相比 beam_size=5 快約 5 倍)
        )
        # 觸發模型載入
        _ = stt_instance._ensure_model()
        proc.userdata["stt"] = stt_instance
        logger.info("Prewarming: FasterWhisper STT loaded successfully")

        # 3. 預載入 IndexTTS
        logger.info("Prewarming: Loading IndexTTS model...")
        tts_instance = IndexTTSTTS(
            version="v2",
            ref_audio_path="libs/index-tts/examples/Joneshong.wav",
            device="cuda",
            use_fp16=True,
            segmentation_method="token",
        )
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
