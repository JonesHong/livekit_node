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
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    WorkerOptions,
    cli,
    RoomInputOptions,
)
from livekit.plugins import silero

from src.stt import FasterWhisperSTT

# 設定 logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VoiceAgent(Agent):
    """
    使用 Faster-Whisper STT 的語音助手。

    此 Agent 會：
    1. 使用 Silero VAD 偵測語音起止
    2. 在靜音時觸發 Faster-Whisper 進行批次轉譯
    3. 將轉譯結果輸出到日誌 (可擴展為 LLM 處理)
    """

    def __init__(self) -> None:
        super().__init__(
            instructions="""
            你是一個語音助手。
            請仔細聆聽使用者的語音輸入，並提供適當的回應。
            """,
        )

    async def on_enter(self) -> None:
        """當 Agent 進入房間時呼叫。"""
        logger.info("Agent entered the room")

    async def on_user_turn_completed(
        self,
        turn_ctx,
        new_message,
    ) -> None:
        """
        當使用者完成一輪說話時呼叫。

        Args:
            turn_ctx: Turn context
            new_message: 使用者的訊息
        """
        if new_message and new_message.text_content:
            logger.info(f"User said: {new_message.text_content}")
            # 這裡可以加入 LLM 處理邏輯
            # response = await llm.generate(new_message.text_content)
            # await self.say(response)


async def entrypoint(ctx: JobContext) -> None:
    """
    Agent 入口點。

    此函數會在每個新的 Job 開始時被呼叫。
    """
    logger.info(f"Connecting to room: {ctx.room.name}")

    # 連接到房間
    await ctx.connect()

    logger.info("Connected to room, starting agent session")

    # 建立 Agent Session
    # 注意：因為 FasterWhisperSTT.streaming=False，
    # 框架會自動使用 StreamAdapter 包裝它
    session = AgentSession(
        stt=FasterWhisperSTT(
            model_size="large-v3",      # 可選: tiny, base, small, medium, large-v2, large-v3
            device="cuda",           # 可選: cpu, cuda
            compute_type="float32",    # 可選: int8, float16, float32
            language="zh",          # 預設語言
        ),
        vad=silero.VAD.load(
            min_speech_duration=0.1,    # 最短語音長度 (秒)
            min_silence_duration=0.5,   # 靜音多久視為語句結束 (秒)
        ),
        # 如果需要 LLM 和 TTS，可以在這裡加入：
        # llm=openai.LLM(),
        # tts=openai.TTS(),
    )

    # 啟動 Agent
    agent = VoiceAgent()

    # 開始 session，自動接收房間音訊
    await session.start(
        room=ctx.room,
        agent=agent,
        room_input_options=RoomInputOptions(
            # 自動訂閱音訊
        ),
    )

    logger.info("Agent session started")


def prewarm(proc: JobProcess) -> None:
    """
    預熱函數，在 Worker 啟動時呼叫。

    可用於預載入模型等耗時操作。
    """
    try:
        logger.info("Prewarming: Loading Silero VAD model...")
        proc.userdata["vad"] = silero.VAD.load()
        logger.info("Prewarming: Silero VAD loaded successfully")
    except Exception as e:
        logger.error(f"Prewarming failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
        ),
    )
