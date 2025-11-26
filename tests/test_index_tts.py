"""IndexTTSTTS 單元測試"""
import pytest
import asyncio
import os
from pathlib import Path
from src.tts import IndexTTSTTS


@pytest.mark.asyncio
async def test_initialization():
    """測試初始化"""
    ref_audio = "libs/index-tts/examples/voice_03.wav"

    if not os.path.exists(ref_audio):
        pytest.skip(f"Reference audio not found: {ref_audio}")

    tts = IndexTTSTTS(
        version="v2",
        ref_audio_path=ref_audio,
        device="cpu",  # CI 環境使用 CPU
    )
    assert tts.label == "index-tts-v2"
    assert tts.sample_rate == 22050
    assert tts.num_channels == 1


@pytest.mark.asyncio
async def test_v1_initialization():
    """測試 V1 初始化"""
    ref_audio = "libs/index-tts/examples/voice_03.wav"

    if not os.path.exists(ref_audio):
        pytest.skip(f"Reference audio not found: {ref_audio}")

    tts = IndexTTSTTS(
        version="v1",
        ref_audio_path=ref_audio,
        device="cpu",
    )
    assert tts.label == "index-tts-v1"
    assert tts.sample_rate == 24000


@pytest.mark.asyncio
async def test_invalid_version():
    """測試無效版本"""
    with pytest.raises(ValueError, match="Unsupported version"):
        IndexTTSTTS(
            version="v3",
            ref_audio_path="dummy.wav",
        )


@pytest.mark.asyncio
async def test_missing_ref_audio():
    """測試缺少參考音訊"""
    with pytest.raises(FileNotFoundError):
        IndexTTSTTS(
            version="v2",
            ref_audio_path="non_existent.wav",
        )


@pytest.mark.asyncio
async def test_stream_creation():
    """測試串流建立"""
    ref_audio = "libs/index-tts/examples/voice_03.wav"

    if not os.path.exists(ref_audio):
        pytest.skip(f"Reference audio not found: {ref_audio}")

    tts = IndexTTSTTS(
        version="v2",
        ref_audio_path=ref_audio,
        device="cpu",
    )
    stream = tts.stream()
    assert stream is not None
    await stream.aclose()


@pytest.mark.asyncio
async def test_text_conversion():
    """測試繁簡轉換"""
    ref_audio = "libs/index-tts/examples/voice_03.wav"

    if not os.path.exists(ref_audio):
        pytest.skip(f"Reference audio not found: {ref_audio}")

    tts = IndexTTSTTS(
        version="v2",
        ref_audio_path=ref_audio,
        use_simplification=True,
    )

    # 測試繁簡轉換
    result = tts._convert_text("測試繁體中文")
    assert result is not None
    # 簡體應該不同於繁體
    assert result != "測試繁體中文" or result == "測试繁体中文"


@pytest.mark.asyncio
async def test_text_no_conversion():
    """測試不轉換"""
    ref_audio = "libs/index-tts/examples/voice_03.wav"

    if not os.path.exists(ref_audio):
        pytest.skip(f"Reference audio not found: {ref_audio}")

    tts = IndexTTSTTS(
        version="v2",
        ref_audio_path=ref_audio,
        use_simplification=False,
    )

    # 測試不轉換
    result = tts._convert_text("測試繁體中文")
    assert result == "測試繁體中文"


@pytest.mark.asyncio
@pytest.mark.slow
async def test_audio_generation():
    """
    測試音訊生成 (需要模型)

    注意：此測試需要實際載入模型，可能較慢且需要 GPU
    """
    ref_audio = "libs/index-tts/examples/voice_03.wav"

    if not os.path.exists(ref_audio):
        pytest.skip(f"Reference audio not found: {ref_audio}")

    # 檢查模型是否存在
    model_dir = Path("libs/index-tts/checkpoints_v2")
    if not model_dir.exists():
        pytest.skip(f"Model directory not found: {model_dir}")

    tts = IndexTTSTTS(
        version="v2",
        ref_audio_path=ref_audio,
        device="cpu",  # 使用 CPU 測試
        use_fp16=False,  # CPU 不支援 FP16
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

    # 等待收集完成 (設定超時)
    try:
        await asyncio.wait_for(collect_task, timeout=60.0)
    except asyncio.TimeoutError:
        pytest.fail("Audio generation timeout")

    assert len(audio_chunks) > 0, "Should generate at least one audio chunk"

    # 驗證音訊格式
    for event in audio_chunks:
        assert event.frame is not None
        assert event.frame.sample_rate == 22050
        assert event.frame.num_channels == 1
        assert len(event.frame.data) > 0


@pytest.mark.asyncio
async def test_push_text_empty():
    """測試推送空文本"""
    ref_audio = "libs/index-tts/examples/voice_03.wav"

    if not os.path.exists(ref_audio):
        pytest.skip(f"Reference audio not found: {ref_audio}")

    tts = IndexTTSTTS(
        version="v2",
        ref_audio_path=ref_audio,
        device="cpu",
    )

    stream = tts.stream()

    # 推送空文本
    await stream.push_text("")
    await stream.push_text("   ")

    # 應該不會報錯
    await stream.aclose()


@pytest.mark.asyncio
async def test_push_text_after_close():
    """測試關閉後推送文本"""
    ref_audio = "libs/index-tts/examples/voice_03.wav"

    if not os.path.exists(ref_audio):
        pytest.skip(f"Reference audio not found: {ref_audio}")

    tts = IndexTTSTTS(
        version="v2",
        ref_audio_path=ref_audio,
        device="cpu",
    )

    stream = tts.stream()
    await stream.aclose()

    # 關閉後推送文本應該不報錯（但也不處理）
    await stream.push_text("test")
