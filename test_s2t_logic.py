"""
測試 s2t_convert 邏輯（不需要 LiveKit 依賴）
"""

# 模擬 main.py 的 OpenCC 初始化邏輯
try:
    import opencc
    s2t_converter = opencc.OpenCC('s2t')
    print("✅ OpenCC s2t converter 初始化成功")
except ImportError:
    s2t_converter = None
    print("⚠️ OpenCC 未安裝，簡繁轉換將被停用")


def s2t_convert(text: str) -> str:
    """簡體轉繁體轉換（與 main.py 相同的邏輯）"""
    if s2t_converter is None:
        return text

    try:
        return s2t_converter.convert(text)
    except Exception as e:
        print(f"⚠️ s2t 轉換失敗: {e}，使用原始文字")
        return text


# 測試案例
print("\n" + "=" * 60)
print("測試 s2t_convert 函數邏輯 (模擬 main.py)")
print("=" * 60)

test_cases = [
    ("STT 辨識", "你好，欢迎使用语音助手"),
    ("LLM 輸出", "您剛才說：我想要订购一个产品"),
    ("系統訊息", "系统正在处理您的请求"),
    ("已是繁體", "這是繁體字測試"),
    ("混合文字", "混合簡体和繁體的文字"),
]

for name, text in test_cases:
    result = s2t_convert(text)
    changed = "✓ 已轉換" if result != text else "○ 無變化"
    print(f"\n{name}:")
    print(f"  原文: {text}")
    print(f"  結果: {result}")
    print(f"  狀態: {changed}")

print("\n" + "=" * 60)
print("✅ s2t_convert 邏輯測試完成")
print("=" * 60)

# 模擬完整的 STT → LLM → TTS 流程
print("\n" + "=" * 60)
print("模擬完整語音處理流程")
print("=" * 60)

# 假設 STT 識別結果（可能包含簡體）
stt_output = "系统正在处理您的请求"
print(f"\n1. STT 辨識結果: {stt_output}")

# 【保險 1】STT → LLM 輸入：簡轉繁
llm_input = s2t_convert(stt_output)
print(f"2. LLM 輸入 (簡→繁): {llm_input}")

# 模擬 LLM 處理（Echo LLM）
llm_output = f"您剛才說：{llm_input}"
print(f"3. LLM 輸出: {llm_output}")

# 【保險 2】LLM → TTS 輸入：簡轉繁
tts_input = s2t_convert(llm_output)
print(f"4. TTS 輸入 (簡→繁): {tts_input}")

print("\n✅ 完整流程測試成功")
print("=" * 60)
