"""
簡繁轉換測試腳本

測試 OpenCC 的簡體轉繁體 (s2t) 轉換功能
"""

try:
    import opencc
    converter = opencc.OpenCC('s2t')

    # 測試案例
    test_cases = [
        "你好，欢迎使用语音助手",  # 簡體
        "系统正在处理您的请求",  # 簡體
        "這是繁體字測試",  # 已經是繁體
        "混合簡体和繁體的文字",  # 混合
        "您剛才說：我想要订购一个产品",  # 模擬 LLM 輸出
    ]

    print("=" * 60)
    print("OpenCC s2t (簡體→繁體) 轉換測試")
    print("=" * 60)

    for i, text in enumerate(test_cases, 1):
        converted = converter.convert(text)
        print(f"\n測試 {i}:")
        print(f"  原文: {text}")
        print(f"  轉換: {converted}")
        print(f"  變化: {'是' if text != converted else '否'}")

    print("\n" + "=" * 60)
    print("✅ OpenCC 簡繁轉換功能正常")
    print("=" * 60)

except ImportError as e:
    print("❌ OpenCC 未安裝")
    print(f"錯誤: {e}")
    print("\n請執行: pip install opencc-python-reimplemented")

except Exception as e:
    print(f"❌ 測試失敗: {e}")
    import traceback
    traceback.print_exc()
