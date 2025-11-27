"""
測試 main.py 中的 s2t_convert 函數整合
"""
import sys
sys.path.insert(0, 'src')

from main import s2t_convert

print("=" * 60)
print("測試 main.py 的 s2t_convert 函數")
print("=" * 60)

test_cases = [
    "你好，欢迎使用语音助手",
    "系统正在处理您的请求",
    "您剛才說：我想要订购一个产品",
]

for i, text in enumerate(test_cases, 1):
    result = s2t_convert(text)
    print(f"\n測試 {i}:")
    print(f"  輸入: {text}")
    print(f"  輸出: {result}")
    print(f"  轉換: {'成功' if result != text else '無變化'}")

print("\n" + "=" * 60)
print("✅ main.py 整合測試完成")
print("=" * 60)
