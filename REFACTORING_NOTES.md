# 程式碼重構說明

## prewarm vs entrypoint 的差別

### 執行時機與目的

| 函數 | 執行時機 | 執行頻率 | 目的 |
|------|---------|---------|------|
| `prewarm()` | Worker 啟動時 | 一次 | 預先載入模型到記憶體 |
| `entrypoint()` | 使用者連線時 | 每個連線一次 | 處理單一使用者的語音對話 |

### 流程圖

```
Worker 啟動
    ↓
prewarm() 執行 ← 只執行一次
    ├─ 載入 VAD 模型
    ├─ 載入 STT 模型
    ├─ 載入 TTS 模型
    └─ 存到 proc.userdata (共用快取)
    ↓
等待使用者連線...
    ↓
使用者 A 連線 → entrypoint() ← 從 proc.userdata 取得模型 (快速)
使用者 B 連線 → entrypoint() ← 從 proc.userdata 取得模型 (快速)
使用者 C 連線 → entrypoint() ← 從 proc.userdata 取得模型 (快速)
```

### 為什麼有重複的程式碼？

**答案**: 這是**容錯機制（Fallback）**

```python
# entrypoint() 中的容錯邏輯
stt_instance = ctx.proc.userdata.get("stt")  # 先嘗試從 prewarm 取得
if stt_instance is None:
    logger.warning("STT not prewarmed, loading now...")
    stt_instance = _create_stt_instance()  # prewarm 失敗時現場載入
```

**容錯的原因**:
1. 開發/測試模式: `num_idle_processes=0` 時不會執行 prewarm
2. prewarm 失敗: 模型載入可能因記憶體不足、檔案遺失等原因失敗
3. 即時調整: 可以臨時改變模型參數而不用重啟 Worker

---

## 重構改進 (2025-01-27)

### 問題：重複的模型配置程式碼

**重構前**:
```python
# prewarm() 中
stt_instance = FasterWhisperSTT(
    model_size="turbo",
    device="cuda",
    compute_type="float16",
    language="zh",
    beam_size=1,
)

# entrypoint() 中（完全相同的配置）
stt_instance = FasterWhisperSTT(
    model_size="turbo",
    device="cuda",
    compute_type="float16",
    language="zh",
    beam_size=1,
)
```

### 解決方案：統一配置函數

**重構後**:
```python
# 統一的配置函數
def _create_stt_instance():
    """建立 FasterWhisper STT 實例（統一配置）"""
    return FasterWhisperSTT(
        model_size="turbo",
        device="cuda",
        compute_type="float16",
        language="zh",
        beam_size=1,
    )

# prewarm() 使用
stt_instance = _create_stt_instance()

# entrypoint() 使用
stt_instance = _create_stt_instance()
```

### 新增的統一配置函數

1. **`_create_stt_instance()`** - FasterWhisper STT 配置
   - model_size, device, compute_type, language, beam_size

2. **`_create_tts_instance()`** - IndexTTS 配置
   - version, ref_audio_path, device, use_fp16
   - pre_speed_factor, post_speed_factor

3. **`_create_vad_instance()`** - Silero VAD 配置
   - min_speech_duration, min_silence_duration

### 改進效果

| 指標 | 改進前 | 改進後 | 改善 |
|------|-------|-------|------|
| 重複程式碼行數 | 60+ 行 | 0 行 | ✅ 消除重複 |
| 配置修改點 | 2 處 | 1 處 | ✅ 單一職責 |
| 維護性 | 低（容易不同步） | 高（保證一致） | ✅ 易於維護 |
| 可讀性 | 中（需比對兩處） | 高（一目了然） | ✅ 清晰明確 |

### 好處

1. **DRY 原則** (Don't Repeat Yourself)
   - 配置只需定義一次
   - 修改時不會遺漏任一處

2. **單一職責**
   - 每個函數只負責建立一個特定元件
   - 參數調整只需修改一個地方

3. **易於擴展**
   - 未來新增參數只需修改一個函數
   - 新增其他模型也可以套用相同模式

4. **測試友善**
   - 可以獨立測試每個建立函數
   - 不需要啟動整個 LiveKit Worker

### 使用範例

```python
# 如果要調整 STT 模型大小
def _create_stt_instance():
    return FasterWhisperSTT(
        model_size="large-v3",  # ← 只需修改這一處
        device="cuda",
        compute_type="float16",
        language="zh",
        beam_size=1,
    )

# prewarm() 和 entrypoint() 都會自動使用新配置
```

### 注意事項

⚠️ **不要直接修改 `proc.userdata` 中的參數**

錯誤做法:
```python
# ❌ 錯誤：會影響所有使用者
ctx.proc.userdata["tts"].pre_speed_factor = 2.0
```

正確做法:
```python
# ✅ 正確：修改統一配置函數
def _create_tts_instance():
    return IndexTTSTTS(
        pre_speed_factor=2.0,  # 修改這裡
        ...
    )
```

---

## 執行流程詳解

### 正常流程（有 prewarm）

```
1. Worker 啟動
   └─ prewarm() 執行
      ├─ _create_vad_instance() → 存到 proc.userdata["vad"]
      ├─ _create_stt_instance() → 存到 proc.userdata["stt"]
      └─ _create_tts_instance() → 存到 proc.userdata["tts"]

2. 使用者 A 連線
   └─ entrypoint() 執行
      ├─ 從 proc.userdata 取得模型 ← 快速（已載入）
      └─ 建立 VoicePipelineAgent

3. 使用者 B 連線
   └─ entrypoint() 執行
      ├─ 從 proc.userdata 取得模型 ← 快速（已載入）
      └─ 建立 VoicePipelineAgent
```

### 容錯流程（無 prewarm）

```
1. Worker 啟動
   └─ 跳過 prewarm (num_idle_processes=0)

2. 使用者 A 連線
   └─ entrypoint() 執行
      ├─ 從 proc.userdata 取得模型 ← 失敗（None）
      ├─ 執行 fallback
      │  ├─ _create_vad_instance() ← 現場載入（慢）
      │  ├─ _create_stt_instance() ← 現場載入（慢）
      │  └─ _create_tts_instance() ← 現場載入（慢）
      └─ 建立 VoicePipelineAgent

3. 使用者 B 連線
   └─ entrypoint() 執行
      ├─ 再次現場載入（因為沒有存到 proc.userdata）
      └─ 建立 VoicePipelineAgent
```

### 效能差異

| 場景 | 首次連線延遲 | 後續連線延遲 |
|------|------------|------------|
| 有 prewarm | 0.1-0.5 秒 | 0.1-0.5 秒 |
| 無 prewarm | 10-30 秒 | 10-30 秒 |

**結論**: prewarm 機制可以大幅減少使用者等待時間！

---

## 最佳實踐

### 開發環境
```python
WorkerOptions(
    entrypoint_fnc=entrypoint,
    prewarm_fnc=prewarm,
    num_idle_processes=0,  # 開發時設為 0（快速重啟）
)
```

### 生產環境
```python
WorkerOptions(
    entrypoint_fnc=entrypoint,
    prewarm_fnc=prewarm,
    num_idle_processes=1,  # 生產時設為 1+（預先載入）
    initialize_process_timeout=60.0,  # 給予足夠時間載入模型
)
```

---

## 相關檔案

- `src/main.py` - 主程式，包含重構後的統一配置函數
- `IMPLEMENTATION_SUMMARY.md` - 完整實現文檔
- `CHANGELOG.md` - 變更記錄
