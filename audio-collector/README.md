# 魔兽世界钓鱼音频采集器

这是“鱼上钩”音频识别器的第一阶段工具。它在 Windows 上持续采集系统正在播放的声音，并通过全局热键记录正样本和困难负样本。采集器不会读取游戏内存，也不会向游戏发送输入。

## 当前功能

- 通过 WASAPI Loopback 捕获默认系统播放设备。
- 将音频实时转换为 16kHz、单声道、16-bit PCM。
- 每 60 秒生成一个 WAV 分段，降低异常退出时的数据损失。
- 使用独立实时时间轴补齐没有播放声音的时段，保证热键时间不漂移。
- 使用热键标注 `positive` 和 `hard_negative`。
- 在当前游戏窗口中央显示热键操作结果，不抢占焦点或鼠标输入。
- 使用追加式事件日志记录撤销、暂停和恢复操作。
- 从完整会话离线切出固定长度样本。
- 在 `negative-only` 会话中自动生成 `verified_negative` 样本。
- 输出带二分类目标和来源信息的 `manifest.csv`。

## 环境要求

- Windows 10 或 Windows 11
- Python 3.10 或更高版本
- 可正常播放系统声音的 WASAPI 输出设备

## 安装

在 PowerShell 中进入本目录：

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
Copy-Item config.example.json config.json
```

如果 PowerShell 禁止激活脚本，也可以直接使用 `.\.venv\Scripts\python.exe` 执行后续命令。

## 查看录音设备

```powershell
wow-audio-collector devices
```

带 `*` 的设备是程序判断出的默认系统播放设备。也可以在 `config.json` 中填写指定的 `device_index`。

## 采集正常钓鱼会话

```powershell
wow-audio-collector record --config config.json --mode fishing
```

每次采集都建议用 `--note` 记录可复现场景，至少包含游戏版本和语言、地点或活动、窗口模式和分辨率、游戏音量以及外部背景声。例如：

```powershell
wow-audio-collector record --config config.json --mode fishing `
  --note "正式服简中；多恩岛钓鱼；无边框 2560x1440；游戏音量 50%；无外部音频"
```

录音在程序启动后立即开始。默认热键：

| 操作 | 热键 |
| --- | --- |
| 标记真实上钩 | `Ctrl+Alt+1` |
| 标记相似但不是上钩的声音 | `Ctrl+Alt+2` |
| 撤销最近一次标注 | `Ctrl+Alt+Z` |
| 暂停或恢复录音 | `Ctrl+Alt+R` |
| 结束并保存 | `Ctrl+Alt+Q` |

热键可以在 `config.json` 中修改，也可以通过命令行临时覆盖：

```powershell
wow-audio-collector record --positive-hotkey "<ctrl>+<alt>+8"
```

`fishing` 模式中，未标注的录音保持 `unlabeled`，不会自动作为负样本使用。

## 采集纯负样本会话

在不会发生真实钓鱼上钩的场景中运行：

```powershell
wow-audio-collector record --config config.json --mode negative-only --note "主城环境和 UI 声音"
```

此模式表示整场录音可用于抽取普通负样本，不需要持续按快捷键逐段标记。可以专门录制以下内容：

- 抛竿和普通水花声
- 战斗、坐骑和技能声音
- UI、拾取和提示声音
- 环境水声、背景语音或视频声音

如果会话中意外出现真实上钩，仍应按正样本热键。构建数据集时，程序会避开该标注附近的区域。遇到特别像上钩、但确认不是上钩的声音时，可以按困难负样本热键把它单独保留为重点样本；这不是必需操作。

## 生成训练样本

会话默认保存在 `data/sessions/<session_id>`。录制结束后运行：

```powershell
wow-audio-collector build --session data\sessions\20260731_203015_abcdef
```

默认切片规则：

- 热键标注：按键前 1.5 秒到按键后 0.5 秒。
- 纯负样本：2 秒窗口、2 秒步长。
- 自动负样本避开所有手工标注窗口前后各 1 秒。
- 会话头尾不足的手工样本使用静音补齐，并在清单中记录补齐帧数。

可以调整参数：

```powershell
wow-audio-collector build `
  --session data\sessions\20260731_203015_abcdef `
  --pre-seconds 1.5 `
  --post-seconds 0.5 `
  --negative-window-seconds 2 `
  --negative-hop-seconds 2
```

默认输出位置为 `data/dataset/<session_id>`。重复构建会覆盖同名切片和清单；已经不在清单中的旧切片不会参与后续训练。

也可以批量构建会话根目录下所有 `status=completed` 的直接子目录：

```powershell
wow-audio-collector build-all --sessions-dir data\sessions
```

默认批量输出到 `data/dataset`。未完成会话会显示警告并跳过；完整但无效的会话会在其余会话处理完成后汇总报错并令命令返回非零。批量构建只覆盖派生切片和清单，不修改原始 WAV、`session.json` 或 `events.jsonl`。

## 数据结构

```text
data/
  sessions/
    <session_id>/
      session.json
      events.jsonl
      audio/
        audio_0001.wav
        audio_0002.wav
  dataset/
    <session_id>/
      manifest.csv
      clips/
        positive/
        hard_negative/
        verified_negative/
```

训练时应以 `manifest.csv` 为准：`positive` 的 `binary_target` 为 `1`，两类负样本为 `0`。

## 使用注意

- 热键操作结果会在当前游戏窗口中央显示约 1.4 秒。提示层置顶、鼠标穿透且不会抢占游戏焦点；独占全屏模式可能遮住外部提示层，建议使用窗口或无边框窗口模式。
- 采集器不会播放热键反馈音，以免反馈音被回环设备录入。
- 第一版捕获全部系统声音，采集期间应记录是否播放了语音、音乐或视频。
- 如果游戏以管理员身份运行而热键无效，采集器可能也需要相同权限。优先让游戏和采集器都以普通权限运行。
- 16kHz 单声道 WAV 约占 115MB/小时。
- 当前打开的 WAV 分段在强制断电时可能损坏，之前已经关闭的分段不受影响。
- `events.jsonl` 每次标注都会立即刷新到磁盘。

## 没有声音时的排查

WASAPI Loopback 在系统没有实际播放声音时可能不会送来音频包。采集器仍会按真实时间写入静音，从而保持热键时间轴正确，并在五秒内没有检测到非静音信号时显示提示。

如果提示持续出现：

1. 使用 `wow-audio-collector devices` 查看带 `*` 的默认设备。
2. 播放一次 Windows 系统声音，确认提示是否消失。
3. 检查魔兽世界的声音输出设备是否与采集器选择的设备一致。
4. 如果游戏输出到其他设备，通过 `--device-index` 指定对应的 Loopback 设备。

会话结束后可查看 `session.json` 中的 `audio_stats.peak_amplitude`。值为 `0` 表示整场会话只有静音；这种会话中的手工标注不会被数据集构建器接受。

## 运行离线测试

测试使用合成音频，不需要安装或打开魔兽世界：

```powershell
python -m unittest discover -s tests -v
```
