# 魔兽世界钓鱼音频数据与训练工具 V0

此包对 `audio-collector` 的原始会话和 `manifest.csv` 派生切片执行可复现审计、会话级划分、Log-Mel 逻辑回归训练、离线评估和 NumPy 模型导出。它不操作游戏，也不把开发模型接入自动点击。

## 安装

```powershell
cd audio-training
python -m pip install -e .
```

复制并按需修改 `config.example.json`。配置使用严格的 `schema_version: 1`；相对路径以配置文件所在目录为准。`excluded_sessions` 中每个会话必须存在并填写非空原因：

```json
{
  "session_id": "20260801_000000_example",
  "reason": "采集时游戏声音输出到了错误设备"
}
```

## 使用流程

先用采集器批量生成或刷新派生数据集：

```powershell
wow-audio-collector build-all --sessions-dir ..\audio-collector\data\sessions
```

审计原始会话、事件、清单和音频，并保存带 SHA-256 数据快照的报告：

```powershell
wow-audio-trainer audit --config config.json
```

正式训练前创建不可覆盖的会话级划分：

```powershell
wow-audio-trainer split --config config.json --name baseline-v1
wow-audio-trainer run --config config.json --split artifacts\splits\baseline-v1.json
```

正式划分要求训练、验证和测试各自至少拥有一个含正标注的 `fishing` 会话和一个 `negative-only` 会话。新增会话不会改变旧划分快照；需要显式创建新名称才能纳入。

数据不足时可以用全部有效数据打通流程：

```powershell
wow-audio-trainer run --config config.json --development
```

开发模式使用训练数据校准阈值，产物固定标记 `development_only: true`、`production_ready: false`，指标不是独立评估。

对一个 2 秒窗口或长 WAV 进行 100 ms 步长滑窗评分：

```powershell
wow-audio-trainer score --model artifacts\runs\<run>\model --wav sample.wav
```

## 游戏内实时测试

在 Windows 上，从 `audio-training` 目录把采集器安装到训练工具使用的同一个虚拟环境。

```powershell
uv pip install --python .\.venv\Scripts\python.exe -e ..\audio-collector
```

把 `<run>` 换成训练输出中的目录名。启动后切回游戏，手动抛竿并对照实际的上钩声和屏幕提示。回到 PowerShell 按 Ctrl+C 结束。

```powershell
.\.venv\Scripts\wow-audio-trainer.exe listen --model "artifacts\runs\<run>\model" --overlay
```

监听默认使用系统默认播放设备，捕获该设备上的混音。游戏使用其他输出时，用 `wow-audio-collector devices` 查看索引，再给 `listen` 加上 `--device-index <索引>`。启用 `--overlay` 时可用游戏的窗口化或无边框窗口模式查看提示。

监听使用导出的阈值，每段连续超阈值窗口在首次越过阈值时提示一次。漏检可以用听到的真实上钩声对照，误报可以在未抛竿时留意。控制台会记录候选时间和分数，结束时汇总窗口数、候选数、最高分和音量峰值。此入口供手动实测，只有控制台和无声屏幕提示。

## 产物

每次训练生成独立运行目录，包含最终有效配置、审计快照、划分快照、代码版本和脏工作树状态、切片预测、评估指标、连续回放指标以及模型目录。

模型目录包含 `model.json` 和 `weights.npz`。在线或其他推理代码可使用：

```python
from wow_audio_training import NumpyBiteModel

model = NumpyBiteModel.load(model_dir)
probability = model.score_window(int16_pcm)
```

该加载和评分路径只依赖 NumPy。WAV 评分输出每个窗口的原始概率和阈值判断。

## 测试

```powershell
python -m unittest discover -s tests -v
```
