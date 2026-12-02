# 浮标定位预览

在 Windows 上从仓库根目录进入 `bobber-vision`。首次安装时创建模块自己的虚拟环境。

```powershell
cd bobber-vision
uv venv --python 3.10 .venv
uv pip install --python .\.venv\Scripts\python.exe -e .
```

在 `bobber-vision` 目录启动。

```powershell
.\.venv\Scripts\wow-bobber-vision.exe capture
```

1. 切回游戏，固定镜头，将鼠标移出水面。抛竿前按 **Ctrl+Alt+B**，等半秒。
2. 手动抛竿。浮标落水、溅水散去后按 **Ctrl+Alt+N**。游戏画面顶部会自动出现复核按钮。有候选时，白框和十字会标出程序选的位置。请用窗口化或无边框窗口模式查看覆盖层。
3. 下一轮重新按 **Ctrl+Alt+B**。用 **Ctrl+Alt+J** 退出并查看 PowerShell 打印的预览路径。

每轮在 `artifacts/captures` 下生成独立目录，内含抛竿前后三张 PNG 和 `capture.json`。每次分析生成独立子目录，包含 `preview.png` 和 `candidates.json`。预览图用黄框显示搜索区，绿色显示画面差分候选，蓝色显示模板候选。十字是拟点击点，得分供同一种方法比较候选。

仓库内的默认产物目录是 `bobber-vision/artifacts`，从仓库根目录启动也会写入这里。显式指定 `--output` 或 `--log-dir` 时使用你提供的路径。

## 复核和标注真实位置

- 十字落在浮标上时，点 **识别正确**。
- 点位偏了或漏检时，点 **修正位置**。覆盖层显示这一轮的截图，黄色十字是程序点位。点击真实浮标的中心，绿色十字会标出你选的位置，再点 **保存位置**。
- 画面里确实没有浮标时，点 **没有浮标**。想直接继续钓鱼，点 **跳过**。

保存或跳过后覆盖层自动关闭。实时复核连续 5 秒无操作会自动跳过，点「修正位置」和选点等操作会重新计时。切走游戏、移动窗口或开始下一轮也会关闭本轮复核。每次保存都会在该分析的 `reviews` 子目录追加一条 JSON，记录本轮判断、程序点位和人工确认的点位。

也可以在独立窗口补标以前的一轮。把 `--session` 指向当时输出的采集目录。默认复核最新分析，也可用 `--analysis` 指定分析目录名。

```powershell
.\.venv\Scripts\wow-bobber-vision.exe review --session ".\artifacts\captures\<会话目录>"
```

## 缩小搜索区域和比较模板

默认搜索画面中部。水面偏离中部或画面里其他物体干扰识别时，可用 `--roi X Y W H` 指定水面区域。四个值依次为游戏截图内的左上角坐标、宽和高，单位为像素。

可以从已知正确的 `after_2.png` 裁出紧贴浮标的 PNG，用它匹配另一次抛竿。下例的坐标是示例，按你的截图调整。相同选项也适用于 `capture`。

```powershell
.\.venv\Scripts\wow-bobber-vision.exe analyze --session ".\artifacts\captures\<会话目录>" --roi 300 200 900 500 --template ".\float.png"
```

保持镜头不动，比较多次抛竿时十字是否落在真实浮标上。也可以在未抛竿时连续采集两组画面，观察水波和其他物体产生的误识别。模板匹配使用当前截图缩放下的固定尺寸。提供模板后，达到模板阈值的候选优先用于屏幕标记，缺少模板候选时使用画面差分结果。

如果窗口标题不含 `World of Warcraft` 或 `魔兽世界`，向 `capture` 加上 `--window-title "你的窗口标题片段"`。

## 浮标 CNN

`--vision-model` 指向训练导出的目录，适用于 `capture`、`analyze`、`dry-run`、`pickup` 和 `cast`。下面从 `bobber-vision` 目录启动人工抛竿复核。推理使用现有 OpenCV 依赖。

```powershell
.\.venv\Scripts\wow-bobber-vision.exe capture --vision-model ".\artifacts\vision-models\cnn-final"
```

可以追加 `--template ".\artifacts\templates"`，在 CNN 候选附近做多尺度匹配。换镜头远近后从下一轮重新采集基准画面。点位等待上钩期间应保持镜头固定。浮标完全不可见时，用「没有浮标」标记截图。

要训练新模型，先安装训练依赖，再将 `--output` 指向一个新目录。默认使用 `artifacts/captures` 下已复核的轮次，按时间分组划分训练、阈值校准和留出回放。可用 `--captures` 指定采集目录。至少需要四组间隔超过 30 分钟的已复核轮次，训练组至少需要 12 个有效浮标点位。

```powershell
uv pip install --python .\.venv\Scripts\python.exe -e ".[training]"
.\.venv\Scripts\wow-bobber-vision.exe train-vision --output ".\artifacts\vision-models\next"
```

输出包含 `model.json`、`weights.onnx` 和 `evaluation.json`。回放报告将首选点命中、正确与错误自动锁定、单组帧处理耗时分别列出。使用 `--template` 可指定对照模板。抛竿前后原始截图和既有标注继续作为只读输入。

`cast --vision-model <目录>` 默认要求人工复核。对实验模型完成回放和实机核对后，可追加 `--auto-vision` 试用自动点位确认。此模式要求跨帧稳定且相对抛竿前有新增证据，低分、歧义或大幅画面变化的回合仍进入人工复核。

## 查看浮标训练数据

在 `bobber-vision` 目录运行 `inspect-data`，查看采集轮数、复核结论分布、截图尺寸和采集时间组。详情默认列出最近 10 条复核，包含人工点位、首选点位和像素偏差。指定轮次可查看对应的截图、分析预览和复核记录路径。

```powershell
.\.venv\Scripts\wow-bobber-vision.exe inspect-data
.\.venv\Scripts\wow-bobber-vision.exe inspect-data --session '<采集轮次目录名>'
.\.venv\Scripts\wow-bobber-vision.exe inspect-data --limit 0 --json
.\.venv\Scripts\wow-bobber-vision.exe inspect-data --ui
```

用 `--captures` 指定其他采集目录。工具采用与 `train-vision` 相同的最新复核选择规则，每轮只统计一次。无效复核会显示文件路径和读取问题。

`--ui` 在默认浏览器打开本地只读查看器。左侧按复核结论筛选并选择轮次，右侧查看截图、黄色的模型首选点和绿色的人工标注点。可切换到分析预览，用左右方向键浏览。搭配 `--session` 可直接选中指定轮次。

## 模拟拾取时机

在 `bobber-vision` 目录运行。首次使用此模式时，把两个音频模块装进同一个虚拟环境。

```powershell
uv pip install --python .\.venv\Scripts\python.exe -e ..\audio-collector -e ..\audio-training
.\.venv\Scripts\wow-bobber-vision.exe dry-run --model "..\audio-training\artifacts\runs\<训练目录>\model" --template ".\artifacts\bobber-template.png"
```

1. 按 **Ctrl+Alt+B**，手动抛竿，浮标落水后按 **Ctrl+Alt+N**。
2. 在覆盖层确认或修正浮标位置。程序显示「已确认浮标，等待上钩」。保持镜头不动。
3. 听到真实上钩时可以按 **Ctrl+Alt+K** 记录人工时间。模型触发时会显示「模拟拾取」和拟拾取点。拾取和下一轮抛竿仍由你手动操作。按 **Ctrl+Alt+J** 退出。

模拟复用导出的阈值，每轮最多提示一次。默认从按下 **Ctrl+Alt+N** 起等待 30 秒，可用 `--round-timeout` 调整。只接受落水截图键之后采集的完整 2 秒音频窗口，因此落水后的最初 2 秒不用于触发。切走游戏、移动或调整窗口、跳过复核、确认无浮标或开始下一轮都会结束当前轮。

每次运行生成 `artifacts/dry-runs/<运行目录>/events.jsonl`。日志保存人工上钩时间、拟拾取的窗口结束时间、模型分数、点位和回合结果。两种时间都记录时，`relative_to_manual_ms` 表示模拟音频窗口结束相对人工按键的偏移，包含人工反应时间。默认监听系统默认输出，可用 `--device-index` 指定回环设备。

## 单轮自动拾取

在 `bobber-vision` 目录运行，将 `<训练目录>` 换成你的模型所在目录。

```powershell
.\.venv\Scripts\wow-bobber-vision.exe pickup --model "..\audio-training\artifacts\runs\<训练目录>\model" --template ".\artifacts\bobber-template.png"
```

按 **Ctrl+Alt+B**，手动抛竿，等浮标落水后按 **Ctrl+Alt+N**。在游戏覆盖层确认或修正点位，随后保持镜头不动并松开鼠标键和修饰键。模型检测到上钩后，程序会在确认点发送一次右键并退出。可用 **Ctrl+Alt+J** 急停。

默认等待上限是 30 秒。超时、窗口失焦或点位被其他窗口遮住时结束本轮。运行记录写入 `artifacts/pickups/<运行目录>/events.jsonl`，其中 `pickup_sent` 表示 Windows 接收了右键按下和松开。拾取结果可在游戏里查看。

## 连续自动抛竿和拾取

使用游戏内已经绑定的钓鱼键。可使用英文字母、数字、F1–F12 或 `middle`（鼠标中键）。`--rounds` 默认是 `1`，正整数限制抛竿尝试次数，`0` 表示无限循环。下面以鼠标中键运行最多 10 轮为例，在 `bobber-vision` 目录运行。

```powershell
.\.venv\Scripts\wow-bobber-vision.exe cast --cast-key middle --rounds 10 --model "..\audio-training\artifacts\runs\<训练目录>\model"
```

把同一游戏缩放下裁出的浮标 PNG 放进 `bobber-vision/artifacts/templates`。模板模式下，`cast` 省略 `--template` 时会加载该目录的所有 PNG。目录不存在或没有 PNG 时，回退到 `bobber-vision/artifacts/bobber-template.png`。两处都没有模板时，使用人工复核。也可以用 `--template` 指定单张 PNG 或其他模板目录，`analyze` 同样支持这两种写法。

保持固定镜头，切回游戏按一次 **Ctrl+Alt+B**。程序截取本轮抛竿前画面、发送钓鱼键，并在控制台和屏幕提示层显示已发送。抛竿后先等 1 秒，再用连续三帧寻找稳定的新浮标。确认点位后等待上钩并发送拾取右键，等 0.5 秒后把鼠标移到游戏画面右下角，再继续下一轮。**Ctrl+Alt+J** 可随时急停。

如果使用 `--cast-key middle`，启动前把鼠标放在游戏画面内，并避开动作条等界面控件。程序在鼠标当前位置按下并松开中键。拾取后如果鼠标留在右下角，下一轮会在该处按中键。

定位阶段每轮最多搜寻约 4 秒。从用于定位的落水截图采集完成时起，默认最多等待上钩 30 秒，可用 `--round-timeout` 调整。候选有歧义或证据不足时，会打开本轮复核按钮。复核期间检测到上钩时，程序会记录事件，在复核结束后直接开始下一轮。复核超时自动跳过、选择「没有浮标」、未捕获落水画面或本轮超时时，有剩余轮数就重新抛竿。失焦、上钩前主动跳过或输入被拦截会停止循环。

给原来的 `cast` 命令加上 `--no-review` 可以关掉复核弹窗。指定 `--vision-model` 时，此参数也会启用 CNN 自动定位。常规定位未锁定时，程序会采用最后一组截图原本会显示在复核界面上的首选点，因此低分或有歧义的候选也可能被锁定。没有候选时跳过本轮。

日志写入 `artifacts/casts/<运行目录>/events.jsonl`，记录每轮的抛竿、定位、拾取输入、鼠标位置和恢复原因。免复核时采用首选点会记录 `best_candidate`，复核超时会记录 `review_timeout`。
