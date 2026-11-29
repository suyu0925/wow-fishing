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
2. 手动抛竿。浮标落水、溅水散去后按 **Ctrl+Alt+N**。如有候选，游戏前台画面会显示约 4 秒的黑边白框和十字。窗口化或无边框窗口模式更适合查看标记。PowerShell 会记录本轮无候选、已显示标记，或者因游戏失焦或窗口变化而跳过显示。
3. 下一轮重新按 **Ctrl+Alt+B**。用 **Ctrl+Alt+J** 退出并查看 PowerShell 打印的预览路径。

每轮在 `artifacts/captures` 下生成独立目录，内含抛竿前后三张 PNG 和 `capture.json`。每次分析生成独立子目录，包含 `preview.png` 和 `candidates.json`。预览图用黄框显示搜索区，绿色显示画面差分候选，蓝色显示模板候选。十字是拟点击点，得分供同一种方法比较候选。

## 复核和标注真实位置

按 **Ctrl+Alt+N** 完成本轮截图后，再按 **Ctrl+Alt+H**。默认浏览器会打开这一轮的复核页，黄色十字标出程序选的位置。

- 十字落在浮标上时，点 **识别正确**。
- 点位偏了或漏检时，点 **标记真实位置**，在截图上点真实浮标的中心，再点 **保存位置**。可用 **查看原图 1:1** 放大。
- 截图里确实没有浮标时，点 **画面没有浮标**。

页面显示「已保存」后，Alt+Tab 回到游戏即可继续。每次保存都会在该分析的 `reviews` 子目录新增一条 JSON，记录本轮判断、程序点位和人工确认的点位。重新保存会留下一条新的记录。

可以单独打开以前的一轮。把 `--session` 指向当时输出的采集目录。默认复核最新分析，也可用 `--analysis` 指定分析目录名。复核页可用期间需保持相应的 PowerShell 命令运行。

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
