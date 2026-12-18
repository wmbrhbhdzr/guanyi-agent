# 合成视觉回归样例

这 10 张图片由 [Pillow 绘图脚本](../../scripts/build_vision_evalset.py)生成，全部为合成输入。仅用于验证读数、空值、悬停信息归属等行为。没有真实游戏截图，也没有随库发布的模型回答。

| 编号 | 覆盖场景 |
|---|---|
| E01–E04 | 基础画面、零能量、X 费、多段攻击 |
| E05–E08 | 状态栏被挡、仅状态栏、设置页、黑屏 |
| E09–E10 | 两个敌人，以及同一局面下左侧敌人的悬停提示 |

[清单](manifest.json)按顺序列出 `cases/` 下的标签文件。每个文件记录场景、预期字段与 `inputs/` 下对应图片的 SHA-256。标签只用于模型返回后的评分。未返回字段与明确返回 `null` 分开处理。

## 离线使用

在项目根目录执行，无需游戏或模型。

```powershell
# 检查图片哈希、输入独立性和评分规则
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -p 'test_vision_eval.py' -v

# 只读取本机已有结果。新环境尚无记录时会提示并退出
.\.venv\Scripts\python.exe -X utf8 scripts\eval_vision.py
```

已有输入可以直接使用。仅在主动更新样例时运行 `scripts/build_vision_evalset.py`，它会重写合成图、标签和清单，使用 Windows 的 Consolas 和微软雅黑。字体与绘图库版本会影响像素和哈希。

## 可选的模型验证

- 验证单图时，按[本地部署指南](../../docs/本地模型部署与训练指南.md)启动服务，再用 `guanyi.cli vision` 指定一个输入文件和 `--backend local --game generic`。
- `scripts/eval_vision.py --online` 会调用云端模型，发送合成图，可能产生费用。用 `--version baseline` 或 `--version revised` 可只运行一组。默认比较两组，已有同名结果会复用。结果保存在 `data/evaluation/vision/`，详细识图记录在 `data/vision/`。
- 更换模型、提示词或输入后，请先归档旧结果，防止混用。汇总结果按用例和字段统计，不能替代[真实战斗的分场评测](../../docs/开发指南.md#对照识别和决策)。
