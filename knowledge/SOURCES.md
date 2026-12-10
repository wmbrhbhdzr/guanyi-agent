# 知识库来源与使用权限

- 抓取时间：2026-10-13T09:00:19+08:00（脚本 `scripts/build_kb.py`，可重跑更新）
- 数据来源：`https://spire-codex.com/api/*?lang=zhs`（社区维护的《杀戮尖塔 2》数据接口）
- 使用条款：该站点 `API_TERMS.md` 声明 `/api/*` **对社区免费使用**，限速 60 请求/分钟；建议在使用处回链 `https://spire-codex.com`
- 版权归属：卡牌、遗物、怪物等游戏数据版权归 **Mega Crit Games**，本知识库仅取铁甲战士相关的一小部分，用于课程作业的检索演示，不重新分发完整原始数据
- 隐私处理：知识库只含**通用游戏知识**，不含任何真实对局记录、截图或个人信息；调用模型时只发送“用户问题 + 检索到的知识片段”
- 更新方法：重跑 `scripts/build_kb.py`（原始 JSON 落在 `data/knowledge_raw/`，该目录不入库）
- 本次条目数：卡牌 26、关键词 7、状态 11、敌人 4、遗物 5，合计 **53**

## 2026-12-08 增量核对

Spire Codex 的版本列表中，按版本号排序，稳定条目最高为 v0.113.1，测试条目最高为 v0.114.0。此次状态元数据核对了社区接口与上游 `data/zhs` 稳定数据目录快照，提交为 `a21551eda6a00159155988bcea3b95e8d39fb836`。该快照含 265 项状态，课堂项目沿用少量条目的引用范围。社区资料的版本列表不能用于推断玩家安装的游戏版本。[版本接口](https://spire-codex.com/api/versions) · [中文数据快照](https://github.com/ptrlrd/spire-codex/tree/a21551eda6a00159155988bcea3b95e8d39fb836/data/zhs) · [API 使用条款](https://github.com/ptrlrd/spire-codex/blob/master/API_TERMS.md)

新增两张状态参考图、薪火之源的状态文本，以及势不可当、薪火之源、火焰屏障三张卡的目标规则和卡牌条目。图像等游戏素材版权归 Mega Crit Games。元数据按该快照核对，两张图片的来源和哈希记录在视觉清单中。

## 2026-12-09 本地敌人外形图库

我按 Spire Codex 稳定数据目录的中文敌人清单拉取了全部 115 个条目对应的图片。识图使用身份、外观及位置，图片缓存在本机。115 个条目对应 113 个图片地址，其中 5 个条目使用重复内容或占位图。固定版本、缓存重建步骤和匹配条件见[视觉图库说明](visual/sts2/README.md)。游戏图像版权归 Mega Crit Games。[上游快照](https://github.com/ptrlrd/spire-codex/tree/198a4ea1446c6e4e62a39aba46baa9a8c8776519/data/zhs) · [使用条款](https://github.com/ptrlrd/spire-codex/blob/198a4ea1446c6e4e62a39aba46baa9a8c8776519/API_TERMS.md)

同日按同一稳定快照（198a4ea1446c6e4e62a39aba46baa9a8c8776519）补充状态参考图「逃脱大师」（ESCAPE_ARTIST，escape_artist_power.webp，SHA-256 为 d0b38db90cad45a759b82d7258f81f9757cc880bda02f4735c3f7e66b20576c7）及对应状态说明条目；并新增 `scripts/sync_sts2_powers.py`，按同一快照 `data/zhs/powers.json` 同步全部 265 个状态条目至本机缓存 `data/power-gallery/`（263 个可用图标模板、1 个同图别名归并、1 个无图标条目，逐项记录源地址与 SHA-256，不随仓库分发完整图片集）。图像等游戏素材版权归 Mega Crit Games。

同日按同一稳定快照（198a4ea1446c6e4e62a39aba46baa9a8c8776519）`data/zhs/monsters.json` 与 `powers.json` 更新 `scripts/build_kb.py` 并生成 `knowledge/敌人.md`（替代原 4 条目的 `第一章-敌人.md`），收录全部 115 个敌人的基础属性、初始状态、招式数值及中文转写的出招状态机规律（`attack_pattern`）。当前知识库共 **169** 条片段（卡牌 29、关键词 7、状态 13、敌人 115、遗物 5）。敌人招式与出招规律仅在玩家确认局面后的操作分析（`AnalysisService._sources`）、知识库问答与战后复盘中按需检索注入，不进入视觉识别（`VisionService`）请求，避免识图阶段将资料默认值误作当前画面像素真值。游戏数据版权归 Mega Crit Games。
