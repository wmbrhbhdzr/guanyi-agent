# 知识库来源与使用权限

项目代码使用 MIT 许可。游戏资料、图标及上游项目保留各自的版权与使用条款。以下按日期记录数据来源和校验结果。

## 初始数据快照

- 抓取时间：2026-10-13T09:00:19+08:00（脚本 `scripts/build_kb.py`，可重跑更新）
- 数据来源：`https://spire-codex.com/api/*?lang=zhs`（社区维护的《杀戮尖塔 2》数据接口）
- 使用条款：该站点 `API_TERMS.md` 声明 `/api/*` **对社区免费使用**，限速 60 请求/分钟；建议在使用处回链 `https://spire-codex.com`
- 版权归属：卡牌、遗物、怪物等游戏数据版权归 **Mega Crit Games**，初始快照选取与铁甲战士相关的条目用于检索，未分发完整原始数据
- 隐私处理：知识库只含**通用游戏知识**，不含任何真实对局记录、截图或个人信息。画面识别和局面分析的数据范围见[运行说明](../docs/视觉识别-运行说明.md#免确认建议与悬浮窗)
- 更新方法：重跑 `scripts/build_kb.py`（原始 JSON 落在 `data/knowledge_raw/`，该目录不入库）
- 本次条目数：卡牌 26、关键词 7、状态 11、敌人 4、遗物 5，合计 **53**

## 2026-12-08 增量核对

Spire Codex 的版本列表中，按版本号排序，稳定条目最高为 v0.113.1，测试条目最高为 v0.114.0。此次状态元数据核对了社区接口与上游 `data/zhs` 稳定数据目录快照，提交为 `a21551eda6a00159155988bcea3b95e8d39fb836`。该快照含 265 项状态，此处仅引用核对所需的条目。社区资料的版本列表不能用于推断玩家安装的游戏版本。[版本接口](https://spire-codex.com/api/versions) · [中文数据快照](https://github.com/ptrlrd/spire-codex/tree/a21551eda6a00159155988bcea3b95e8d39fb836/data/zhs) · [API 使用条款](https://github.com/ptrlrd/spire-codex/blob/master/API_TERMS.md)

新增两张状态参考图、薪火之源的状态文本，以及势不可当、薪火之源、火焰屏障三张卡的目标规则和卡牌条目。图像等游戏素材版权归 Mega Crit Games。元数据按该快照核对，两张图片的来源和哈希记录在视觉清单中。

## 2026-12-09 本地敌人外形图库

我按 Spire Codex 稳定数据目录的中文敌人清单拉取了全部 115 个条目对应的图片。识图使用身份、外观及位置，图片缓存在本机。115 个条目对应 113 个图片地址，其中 5 个条目使用重复内容或占位图。固定版本、缓存重建步骤和匹配条件见[视觉图库说明](visual/sts2/README.md)。游戏图像版权归 Mega Crit Games。[上游快照](https://github.com/ptrlrd/spire-codex/tree/198a4ea1446c6e4e62a39aba46baa9a8c8776519/data/zhs) · [使用条款](https://github.com/ptrlrd/spire-codex/blob/198a4ea1446c6e4e62a39aba46baa9a8c8776519/API_TERMS.md)

同日按同一稳定快照（198a4ea1446c6e4e62a39aba46baa9a8c8776519）补充状态参考图「逃脱大师」（ESCAPE_ARTIST，escape_artist_power.webp，SHA-256 为 d0b38db90cad45a759b82d7258f81f9757cc880bda02f4735c3f7e66b20576c7）及对应状态说明条目；并新增 `scripts/sync_sts2_powers.py`，按同一快照 `data/zhs/powers.json` 同步全部 265 个状态条目至本机缓存 `data/power-gallery/`（263 个可用图标模板、1 个同图别名归并、1 个无图标条目，逐项记录源地址与 SHA-256，不随仓库分发完整图片集）。图像等游戏素材版权归 Mega Crit Games。

同日按同一稳定快照（198a4ea1446c6e4e62a39aba46baa9a8c8776519）`data/zhs/monsters.json` 与 `powers.json` 更新 `scripts/build_kb.py` 并生成 `knowledge/敌人.md`（替代原 4 条目的 `第一章-敌人.md`），收录全部 115 个敌人的基础属性、初始状态、招式数值及中文转写的出招状态机规律（`attack_pattern`）。当时知识库共 **169** 条片段（卡牌 29、关键词 7、状态 13、敌人 115、遗物 5）。敌人招式与出招规律仅在玩家确认局面后的操作分析（`AnalysisService._sources`）、知识库问答与战后复盘中按需检索注入，不进入视觉识别（`VisionService`）请求，避免识图阶段将资料默认值误作当前画面像素真值。游戏数据版权归 Mega Crit Games。

## 2026-12-12 确认局面的决策资料增量

我按 [Spire Codex](https://spire-codex.com) 的稳定中文目录 `198a4ea1446c6e4e62a39aba46baa9a8c8776519` 核对了本轮新增条目。下表是固定提交中下载原文件的 SHA-256，不是本机旧版 API 缓存或玩家安装版本。数据版权归 Mega Crit Games；按社区资料的教育用途保留少量中文规则说明和出处，不分发完整数据。该快照的 API 条款针对托管服务，不替代上游代码许可（PolyForm Noncommercial 1.0.0），也不将游戏数据改授本仓库的 MIT 许可。

| 文件 | SHA-256 | 核对范围 |
|---|---|---|
| [cards.json](https://github.com/ptrlrd/spire-codex/blob/198a4ea1446c6e4e62a39aba46baa9a8c8776519/data/zhs/cards.json) | `54ee4a900bdadd014831a90b212783b46dad8bb4c125efe9da214207b42b7160` | `INFLAME`、`CLUMSY`；逐项核对原 30 张牌的名称与目标类型 |
| [powers.json](https://github.com/ptrlrd/spire-codex/blob/198a4ea1446c6e4e62a39aba46baa9a8c8776519/data/zhs/powers.json) | `784cfb773302d54057f97ab9c16f75f10fd5d4281e75deb3a2253f524408757d` | `HARD_TO_KILL`、`SWIPE`、`FLUTTER` 及 `ESCAPE_ARTIST` 计数语义 |
| [API_TERMS.md](https://github.com/ptrlrd/spire-codex/blob/198a4ea1446c6e4e62a39aba46baa9a8c8776519/API_TERMS.md) | `37b890977ca1cc5ccf1b29d60b77265b4adf006475121acd5680c2a88af564ff` | 托管 API 使用范围、代码许可说明及游戏数据归属 |

「燃烧」补自身目标和升级效果。「笨拙」属于诅咒，沿用不可打出规则；原始说明为空，结合 `Ethereal` 和 `Unplayable` 关键词解释，不把 -1 当实际费用。状态说明中的当前计数只取确认局面；「顺走」不推断被偷的张数或牌名。图标缓存、敌人条目和识图请求没有改变。

新增 5 个独立条目后共 **174** 个检索片段（卡牌 31，含诅咒；关键词 7、状态 16、敌人 115、遗物 5）。另有 31 条目标规则，不重复计作卡牌说明。`scripts/build_kb.py` 已同步选取范围和说明转写；目标表仍单独维护。`--offline` 使用本机各类缓存，默认联网则取接口当时的数据，均不保证等于上述固定提交。若只补几项，请先在临时目录生成并核对差异，不要用全量结果覆盖其他已核对条目。

### 2026-12-12 区分状态计数与规则示例

我对照本机 `data/knowledge_raw/powers.json` 中 `Counter` 的描述格式，调整 `scripts/build_kb.py` 的状态文本清理，并同步修改「恶魔形态、势不可当、下回合格挡、火焰屏障、薪火之源」五条已有说明。对「获得/造成」后以蓝色数字标出的点数，以及明确由 `Amount` 渲染的能量图标，改为只描述机制，不把示例数值写死。保留规则本身的比例和每回合固定递减量。未修改卡牌基础或升级说明，也未新增外部来源。本机旧缓存不等同于上表固定提交。状态发生在谁身上、当前计数是多少，只以玩家确认局面为准。

### 2026-12-13 跨牌库检索与确认后的状态说明

我复用上表的中文稳定快照 `198a4ea1446c6e4e62a39aba46baa9a8c8776519`，校验 `cards.json`、`powers.json` 和 `API_TERMS.md`，许可和 SHA-256 见上表。游戏数据仍归 Mega Crit Games，本次仅保留少量说明和出处。595 条卡牌快照仅在本机 `data/knowledge_raw/cards-198a4ea1.json`，不随本项目分发。安装方法见[部署指南](../docs/本地模型部署与训练指南.md#2-用确认局面测试决策)。

1. 保留原文件名 `铁甲战士-卡牌.md`，检索分类改为「卡牌」，条目列明原始 `color`。补 `STOMP`、`ULTIMATE_STRIKE`、`NEUTRALIZE` 和对应目标规则；对照固定版本同步「预备打击」「恶魔形态」的基础与升级效果以及「放血」稀有度。重名的「打击」「防御」在本快照五个角色间费用、目标和基础 / 升级效果相同，沿用随库代表条目，不据此认定玩家角色。当前费用、升级与状态仍以玩家确认值为准。
2. 新增 `IMBALANCED`、`PLATING`、`SLUMBER`、`ARTIFACT`、`AGGRESSION`、`MAYHEM`、`MINION` 与「临时力量」。后者是同名效果 `Temporary Strength` 的中文统称，正文参照 `SETUP_STRIKE`；“不直接相加”是避免未经核实重复计算的处理约定，不是游戏内部结算证据。身份仍按对应图标匹配，不能从英文名称推导出具体来源牌。
3. 共 **185** 个随库片段（卡牌 34、关键词 7、状态 24、敌人 115、遗物 5）。目标规则不重复计数。确认后的单步分析优先用随库同类别唯一同名资料，缺牌时才读取已校验缓存；没有把全牌库加入视觉提示、通用问答索引或复盘上下文。按牌名在本机精确查找，不从实拍记录或牌堆推断隐藏信息。

### 2026-12-13 补充确认局面所需的四项状态说明

我核对了本机 `data/knowledge_raw/powers.json`，SHA-256 与上表 `198a4ea1` 快照的 `784cfb77…` 一致，沿用该版本的来源与许可说明。四个名称、说明都与本机 `data/power-gallery/manifest.json` 一致，相应模板文件通过清单校验。下表是**模板文件**的 SHA-256，不表示模型在每张截图上都认出了该图标。

| 状态 | ID | 图标 SHA-256 |
|---|---|---|
| 埋地 | `BURROWED` | `42feb05d4a98126ba65f81b5d99b50a16d41265e9422eb7024a23e397a3435e7` |
| 幻象 | `ILLUSION` | `1639a55f87ee46d562cca4b802b586f0ec8c82173851942ca9b1aa092c5fdd67` |
| 缩小 | `SHRINK` | `6bbc5137c2263655ed65c10a59fdf3fda4dfa6638032dbd55099aafa80e23cdb` |
| 领地意识 | `TERRITORIAL` | `3eb69115ef3be1fb7b8f358b22fd3df1303f7697bfc3d6011914f99cedb3e89f` |

由 `scripts/build_kb.py` 的 `power_block` 生成这四条，随库片段增至 **189** 个（卡牌 34、关键词 7、状态 28、敌人 115、遗物 5）。只按已确认的状态名检索，不把层数、持续时间或敌人的行动规律带回识图。领地意识的力量数值取玩家确认的计数；缩小、幻象、埋地没有显示数字时不补 1。规则说明不等同于伤害计算器支持这些修正。

红色向下箭头与紫色牌形意图的区分，来自玩家当日提供的[杀戮尖塔 2 中文维基](https://sts2.huijiwiki.com)摘录和实拍核对，不是对整个站点或具体游戏版本的独立核验。仅使用图标含义和计数约定，不按怪物种类或招式表预测意图。

### 2026-12-16 血条小图标与确认后的状态检索

我复用 Spire Codex 中文快照 `198a4ea1446c6e4e62a39aba46baa9a8c8776519`。本机 `data/knowledge_raw/powers.json` 的 SHA-256 为 `784cfb773302d54057f97ab9c16f75f10fd5d4281e75deb3a2253f524408757d`，与上表固定版本一致。沿用上表的 `API_TERMS.md` 所列的使用范围，游戏数据及图片版权归 Mega Crit Games。本次不新增或分发图库文件。下列两个已有图标的名称、说明、文件校验值与本机清单相符，均实际加载；「幻象」见 12 月 13 日表。

| 新增的检索条目 | ID | 已有图标 SHA-256 |
|---|---|---|
| 接续 | `REATTACH` | `a727573b1ebbb01bd1a3539a560bb4284cbdd555876b4a2e5b2c01b174a6adbc` |
| 黑暗之拥 | `DARK_EMBRACE` | `4fdb18b4488a25eedf9746b7de915bda4df1f164f6a694d529e51af78c43faba` |

「接续」是独立状态，不能拿同名招式代替；保留该版本说明中的固定回合数与复活生命。「黑暗之拥」按计数描述抽牌，不把示例 1 写死。另依据 `description_raw` 中的正负分支和绝对值占位符修正「力量」「敏捷」的残缺句。单次伤害估算同步核对新的力量说明，适用范围未扩大。随库共 **191** 个检索片段（卡牌 34、关键词 7、状态 30、敌人 115、遗物 5）。我用看图草案模拟确认后的检索，核对状态条目与引用内容，不代表玩家已确认或模型已经作出决策。识图只用图标身份，不读这些效果文本。

### 2026-12-16 外形核对与计数状态

本次复用上文 Spire Codex 固定中文快照 `198a4ea1446c6e4e62a39aba46baa9a8c8776519` 和既有本机图库。我核对了本机 `data/knowledge_raw/monsters.json`（SHA-256 `baed63b17982997b9239c4c3d87bc2e6ab9ec80bbc6d2f029195333da2d4df64`）中两项敌人名称、标识与实际加载的外形模板；`powers.json` 校验值同上节。来源、使用范围与 `API_TERMS.md` 沿用前文说明，游戏数据及图片版权归 Mega Crit Games。未新增或分发图片。

| 类型 | 条目 | 既有模板文件 SHA-256 |
|---|---|---|
| 外形 | 墨宝 `INKLET` | `d6bb8b4b62124e2315ee2e930c548c97198d5ef022bc21dc27314b893b3ac8c1` |
| 外形 | 无厌沙虫 `THE_INSATIABLE` | `bfcaec415c1a965c8138ca0450edfc518db64914b878bb3548a3e475f22542fa` |
| 状态 | 滑溜 `SLIPPERY` | `6e967209be4b25a87939af359ed4e2806881c69a95f844d2c582a40483152a89` |
| 状态 | 沙坑 `SANDPIT` | `b5178359df6d365a97e3fe74abec0d163dcc2ce191acd7830fc7e52c6951ff9a` |

我用看图草案模拟确认后的检索，发现按敌名查到的文本会排除初始状态，因此另补两个状态条目。滑溜的触发次数取玩家确认值，不用怪物的初始次数，固定的 1 点生命损失仍保留。沙坑原说明只写所属敌人，计数作用未说明；条目中不据计数推断伤害或剩余回合是本项目的限制，不是新增的游戏规则。以上资料不用于识图或由状态反推敌人身份。本次共 **193** 个随库检索片段（卡牌 34、关键词 7、状态 32、敌人 115、遗物 5）。

### 2026-12-16 寄生物

我在同一固定快照 `198a4ea1446c6e4e62a39aba46baa9a8c8776519` 核对了 `powers.json` 中的 `INFESTED` 和实际加载的 `infested_power.webp`。两者的 SHA-256 分别为 `784cfb773302d54057f97ab9c16f75f10fd5d4281e75deb3a2253f524408757d` 和 `98cff14481bbaadb8ffc5bad3f89a776b189acd11fd54b1020ae427052e8cf0e`。沿用上文 Spire Codex 使用条款和 Mega Crit Games 版权说明，未分发新图片。补入一个状态条目后共 194 个片段。只有画面已识别或玩家确认该状态，操作分析才检索死亡触发规则，不预测召唤对象。

### 2026-12-17　灰烬打击、缓慢和沉睡

我复用上文 Spire Codex 中文快照 `198a4ea1446c6e4e62a39aba46baa9a8c8776519`、使用条款和 Mega Crit Games 版权说明。用已校验的卡牌缓存生成 `ASHEN_STRIKE` 条目和单体敌人目标规则，从状态快照生成 `SLOW` 和 `ASLEEP` 说明。校验了本机实际加载的状态和外形图，未新增分发素材。头顶双 Z 由原图笔画和位置判断，血条下的状态模板只用于各自的图标。不能从睡眠意图直接推断受击苏醒。

| 核对项 | SHA-256 |
| --- | --- |
| `cards-198a4ea1.json` | `54ee4a900bdadd014831a90b212783b46dad8bb4c125efe9da214207b42b7160` |
| `powers.json` | `784cfb773302d54057f97ab9c16f75f10fd5d4281e75deb3a2253f524408757d` |
| `slow_power.webp` | `501a22cafb5c86e550622eb7d4e2b9daea32d0da3fc7209bcc43ffabd822d69e` |
| `weak_power.webp` | `0ff6f2edc4b34a4388b7a7e874d5552eed48ee64780b4c0a91ff884c9eb3444f` |
| `asleep_power.webp` | `cba012df59c61660dc667458e71e4e33dbaa7ee9b138397508ea8996d62607c0` |
| `bygone_effigy.webp` | `55eebc307d7b868eff888e9c489195aeb14fe171fc605f7206cfb84cfb263a61` |

我核对了检索正文，灰烬打击普通版基础伤害为 6，消耗牌堆每张牌另加 3，升级版每张另加 4。缓慢按本回合出牌数增加所受攻击伤害。当前数值只取画面或玩家修订。随库检索实际加载 197 个片段，含 35 张卡牌、7 条关键词、35 条状态、115 个敌人和 5 件遗物。

### 2026-12-17　痛殴与同场消耗候选

我复用上文 Spire Codex 中文快照 `198a4ea1446c6e4e62a39aba46baa9a8c8776519` 和使用条款。核对过上表卡牌、状态及缓慢图标的 SHA-256。用固定卡牌快照逐项对照 `THRASH` 的卡牌正文与目标规则，普通版 4 点两次，升级版 6 点两次，消耗随机攻击牌并增加这张牌的伤害。快照未说明所有动态伤害、复制和多段牌的取值方式。项目只对固定单段攻击给出带条件的同场推测。游戏资料版权归 Mega Crit Games，未新增图库文件。随库实际加载 198 个片段，其中卡牌 36 张。

### 2026-12-17　横冲直撞

我核对了同一稳定快照 `198a4ea1446c6e4e62a39aba46baa9a8c8776519` 中的 `PLOW` 和本机匹配所用的 `plow_power.webp`。状态数据 `powers.json` 的 SHA-256 为 `784cfb773302d54057f97ab9c16f75f10fd5d4281e75deb3a2253f524408757d`，图标为 `317e7ab2293798c97dda93bdffe1be666ade7ead0879b4a5faad7550287166f9`。沿用上文 Spire Codex 使用条款和 Mega Crit Games 版权说明，未新增分发素材。随库检索实际加载 199 个片段。新增条目只解释触发条件，生命阈值取画面读数或玩家核对值。

### 2026-12-18　玩家昏眩

我核对了同一份 Spire Codex 中文快照 `198a4ea1446c6e4e62a39aba46baa9a8c8776519` 的 `powers.json`，SHA-256 与上节一致。`RINGING` 对应玩家状态「昏眩」，类型为 Single，出牌上限来自规则文字，无需从图标旁读取数字。实际匹配使用本地 `ringing_power.webp`，SHA-256 为 `b6fbd66692b31b5560478f3f7a3f8e6f869918593dfc1823addba37054bbe4ac`。沿用上文 Spire Codex 使用条款和 Mega Crit Games 版权说明，未新增分发图片。补入条目后随库检索加载 200 个片段。

### 2026-12-20　惊逃的回合末效果

我核对了同一固定提交的中文 `powers.json`，SHA-256 为 `784cfb773302d54057f97ab9c16f75f10fd5d4281e75deb3a2253f524408757d`。状态 `STAMPEDE` 是计数型增益，数量以画面读数为准。卡牌与状态虽同名同编号，仍分开检索。本机实际使用的 `stampede_power.webp` 和 `weak_power.webp` 校验值分别为 `640a17894c2917f8d3389fbd7866577455f6c11919a8fc29ee2eba40cf7828d6` 和 `0ff6f2edc4b34a4388b7a7e874d5552eed48ee64780b4c0a91ff884c9eb3444f`。沿用前述许可和版权说明，没有新增分发图像。补入状态后共 201 个检索片段。

### 2026-12-20　被遗忘的仪式与受伤

我对照了两份 Spire Codex 中文卡牌资料。固定提交 `198a4ea1446c6e4e62a39aba46baa9a8c8776519` 的 `cards.json`（SHA-256 `54ee4a900bdadd014831a90b212783b46dad8bb4c125efe9da214207b42b7160`）将 `FORGOTTEN_RITUAL` 写成无条件回能。本机留存的 `/api/cards?lang=zhs` 文件（SHA-256 `68710d545e5744d986cdd0139ec2b2b0f21a21af2985a852d3f1c4cee8aada96`）在两个版本的牌面上都写明需要本回合此前消耗过卡牌。该缓存没有可核实的提交号。此次画面中打牌前有 1 能量，消耗堆为 0，出牌后能量为 0，消耗堆为 1，与条件版相符。回能数值 3 和升级后的 4 来自资料，未在这一次出牌中触发。

我采用条件版说明，重建条目时仅对该牌缺少条件的单句回能说明补足前提。两份资料都将 `INJURY` 标为不能被打出的诅咒。随库卡牌说明与目标表各 38 项，检索共 203 个片段。沿用上文的 Spire Codex 使用条款和 Mega Crit Games 版权说明。

### 2026-12-20　地狱狂徒与黏液

我核对了 Spire Codex 固定提交 `198a4ea1446c6e4e62a39aba46baa9a8c8776519` 的中文卡牌和状态快照。卡牌文件 SHA-256 为 `54ee4a900bdadd014831a90b212783b46dad8bb4c125efe9da214207b42b7160`，状态文件为 `784cfb773302d54057f97ab9c16f75f10fd5d4281e75deb3a2253f524408757d`，本机匹配使用的 `hellraiser_power.webp` 为 `dc4322fd3232d39df489fdf14019ba936f580738230361e81e99d6097fb09d0c`。使用范围、许可与游戏数据版权沿用上文说明。

`HELLRAISER` 的卡牌和状态分开检索。能力本身不抽牌，随机目标在之后抽到相应牌时才出现。状态是单一增益，无需补填计数。另收录 `SLIMED` 的目标规则和牌面，保留其抽牌与消耗。离线重建核对了 40 张牌、7 个关键词和 39 个状态，连同敌人与遗物，随库检索共 206 个片段。
