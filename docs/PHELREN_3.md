# Phelren 3

`Garden-of-Thorn` 和 `GTN-AI` 两个仓库都使用 `phelren-3` 分支。目标为游戏服的原版普通 1v1，保留旧 Python 工程供查阅。新训练不用旧 Python 规则，也不依赖 V24 的训练源码或线上对局。

## 规则边界

1. 游戏仓库的 Rust `Draft`、`Game` 负责给出本席位看得到的状态、可选动作和实际结算。选事件、刷新、选牌、事件子选、换牌、战斗都用同一接口。确定性动作在 Rust 内执行。批量模拟跳过人工等待和倒计时。
2. 实战与离线共用公开历史、连续空过约束和初始策略。手牌在真正提交后才进入历史。预选中若有可执行方案则不向模型提供无代价的撤销，防止重复选择。手动玩家仍能取消。大规模多选只覆盖有界子集，指定牌序用循环排列，界面自定义交互仍允许规则默认操作。并未穷举一切可能操作。
3. 每条数据保留一次决策所在的整局、席位和策略身份。训练特征只从可见投影和菜单提取。随机种子、动作标注、终局结果及策略身份只供分组、监督和审计。模型将同一局面的候选动作一起打分，价值头估计本方的终局结果。推理端只接受规则和卡包指纹匹配的模型。
4. 驱动器只记录完整对局。任一步失败或达到 2048 步上限都会报告种子，退出码非零。丢弃本批，定位后重跑。策略表现只在未用于训练的种子上做换座比较。不要把模仿一致率当胜率。

## 单向可见

默认 `--view a` 跟随 A 方策略换座。A 能看到对手已经生成的开局选项、选牌进度、手牌、按抽取顺序排列的牌堆、弃牌与放逐区等对局信息，B 仍按玩家规则观察。只记录 A 方样本，双方共用同一权重时也一样。新数据需要支持 `full_view` 的 Rust 离线引擎。

比较两代模型时用 `--view both`，只允许评估。两边都按玩家规则评估用 `--view none`。单测信息优势时可给 A、B 指定同一个权重并用 `--view a`。同一个训练缓存不能混入不同视角的样本。

要分开测量开局和战斗对信息的利用，可在相同的 `.pt` 权重、相同种子上加 `--opening-view`。它只覆盖第 0 回合，包含换牌。以下两种比较均要求两边换座、按最高分选招、不写样本，并使用支持分阶段视野的离线引擎。

| 参数 | 第 0 回合 | 第 1 回合起 |
| --- | --- | --- |
| `--opening-view both --view a` | 双方完整视野 | 仅 A 完整视野 |
| `--opening-view a --view both` | 仅 A 完整视野 | 双方完整视野 |

第一行使用相同权重时，两局开局操作相同。第二行用于检查只在开局多看对方信息的差异。若权重仅训练过完整视野，遮挡输入也会改变模型熟悉的特征分布，结果无法单独归因为信息本身。需要固定外部开局时仍用 `--shared-opening`。

视角从采样缓存写入权重和 ONNX 元数据，推理健康接口通过 `opponent_view` 声明。AI 房间核对规则及卡包指纹后，只向声明 `full` 的全流程策略提供额外局面，普通玩家和观战端的接口不变。旧版公开视角权重只可在对应旧引擎中做对照。

### 战斗状态扩展

自游戏分支 `56ceed21` 起，`effects` 存放非零的战斗层数、限制和致命保护。可区分绷带生效中和即将结算死亡。新增的状态使用独立的嵌入区间，自己和对手分开编码。旧模型依然要求配套旧引擎。

如果从游戏提交 `8270673a` 的双阶段模型继续训练，先保留旧二进制，编译上述新版，再在仓库根目录运行以下命令。`PACK` 指向同一套已签名的原版模组和验签公钥，`OLD` 指向旧权重目录。

```bash
python -m tools.extend_phelren_effects --previous-engine "$OLD_BIN" --engine "$BIN" --game "$GAME" \
  --vanilla "$PACK/Vanilla Cards.gtnmod" --public-key "$PACK/public.pem" \
  --opening "$OLD/opening.pt" --battle "$OLD/battle.pt" \
  --seed 3600001 --games 256 --out runs/effects-start
```

它把新嵌入初始化为零，用两套引擎重放相同行动，核对模组、原有局面、每次合法操作、策略分数和终局。抽样一致后写出训练起点及 `proof.json`。这项核对只适用于此次新增输入，无法证明其他版本的规则等价。游戏规则或牌池有实质变化时，另行适配和评估。后续采样、训练缓存、验证对局和 ONNX 导出都要使用新引擎产生的数据。

游戏提交 `6531fa14` 调整了菜单构造以减少拷贝。仅在确认投影及规则含义都没变的重构中，给上述命令加 `--same-projection`，使用重构前后的两个可执行文件和原权重。此模式连已有的 `effects` 也逐项比较，抽样通过时保留全部网络参数、模型摘要和训练父版本，以便继续换座复测。复核局数、两个实际引擎的指纹均保存在证明中。推理时仍严格核对指纹。

离线模拟按 Rust 进程分别维护可见卡牌字典。常规压缩只对未改动的牌堆卡生效。双方和续打策略都用模型时，驱动还会请求压缩选牌池、已选牌和可见手牌，并跳过基线打分。组牌和战斗使用各自的卡牌定义。遇到随机组牌、旧模型、共享开局或基线策略时，保留基线所需的完整输入。

字典编号只用于传输。Python 按进程输出顺序还原卡牌和槽位，再分发到对局。回到存档点时保留字典，重启进程时清空。被遮蔽或有实例修改的牌按原可见规则输出。旧引擎可继续发送完整对象。策略、训练样本和线上协议都使用完整 v3 投影。

更换这版引擎时仍需用 `--same-projection` 对照原引擎。对照会保留组牌及战斗的修正权重，逐项比较局面、模型输出与终局。旧实验数据仍应使用原实验的引擎和权重来复现。

## 本地生成与训练

在 GTN-AI 根目录运行。使用 Python 3.10+ 和含 CPU PyTorch、NumPy 的环境。示例用 Bash，构建时按实际目录设置 GAME 和 BIN。正式候选要显式指定与目标服匹配的签名原版包及其验签公钥。省略这两个参数可测试本地默认卡包，产物指纹可能不同。

```bash
set -e
GAME=../Garden-of-Thorn
(cd "$GAME" && cargo build --release --locked -p gtn-server --features lab)
BIN="$GAME/target/release/gtn-server"
ENGINE=(--game "$GAME" --engine "$BIN")
# ENGINE+=(--vanilla "/pack/Vanilla Cards.gtnmod" --public-key /pack/public.pem)
A=("${ENGINE[@]}" --workers 2 --batch 32)
mkdir -p runs
python -m gtn_ai.p3.arena "${A[@]}" --pairs 100 --seed 72001 --policy-b random-draft
python -m gtn_ai.p3.arena "${A[@]}" --games 800 --seed 101 --output runs/open.jsonl.gz
python -m gtn_ai.p3.train runs/open.jsonl.gz --cache runs/open --output runs/seed.pt --epochs 5
python -m gtn_ai.p3.probe --cache runs/open --device cpu
```

`baseline` 根据可见的费用、牌组、负担和效果选牌，换牌时参考首回合预计能量。训练集以此为初始示范。目标是先给学习一个起点。每 2048 个决策分片一次，训练与验证按完整种子隔离，包含两种座次。缓存可用 `--prepare-only` 单独生成，再省略输入文件重复训练。每批使用全新的路径，不覆盖旧候选。

`random-draft` 均匀随机选择事件、牌，不刷新，不换牌，子选择使用首项。可以选用 `v24:/path/model.onnx` 和 `v24-random:/path/model.onnx` 做第二组对照，需要对应权重和外部数据。这两项仅在战斗中调用旧模型，扩展多选均由 Rust 初始策略处理。适用于隔离开局的影响，无法完全复刻老服务的超时与子选择。搭配 `--pairs` 和 `--shared-opening` 时，双方都用同一套初始策略开局，由各自的模型接管战斗。为防止把混合策略当作单模型样本，该模式只输出评估统计。

### 复用同一局的相同选择

要比较两个 P3 版本面对同一对手的表现，可以给 `arena` 增加 `--reference-a`。每次换边都从头发牌。两版首次选择不同动作时保存决策前的局面，A 局结束后回到该点，让对照版接管之后所有选择。对手策略、座位、视野与短线检查选项相同。若整局都选得一样，两份报告直接使用同一结果。

```bash
python -m gtn_ai.p3.arena "${ENGINE[@]}" --policy-a 'opening.pt|candidate.pt' \
  --reference-a 'opening.pt|incumbent.pt' --policy-b 'other.pt' \
  --view a --by-seed --pairs 300 --seed 190001 --batch 64 --workers 1 --processes 3
```

主报告仍是 A 的成绩。`matched.reference` 是对照版结果，`matched.difference` 是 A 减去对照版的平均得分，`matched.paired_standard_error` 按换边后的同组差值计算。只有一对时省略标准误。`matched.shared_decisions` 统计省去的重复决策，`matched.simulated_decisions` 统计实际模拟的决策。两版在同一台机器上交替执行，计时和吞吐只在 `matched` 下汇总。

这种方法适合只改战斗局部选择的版本。`iterate --fixed-opening` 自动为同对手的两场评测复用开局，直接交锋保持独立。修改早期组牌时可能很快分歧，节省的时间较少。该功能要求模拟器支持保存局面，只适用于贪心换边评测，不与动作采样或样本导出混用。

两个 P3 模型直接换座交手时，可使用 `--share-seats`。要求双方视野和斩杀检查设置一致，例如 `--view both --finish both`。首次分歧后分别续打，第二局的胜负和动作统计按换座后的模型归属计算。报告中的 `decisions` 仍按完整两局计数，`shared_decisions` 为省下的重复决策数，`simulated_decisions` 为实际模拟数。与 `--reference-a`、`--opponent-drafts` 互斥。固定开局模型的自动轮换在直接交手时使用此选项。

### 短线斩杀检查

`--finish a` 给 A 开启检查，`--finish both` 给双方开启。仅用于贪心评估，检查方需要在战斗阶段拥有完整的对手视野。参数默认关闭。训练、采样和记录模型轨迹时保持关闭，避免混入未经模型选择的动作。

```bash
python -m gtn_ai.p3.arena "${A[@]}" --policy-a 'opening.pt|battle.pt' --policy-b 'opening.pt|battle.pt' \
  --pairs 200 --seed 180001 --view a --finish a --by-seed
```

服务端可给推理进程加 `--finish-search`。健康检查的 `finish_search` 通知配套游戏服在请求打分前检查当前动作。需要支持开局的完整对手视野模型。检查由规则进程完成，单独加载 ONNX 只会运行网络和已训练的比较器。

普通单挑中，双方均未失明、己方手牌没有单牌遮蔽、对手生命不超过 40 且存在多个可选动作时，规则引擎优先试算直接威胁，逐步扩大备选范围。每次决策最多模拟 72 个动作，任一条线路最多 8 步。后续节点按相同顺序从小到大搜索，避免上一步认定有解，轮到下一步却找不到同一条线路。

要证明本回合能赢，必须覆盖对手所有合法反制，包括放弃反制。涉及随机结果、己方牌堆变动或无法完整检查的回应分支会放弃该线路。只提交当前合法菜单的第一步，之后重新判断。预算用尽仍无法证明时照常询问模型。对局本身的随机数、牌序和玩家操作不变。

每一方的 `actions` 中，`finish_actions` 是采用的动作数，`finish_games` 是至少触发一次的局数，`finish_misses` 是触发后未获胜的局数。零值可省略。统计增益时在相同种子和座次上关闭检查再比较，不能把触发次数当成多赢的局数。

### 按给定牌组换座

用带 `fixed_draft` 能力的离线实验引擎，给 `gtn_ai.p3.arena` 传 `--pairs N --fixed-drafts lineups.jsonl --by-seed`。每行是按座位顺序排列的两项数组，文件共 N 行。每项只需以下字段。

- `event` 为开局事件定义 ID。
- `cards` 为事件改牌前按选取顺序排列的卡牌定义 ID。两边共享牌型顺序，事件可能截短其中一边。
- `edit` 为需要时提交的事件子选择对象，其余情况可省略。

不传录像文件、实例 ID 或账号信息。牌组来源与比赛记录留在受控目录，不随训练包分发。对手端能看到的信息仍由 `--view` 控制。引擎校验配额、唯一性和子选择，按当前规则发新手牌，同一个种子固定牌组和发牌，双方策略交换座位。默认各自决定换牌，加 `--shared-opening` 则统一换牌策略。

该模式只做评估，不能采样或导出训练对局。它适合隔离战斗策略，不能据此评价选牌能力或估算真人胜率。对同一配置反复发牌时先把各次换座得分按原配置平均，再统计误差。报告记录顺序敏感的牌组摘要，便于检查对照组是否一致。

### 只固定对手的组牌

用支持 `opponent_draft` 的离线引擎，给 `gtn_ai.p3.arena` 传 `--opponent-drafts opponents.jsonl --pairs N --by-seed`。每行放一份上述格式的牌组对象。B 带着这副牌换座，A 每次自己选事件、组牌和改牌，双方按正常规则换牌和战斗。不能与固定双方牌组或统一换牌同时使用。

A 确认开局事件后，B 的事件才公布。完整视野只展示 B 到相同进度已选的牌，省略没有历史记录的候选和重抽次数。B 的选牌顺序决定共同牌型序列，缺失的尾部按剩余配额随机补全。A 的候选与最终发牌使用各自的随机序列，方便同种子更换策略做比较。B 的牌组来自历史，换牌和战斗仍由指定策略决定。

这是受控评估。用同一份记录、同一批种子、相同视野和同一对手分别测两个版本。既看按牌组平均的差异，也看按牌组提供者等权的结果，避免高频玩家占主导。多次发牌或双方来自同一场的记录不能全部当成独立样本。受控评估与全流程对手组分开报告，不折算真人胜率。

用 `python -m gtn_ai.p3.panel --lineups before.json after.json groups.jsonl` 比较两次 `--by-seed` 的结果。分组文件每行对应一个种子，按牌组文件顺序写原局的本地编号。若只固定对手，也可统一写成 `[原局编号, 组牌者编号]`，一并计算每位玩家等权的得分差。只用本批临时非负整数编号，分组信息不传入游戏或策略，也不写入评估结果。

同一来源重复发牌时先取平均，再对原局或玩家等权。给出两种编号时，工具分别按原局、玩家聚类估计 95% 区间，便于判断变化是否依赖少数玩家。不把两个区间当成两次独立验证。两个版本的对手、种子、牌组摘要、规则和视野必须匹配。

结果还列出每组原始牌组数、实际换座对局对数的范围。`leave_one_out` 是每次排除一组后得分差的最小值和最大值。若少数人只提供过一副牌，等权时可能会把一次发牌运气放大。可先用以下命令让这些人的每副牌获得更多发牌机会。

```bash
python -m gtn_ai.p3.panel --balance opponents.jsonl groups.jsonl balanced --min-pairs 128 --seed 918004
```

输入为每人每局一副原始牌组，分组用两列编号。工具对同一个人的每副牌重复相同次数，直到每人至少有指定数量的换座对。用输出的总对数和 `balanced/opponents.jsonl` 跑两版，保持相同的新种子范围，再用 `balanced/groups.jsonl` 分析。命令的种子只控制排列顺序。重复发牌可以减小起手牌的影响，不能增加独立玩家或原始牌组的数量。

要检查升级收益是否取决于陪练，给两种陪练各跑一次旧版和新版。同一批的四次评估共用牌组顺序、换座种子和视野。

```bash
python -m gtn_ai.p3.panel --cross old-a.json new-a.json old-b.json new-b.json groups.jsonl
```

`first` 和 `second` 分别列出对两种陪练的变化。`interaction` 先在同一个种子上计算两次升级的得分差，再用第二种减第一种。正数表示升级在第二种陪练上收益更大。多个批次可重复传入 `--cross`，种子范围互不重叠，分组编号跨批次保持一致。陪练行为与真实玩家仍会有差异，不能据此推算真人胜率。

如果双方都自己组牌，在四份带 `--by-seed` 的完整对局报告上使用同样的比较。

```bash
python -m gtn_ai.p3.panel --cross-seeds old-a.json new-a.json old-b.json new-b.json
```

四场实验使用相同的种子范围、视野和规则。每个种子交换座位后只计一对。与 `--cross` 不同，初始随机数相同仍可能选出不同的牌组，因此这里衡量的是从选牌到战斗的整体变化。若要单独比较出牌，请固定双方牌组。多批数据可重复传入 `--cross-seeds`，批次间的种子不可重叠。

## 持续改进

### 配对试验与训练

当模型很少尝试其他动作时，用同一种子、座位、对手和后续策略跑两局。实验局在抽中的决策点改选另一个合法动作，其余时刻仍交给原来的策略。记录两局的得分差，平局按半分计。若到达决策点时双方局面不一致，整批报错。后续局面可以因这一步不同而改变。

```bash
python -m gtn_ai.p3.trials "${ENGINE[@]}" --stage draft --seed 500001 --trials 3072 \
  --policy-a runs/seed.pt --policy-b baseline --output runs/draft-fixed.jsonl.gz
python -m gtn_ai.p3.trials "${ENGINE[@]}" --stage draft --seed 504001 --trials 3072 \
  --policy-a runs/seed.pt --policy-b runs/seed.pt --output runs/draft-mirror.jsonl.gz
python -m gtn_ai.p3.improve runs/draft-{fixed,mirror}.jsonl.gz \
  --init runs/seed.pt --cache runs/open --output runs/draft.pt
python -m gtn_ai.p3.iterate "${A[@]}" --init runs/seed.pt --candidate runs/draft.pt \
  --dir runs/draft-screen --pairs 200 --seed 508001
python -m gtn_ai.p3.iterate "${A[@]}" --init runs/seed.pt --candidate runs/draft.pt \
  --dir runs/draft-retest --pairs 500 --seed 510001
```

每次聚焦一类决策。可选开局事件 `opening`、组牌 `draft`、事件子选择 `edit`、换牌 `mulligan`、战斗 `battle`。默认在目标决策前保存一次局面，打完后从相同局面换招。若对局在目标决策前结束，只跑一局且不生成标签。采集对照需要支持 `checkpoint` 的新版离线引擎，普通对战可以继续使用旧引擎。`improve` 用岭回归估计改选后的得分变化，扣除不确定性后仍有收益才更新目标。可用 `--context` 加入原网络提取的局面与动作交互特征。训练时在旧局面上同时约束原策略分布和价值输出，减少其他环节的退化。额外的回归模型只在训练时使用。

组牌采样按剩余选牌数与可用刷新次数之和抽取决策序号，避免前面刷新后练不到最后几张牌。未用完刷新次数时，超出实际局长的序号不产生样本。所有阶段都可用 `--close-margin` 对比分数接近的不同选择，`iterate` 的 `--random-trials` 预留一部分随机探索。各阶段分差量级不同，建议分开采样。只有战斗可试同回合的第二步。

给 `trials --stage draft` 加上 `--align-draft`，可让同一局的两条路线按座位、选牌轮次和重抽机会配对随机抽样。这样改选一次重抽时，对手后续抽到的牌和先手判定较少受到随机序列错位的影响。每张牌的资格、权重和重抽消耗仍由游戏处理。只在离线采样时启用。模拟器不支持时会报错。正式对局和普通换座评估继续使用游戏默认的随机序列。

给 `--stage draft` 加 `--contrast draft_menu --align-draft`，每局均匀抽取一次选牌。从同一个检查点逐一试完可选卡牌和合法重抽，其余决策仍由原策略完成。这个模式只用一个检查点，`--sites` 保持默认值 1。输出中的 `compared` 统计其他选择的条数。计算策略提升时，每局只使用新策略选中那条分支相对于原选择的差值，不能将同一局的多个候选视为独立对局。

给 `--stage opening` 加 `--contrast opening_menu --align-draft`，可以用同一方法比较一次开局事件菜单里的全部合法选项，包括刷新。多次刷新时均匀抽取一次菜单，保留 `--sites 1` 和完整采样率。

同一局中，开局事件与选牌共享重抽机会。要估计用掉一次机会的代价，给 `--stage opening` 加上 `--contrast reroll_opening_event --align-draft --sites 3`。双方刷新事件时各用独立的随机序列，后续组牌和发牌也配对。两条路线中对手仍可根据公开的事件改变选牌。只有手里还有刷新机会时才做对照。重复出现的选择都计入各自的原局。

也可以给 `trials` 指定 `--proposer runs/alternative.pt`，在另一个同规则全视野模型有不同意见时，比较这两个选择。同批对局只在 A 的待比较决策处一起征求建议，恢复存点或续打分支时不再询问。两条路线做出这个选择之后都继续使用原策略。不能同时指定 `--contrast` 或 `--close-margin`。

想知道是否值得消耗一次机会时，在 `trials` 用 `--contrast` 指定比较对象。战斗的 `response` 比较反制与放弃反制，`end_turn` 比较出牌或触发装备与结束回合。组牌的 `draft_reroll` 比较拿牌与重抽。原动作已是放弃、结束或重抽时，另一条路线选择模型打分最高的其余合法动作。否则用 `--contrast-rate` 控制抽查比例，默认全采。这个比例只影响取样，不影响正常对局。不能和 `--close-margin` 同用。

在 `trials` 或 `iterate` 中设置 `--sites 3`，可在一局开局事件、组牌或战斗中抽取最多三个位置。离线引擎在原局保存局面，打完后分别回到各个位置尝试另一种选择。每条分支从原局出发，前一个位置的改选不会带到后一个位置。后续选择也不会重复成为原局的抽样点。默认一个位置，支持多个位置的引擎会声明上限，目前每局最多八个。

在 `trials` 里选用 `opening`、`draft` 或 `battle` 时，可加 `--uniform-sites`。它扫描所选阶段，在符合条件的位置中均匀抽取最多 `--sites` 个，无需提高每局的存档上限。比如一局有 20 处符合条件，设为 5 时每处被选中的概率都是 1/4。使用 `--contrast-rate` 时，先按该概率筛选，再在留下的位置中抽样。靠后的选择可能覆盖先前保留的存档，记录顺序不代表决策顺序。

例如，组牌时加上 `--align-draft --uniform-sites --close-margin 6`，只在首选和次选的分差不超过 6 时比较它们。这样能集中采样分歧较小的位置，训练时可以与随机备选混用。评估仍须覆盖全部决策。

每条记录的 `eligible_sites` 是该原局符合条件的位置总数。估计每个候选位置的平均收益时，按该数除以本局实际抽取数加权。只比较每局的平均变化时，先在局内取平均。两种统计都需要把来自同一原局的分支放在一起。

`--trials` 仍指不同开局种子数。`sampled_games` 是至少采到一个位置的原局数，`compared` 为实际比较的位置数。没有额外对手续打时，完整局数等于未跳过的原局数加上 `compared` 和 `followups`。同一局所有位置一起写入一行，共享一次原局成绩。它们不是独立战绩，验证时必须按种子分组，晋级只看独立换座复测。

用 `trials --stage draft --require-event vanilla:magic_acceleration` 只收集 A 实际选了魔力加速的组牌样本。`--require-event` 可重复，匹配其中任一事件，适用于事件选择之后的阶段。`--skip-empty` 可在战斗开始时结束未采到任何战前选择的原局。两项都需要支持 `discard` 的离线引擎。报告分别用 `skipped_event` 和 `skipped_empty` 记录跳过的开局，缺省为零。这些开局不产生胜负或局面记录。筛选后的数据只回答该条件下的问题，评测仍要用未筛选的换座对局。

`iterate` 默认在估计收益时使用旧模型的局面特征。组牌可以试 `--no-context --ridge 96 --caution 0.4`，仅依据动作特征估计两项选择的收益差。部署时网络仍然读取完整局面。`--ridge` 越大，越抑制少量记录造成的极端估计。`--caution` 越大，改选需要的证据越强。单独调用 `improve` 时默认关闭 `--context`。

也可直接用两条路线的结果训练。在 `improve` 或 `iterate --stages` 中指定 `--preference-weight 3 --epochs 3 --lr 0.0006`，只调整实测动作相对于原模型的偏好。胜负相反时权重为 1，胜负与平局之间的比较权重为 0.5，同分不贡献偏好梯度。该参数控制偏好损失相对旧策略约束的权重。每条记录的原动作必须与起始模型相符。此方法不使用历史样本、回归估计或额外推理网络，仍需独立复测。

```bash
P='runs/draft.pt|runs/battle.pt'
python -m gtn_ai.p3.trials "${ENGINE[@]}" --stage battle --contrast response --sites 4 \
  --policy-a "$P" --policy-b "$P" --seed 1100001 --trials 1536 --output runs/response.jsonl.gz
python -m gtn_ai.p3.trials "${ENGINE[@]}" --stage battle --contrast end_turn --contrast-rate .21 --sites 4 --uniform-sites \
  --policy-a "$P" --policy-b "$P" --seed 1102001 --trials 1024 --output runs/tempo.jsonl.gz
python -m gtn_ai.p3.improve runs/{response,tempo}.jsonl.gz --init runs/battle.pt --cache runs/open \
  --preference-weight 3 --epochs 3 --lr .0006 --seed 1104001 --output runs/challenger.pt
```

组牌时还可以记录双方换牌前的实际牌组和手牌。训练器按种子分成五组，轮流用另外四组估计卡牌、费用曲线和开局事件的配合。比较同一选择之后两副最终牌组的得分，默认取 72% 的估计差值和 28% 的实战差值。后续选牌和起手信息只用于训练标签。预测时依然只读当前菜单和可见局面。

```bash
python -m gtn_ai.p3.trials "${A[@]}" --stage draft --trials 1536 --seed 810001 \
  --policy-a 'runs/draft.pt|runs/battle.pt' --policy-b 'runs/draft.pt|runs/battle.pt' \
  --sites 6 --align-draft --record-positions --output runs/picks.jsonl.gz
python -m gtn_ai.p3.improve runs/picks.jsonl.gz --positions runs/picks.positions.gz \
  --init runs/draft.pt --cache runs/open --output runs/candidate.pt \
  --draft-targets cards --ridge 96 --caution .75
```

`--positions` 需包含每一份组牌对照对应的发牌记录。可额外传入只含原局的独立发牌记录来估计牌组胜率。种子不能重复，同一个原局及其所有分支必须保存在同一个文件内。

若两条路线的对手牌组、先手或随机起手也发生变化，可给 `improve` 加 `--isolate-deck`。训练器用相同的折外估计器再给己方整副牌评分，按手牌张数计算每种牌的期望起手数量。只在同一对局内减去两条路线间这部分运气差异的估计值。若目标是学习起手排序本身，请保留原始发牌评价。

训练组牌时可用 `--draft-targets cards` 保留原策略对是否刷新的判断，训练它在决定拿牌时挑更好的牌。刷新消耗全局次数，不同候选池、剩余轮数下的价值并不相同。此选项只限制训练标签，推理仍由同一网络选择，实际刷新次数可能小幅变化。`--draft-targets tested` 只允许改成在该局面实际打完对照的另一项，包含刷新。此时采样的原选项必须与初始策略一致，较早版本的样本放到 `--evidence`。`--draft-targets budget` 会一起训练拿牌和刷新，用剩余次数、还需选几张、当前候选和已选牌类型估计本次刷新的价值。只给实际有刷新按钮的菜单增加训练特征，推理开销不变。默认 `all` 会在整个菜单估计各选项。可在 `improve` 或包含 `draft` 的 `iterate` 中选择。

多核 CPU 可以给 `arena`、`trials`、`iterate` 加 `--processes N`，建议先用 `--workers 1`。每个进程各自加载策略并启动 `--workers` 个 Rust 模拟器。总数要适合当前 CPU 和内存配额。小样本通常不值得启动多个进程。`iterate` 在加速卡上评估时只用一个进程。

同一发牌的换座、固定牌组和分支留在同一进程。各段通过完整性、规则和模型校验后才合并到目标文件。用相同种子检查每局行动和结果。并发可改变输出行序和批次形状，浮点预测可能有微小差异。

大量战斗轨迹可以先用 `PHELREN_PACK_WORKERS=3` 并行提取局面特征。主进程按文件顺序合并词表和数据块，核对双方分支起点，保留原有的折分组和特征顺序。默认一个进程，范围 1 至 32。此设置与训练进程数独立，两个阶段依次执行。

战斗位置价值按种子分成五折。同一折的两次训练都从该折专用的种子开始。设置 `PHELREN_FORECAST_WORKERS=3` 可让 CPU 同时训练三折（默认 1，最多 5）。输入矩阵在临时目录保存一份，由各进程只读映射。内存还需容纳每个进程归一化后的矩阵。在内存或临时空间有限时保留默认值。

加速卡上可设置 `PHELREN_FORECAST_GRAPH=1`，预热后用固定计算图重放整批训练，尾批仍逐步执行。每批都重新索引并使用新的 dropout 掩码，检查梯度是否有限。不同优化器执行方式可能导致舍入差异，缓存按开关隔离。比较候选时固定此开关。

`improve` 和分阶段的 `iterate` 默认在 CPU 更新权重。`--device cuda` 可把反向传播和优化器放到兼容加速卡上。规则模拟、采样策略、配对收益和不确定性估计仍在 CPU 上。保存的候选可以在 CPU 复测。

初筛和复测都通过再换起点，下一轮从新起点重新生成对照。轮换固定对手、最新策略和较强的历史版本。用未参与选择的种子复测，并检查与旧版本之间是否相互克制。连续失败要换实验方向。不要反复用同一组胜负挑参数再把它当成最终成绩。

### 让组牌兼顾不同对手

用不同种子分开采集两组模拟对局。第一组可以用历史策略和自我对战，第二组用独立的公开视野陪练，模拟不同的选牌和反制习惯。不要用最后的验证对局来训练。

```bash
python -m gtn_ai.p3.improve runs/picks.jsonl.gz --field-trials runs/field.jsonl.gz \
  --positions runs/{picks,field}.positions.gz --init runs/draft.pt --cache runs/open \
  --draft-targets budget --field-weight .58 --disagreement .34 --position-weight .5904 \
  --ridge 96 --caution .58 --output runs/balanced.pt
```

训练器分别估计两组里的换招收益。上例给第二组 58% 的权重，再扣除两组收益差绝对值的 34% 及估计误差惩罚。默认权重为 50%，分歧惩罚为 25%。额外的 `--evidence` 仅参与第一组估计。不同牌可以从同名牌数量、对手已经选的牌和费用分布中学到不同取舍。这些额外特征只用于产生训练目标。导出后不需要识别玩家或加载陪练。

比较开局事件时也可用 `--field-trials`，省去 `--draft-targets budget` 和 `--positions`。训练会区分当前剩余几次刷新，按两组对手分别估计收益。若只比较刷新或保留，应同时采集一部分不同事件间的随机比较，避免只学到常用事件。结果仍蒸馏进原开局网络，线上无需查询事件分数表。

建议分别报告换座直对、不同陪练上的配对得分变化和固定牌组复测。固定双方牌组可以单测换牌和战斗，只固定对手牌组可以同时检验自己的组牌。若同一场历史对局重复发牌，按原局合并后再估计误差，并同时检查按玩家等权的结果。模拟得分不能解释为对真人的胜率。

### 根据已选卡牌复核组牌

保留原开局网络，用从同一局面分出的两条完整对局学习选牌和刷新的收益差。输入只用当前可见的信息，包括双方已选的牌、费用曲线、开局事件、当前候选、剩余刷新次数和原网络的偏好。相同组合共用一个权重，双方相克关系换边后符号相反。未知组合的权重为零。模型只在预测另一项比原选择高出指定阈值时改选。

训练前安装 `pip install -e '.[training,arena,p3-draft]'`。用 `trials --stage draft --align-draft --record-positions` 生成试验和同名局面文件。下面以两种对手为例。不同文件的种子不能重叠，试验文件和局面文件按相同顺序提供。旧策略采集的同规则试验也可使用，拟合时会用当前的 `--init` 重算各选项分数。

```bash
python -m gtn_ai.p3.draft_rank runs/self.jsonl.gz runs/field.jsonl.gz \
  --positions runs/self.positions.gz runs/field.positions.gz \
  --init runs/opening.pt --output runs/reviewed.pt \
  --source-weights 1 1.8 --position-weight .72 --ridge 110 --threshold .02
python -m gtn_ai.p3.export runs/battle.pt --opening runs/reviewed.pt \
  --verify runs/smoke.jsonl.gz --output runs/reviewed.onnx
```

每个文件分别按种子分五组估计后续牌组价值。同一种子的原局和所有分支留在同一组。每条样本只比较实际试过的两个动作，`--source-weights` 逐条加权，默认每条为 1。拟合用稀疏矩阵，推理不依赖 SciPy。复核器只在选牌阶段运行，不改开局事件、换起手、对战和基础网络。首次拟合使用没有组牌复核器的开局权重。导出验证样本须包含组牌和对战。

### 在已有组牌模型上继续学习

已有比较器时用 `--prior-weight 1` 训练一次修正，保存时合并回原系数表。换起手的参数会保留，不增加推理层数。请分别采集训练和复测种子。下例先按种子分五折，预测实际发牌下更换选项的收益。每个样本只有未用过该种子的模型可以给它标注。新增的评估网络仅在训练时使用。

```bash
python -m gtn_ai.p3.draft_forecast runs/trials.jsonl.gz --positions runs/trials.positions.gz \
  --init runs/opening.pt --blend 14 9 --output runs/gains.jsonl.gz
python -m gtn_ai.p3.draft_rank runs/trials.jsonl.gz --estimates runs/gains.jsonl.gz \
  --init runs/opening.pt --output runs/updated.pt --prior-weight 1 --position-weight .69 \
  --ridge 160 --threshold .02
```

上述组合的目标由 31% 实战结果、42% 线性预测和 27% 小型神经网络预测构成。导入预估量时，逐条核对种子、两个选项及原局和分支的实际得分。若要分别比较各数据来源，按命令行顺序为每份试验提供一个文件。

打包时，实发手牌和平均手牌共用一次己方牌组统计。对手的开局事件、手牌和牌堆顺序全部相同才会复用计算，每次打包最多缓存 256 份，仅在本次调用内有效。

想只更新单张牌的价值和双方已有的同名牌数量对它的影响，可在上面的训练命令末尾加 `--card-update`。保留 `--prior-weight 1`，已有的卡牌组合、费用曲线、开局事件、重抽等参数不变。新分数仍可能改变最终重抽决定。

如果一次选牌会引入整副牌的第一笔 M 费用，可以单独测量它的价值。给 `trials --stage draft` 加 `--contrast first_mana --uniform-sites --align-draft`，比较模型最偏好的耗 M 选项和不耗 M 选项。允许重抽时，重抽也算本次不拿耗 M 牌。只在这两种选择都存在且已经拿到的牌都不耗 M 时采样。需要集中采某种事件时可加 `--require-event`。

```bash
python -m gtn_ai.p3.draft_rank runs/mana.jsonl.gz --outcomes \
  --init runs/opening.pt --output runs/opening-mana.pt \
  --prior-weight 1 --first-mana-update --ridge 12
```

`--outcomes` 直接用两条路线的终局分差，无需预测文件。`--first-mana-update` 只拟合开局事件和首张耗 M 牌的组合，各张牌的收益可正可负。此模式默认沿用原模型的组牌阈值，可通过 `--threshold` 指定其他值。导出后需配套使用能读取 `first_mana` 特征的推理代码。

默认保留小数特征。`--coarse-update` 用于复现较保守的试验，按原模型的完整特征计算尚未解释的收益，再仅用特征差值的整数部分拟合这个余量。该选项对推理和已有参数没有取整操作。

用独立种子换座验证改动。只试过原选择和次选项的数据无法说明改选第三项的收益。不要将这种单步结果当成整局提升。

### 根据起手牌决定换哪些牌

先由开局策略选一组换牌，再从引擎的合法组合中抽取仅一张牌不同的方案。每次从换牌前的同一个局面重新开始，双方各自操作到终局。其他起手牌、对方威胁、资源和本方无序牌堆的平均补牌价值用于判断替换收益。新抽到的牌和自己的牌堆顺序都不会传给策略。

```bash
P='runs/draft.pt|runs/timed.pt'
python -m gtn_ai.p3.trials "${ENGINE[@]}" --stage mulligan --contrast exchange --sites 4 \
  --policy-a "$P" --policy-b "$P" --record-positions --seed 1280001 --trials 2048 \
  --output runs/swaps.jsonl.gz
python -m gtn_ai.p3.exchange runs/swaps.jsonl.gz --positions runs/swaps.positions.gz \
  --init runs/draft.pt --output runs/opening.pt
python -m gtn_ai.p3.export runs/timed.pt --opening runs/opening.pt \
  --verify runs/smoke.jsonl.gz --output runs/swaps.onnx
```

`--init` 使用本批采样时带有组牌比较器的开局权重。换牌只有一个决策点，`--sites` 指在该点抽几个不同的单张改动。原本有 6 张可试而只抽 4 张时，每条记录权重为 6/4。训练可只用终局，也可用后续局面的折外估计，参数与出牌顺序训练相同。

已有换牌权重时，仍用实际出战的开局模型采样和训练，给 `exchange` 加 `--prior-weight 1` 从当前权重继续拟合。比较时按当前实际换牌方案确定每张牌是换出还是保留，训练依据保持为原网络分数，避免把上轮改选时加的分再次学进去。可在采样时用 `--continuation-b` 指定另一位对手从战斗开始接手，再在训练时用 `--continuation-weight` 设定第二种对手的占比。

推理时一次计算各张牌的收益。把超过门槛的保留或换出决定合并，再核对完整方案是否在引擎给出的列表里。若不合法就沿用原选择。组合间会相互影响，评估时应另跑整组对照，并比较换牌数量相同但随机选牌的方案。导出后的开局和战斗共用一次调用，换牌比较只在该菜单运行。

### 分阶段模型

已将组牌与战斗分开时，采样、筛选和复测都要使用实际搭配。第 0 回合包含开局事件、组牌、事件子选择和换牌。之后由战斗模型接管。下例固定战斗策略，只练组牌。训练战斗时交换两个文件的位置，改用 `--fixed-opening` 和 `--stages battle`。

```bash
python -m gtn_ai.p3.iterate "${A[@]}" --init runs/draft.pt --fixed-battle runs/battle.pt \
  --cache runs/open --stages draft --trials 4096 --pairs 300 --retest-pairs 500 \
  --dir runs/paired-draft --seed 910001
```

`--history` 在这里接收同阶段的早期权重，配对时采用相同的固定模型。`result.json` 中的 `lineup` 可直接传给 `arena` 或 `trials` 的 `--policy-a`、`--policy-b`。也可以手动指定 `"runs/draft.pt|runs/battle.pt"`，两侧都要保留引号。训练时只有 A 能看到对手手牌和牌堆，同权限对比时用 `arena --view both`。PPO 采样仍以单个训练权重为单位。

若有同规则、同阶段且种子互不重复的历史样本，可在 `improve` 命令末尾加 `--evidence old-a.jsonl.gz old-b.jsonl.gz`。历史样本只参与估计改选的收益和误差，策略更新仍针对当前局面。与仅用新样本的结果分开评测，避免把对某种陪练的优势误当成普遍改进。

### 战斗中比较分数接近的动作

固定开局后，先在当前模型犹豫的局面试另一种打法。下例从 4,864 对试验中留出 768 对做随机探索，其余 4,096 对比较模型打分接近的动作。单步对照最多运行 9,728 局，初筛和复测另计。

```bash
python -m gtn_ai.p3.iterate "${A[@]}" --init runs/battle.pt --fixed-opening runs/draft.pt \
  --history runs/earlier-battle.pt --cache runs/open --stages battle \
  --close-margin 1.5 --trials 4864 --random-trials 768 --pairs 300 --retest-pairs 1000 \
  --dir runs/battle-close --seed 1200001
```

`--close-margin` 限制原始打分之差，单位为 logit。每局先随机选定搜索起点，再取第一个符合条件的菜单。跳过仅槽位不同、模型特征完全一样的动作。没有可比动作就略过本局。`--random-trials` 只占用战斗阶段的试验名额，随机选择其他合法动作，不受分差限制。

战斗阶段只把训练目标分配给实际比较过的两个动作。根据估计收益及其误差分配权重，证据弱时两者的权重较接近。`iterate` 开启分差筛选时使用 `--caution 0.35`，手动调用 `improve` 时可显式指定。若原选择和当前模型不一致，将旧样本移到 `--evidence`。网络训练和实战仍对全部合法动作打分。组牌、换牌和开局事件沿用原先的目标选择方式。

直接对战初筛和复测均需得分至少 52%，按种子配对的近似 95% 区间下界高于 50%。对固定陪练的退步不得超过 2 个百分点。指定了历史版本时，复测还要通过相同的退步检查。

### 用后续局面辅助战斗训练

一次选择可能帮玩家脱险，两条路线却都输掉了。给 `trials` 加上 `--record-positions`，让原局和改选局都记录 A 方实际遇到的后续决策。每个种子的所有分支始终在同一折。训练器只用其他折拟合两个小型估值网络，再对这一折预测下一次决策、下一轮、两轮后和第三次决策的得分。四次估计的权重依次为 1、1、2、1。提前结束的路线直接采用真实终局成绩。

```bash
python -m gtn_ai.p3.trials "${ENGINE[@]}" --stage battle --seed 3400001 --trials 1024 \
  --policy-a 'runs/draft.pt|runs/battle.pt' --policy-b 'runs/draft.pt|runs/battle.pt' \
  --sites 5 --close-margin 4 --record-positions --output runs/paired.jsonl.gz
python -m gtn_ai.p3.improve runs/paired.jsonl.gz --positions runs/paired.positions.gz \
  --init runs/battle.pt --cache runs/open --output runs/challenger.pt --seed 3418001 \
  --preference-weight 5 --position-weight .65 --epochs 4 --lr .0006
```

训练前会校验每个改选点的起始局面和双方分数。每份对照文件都要提供配套的 `.positions.gz`。默认按 65% 局面估计和 35% 真实终局成绩计算两条路线的差，训练学生在原始菜单上调整这两个动作的相对偏好。不传 `--positions` 和 `--position-weight` 就只用终局成绩。采样时不能同时使用 `--followup-margin`。估值网络只在离线训练期间运行，导出的策略不读取后续局面，也不会增加在线推理次数。

### 在接近的候选动作中比较攻防得失

也可以保留原战斗网络，只为分数接近的选择拟合一个小型回归模型。下例沿用上节收集的实际对局。传入多份对局时，按相同顺序列出每份配套的局面文件，避免重复种子。

```bash
python -m gtn_ai.p3.rank runs/paired.jsonl.gz --positions runs/paired.positions.gz \
  --init runs/battle.pt --output runs/ranked.pt --position-weight .65 --ridge 120
python -m gtn_ai.p3.export runs/ranked.pt --opening runs/draft.pt \
  --verify runs/smoke.jsonl.gz --output runs/ranked.onnx
```

默认只考虑与首选分差不超过 3.2 的最强不同动作。同一张牌在不同槽位、特征完全相同时算一个选项。模型根据当下的资源、预计伤害、可支付的反制、剩余手牌和双方当前状态估计换招收益。估计得分增量超过 0.01 才调整。伤害等特征只用于估值，合法性和最终结算始终由游戏引擎负责。比较结果只决定排序，调整后的最高分不能解释为胜率。

给 `gtn_ai.p3.rank` 加上 `--wide-margin 5.5 --gap-penalty .006` 即可启用第二轮比较。先保留前两个不同动作之间的裁定，再用排除这两组后的候选挑战胜者。保留第一轮选出的替代动作时会有 1 分的排序优势。第二轮只看分差在指定范围内的选择，分差每增加 1，所需的收益额外增加 0.006。比较器与基础网络共用当前局面。运行时无需再请求一次推理。

这个模型使用完整视野。训练时带上原始战斗网络作为 `--init`，之后用 `runs/draft.pt|runs/ranked.pt` 进行换座复测。再次拟合时仍从原始网络开始，把新的对照加入训练集。已带比较器的权重不能直接拿去微调基础网络。导出的单个 ONNX 包含两个阶段及比较参数，推理端需要使用支持这些输入的新版代码，仍无需安装 PyTorch。

有现成的战斗比较器时，可用新对局修正它的估值。不同陪练的对照和轨迹按相同顺序分别传入。下面的示例将上代估计的 65% 作为起点，学习实际收益与起点的差值。每批轨迹单独按原局交叉拟合，避免跨策略混用后续局面。没有轨迹时直接按终局得分差训练。

```bash
python -m gtn_ai.p3.rank runs/self.jsonl.gz runs/rival.jsonl.gz \
  --positions runs/self.positions.gz runs/rival.positions.gz \
  --init runs/ranked.pt --prior-weight .65 --ridge 480 --threshold .012 \
  --output runs/refined.pt
```

续训只比较不同的主动选择，跳过反制窗口和重复牌槽。原有反制参数会保留，动作标签按原顺序扩展。比较范围和门槛默认沿用训练起点，可单独覆盖。新旧权重在训练时合并，推理仍执行一个比较器。

对同一批战斗反复调参时，给 `rank`、`guard` 或 `improve` 加上 `--forecast-cache runs/forecasts`。首次训练在本地为每个决策保存两个交叉拟合的局面估值。换正则强度、决策门槛或估值占比时可直接复用。轨迹、决策起点、顺序、估值代码或计算后端变化时重新计算。缓存无需随模型发布。

训练比较器时可试用 `--budget shared`。手里两张牌各要 2E、只剩 3E 时，它只计入两者中能打出的较高伤害。算法同时考虑 E 和 M，每张牌至多计一次。伤害和治疗各求一个可支付的上限，不假设两者能同时实现。`--budget thorn` 额外把手牌伤害限于 Thorn。这里只估算当前费用和牌面数值，没有模拟后续补费、抽牌和条件效果。

未指定时沿用起点模型的算法，旧权重仍按逐张可支付计算。改变算法后需重新评估。导出的 ONNX 在 `tactical_budget` 中保存该选项，部署时使用支持这个字段的推理端。

### 同一决策换对手续打

想检验改选是否只对某一类对手有用，可在单步战斗试验中加 `--continuation-b`。原对手先打到目标局面。模拟器从该局面恢复，分别让原对手和另一名陪练接手余下的战斗。两者都只用公开视野，各自对照 A 的原选与改选。手牌、牌堆、随机状态、座位和 A 的后续策略在分叉时一致。每个决策比普通试验多两次续打。

```bash
python -m gtn_ai.p3.trials "${ENGINE[@]}" --stage battle --sites 4 --close-margin 4 \
  --policy-a 'runs/draft.pt|runs/ranked.pt' --policy-b 'runs/draft.pt|runs/ranked.pt' \
  --continuation-b 'runs/previous-opening.pt|runs/previous-battle.pt' \
  --seed 8180001 --trials 1024 --record-positions --output runs/switch.jsonl.gz
python -m gtn_ai.p3.rank runs/switch.jsonl.gz --positions runs/switch.positions.gz \
  --init runs/ranked.pt --prior-weight .65 --continuation-weight .4 \
  --ridge 480 --output runs/compared.pt
```

汇总中的 `original_only`、`rival_only` 表示只有一位对手接手时结局改变。`same_direction` 和 `opposite` 分别统计两位对手接手后改选效果同向和反向的次数。其余决策在两边都不改变结局。同局内的多次选择有关联，宜按原局分组估算误差。

`rank` 默认沿用原对手的结果。上例把原对手的估计和第二位对手的终局得分差按 60% 和 40% 混合，每个决策只算一次。启用混合时，所有输入都要有两种续打结果。辅助局面轨迹只记录原对手的分支，便于与原训练直接对比。此试验不能与 `--followup-margin` 同用。换对手续打用于分析局部决策，完整策略仍要分别进行独立对局复测。

### 分开看对手差异和随机波动

将上面 `trials` 的标准输出保存为 JSON，可和对应的决策文件一起复查。另做两次相同的试验，仅改变 `--continuation-b`。一次换成旧版本，另一次让原陪练按同样的概率分布重新独立抽样。只有可以独立抽样时才传 `--repeat`，确定性策略重跑一遍没有这种作用。

```bash
python -m gtn_ai.p3.continuations \
  --trial runs/switch.json runs/switch.jsonl.gz \
  --reference runs/older.json runs/older.jsonl.gz \
  --repeat runs/another.json runs/another.jsonl.gz
```

程序按发牌种子和局内采样位置对齐，检查局面、可选动作、原选、改选和原对手两条路线的结果。每个位置计算改选得分减原选得分。区间按种子聚类，同一局的多处改选不能当成多场独立对局。

- `directions` 分别列出同向、反向、只影响一方、两方都没影响的次数。计算反向比例时要说明分母是全部位置，还是仅两方都受影响的位置。
- 可选的 `--reference` 把旧版本和原对手作为两种判断依据。`agree` 和 `disagree` 分别统计它们得失同向和反向的位置。沿原对手认为更好的方向选择时，数值为正表示该方向对陪练也有利。这是事后诊断。
- 可选的 `--repeat` 用两次独立抽样的差估计波动。设原对手的得分变化为 A，陪练两次分别为 B、C。`primary_gap` 对 (A−B)(A−C) 求平均，估计原对手与陪练平均反应的均方差。`excess_gap` 为旧版本的估计减去原对手的估计。假设两种模型对给定局面确定执行，陪练两次抽样独立同分布。有限样本的估计可能略低于零。

这些统计评估两种选择在同一局面的差异。完整对局强度另用新种子换座验证。

### 区分对手的组牌习惯和出牌习惯

组牌时也能用 `--continuation-b`。例如想知道某种选牌在换人操作同一副牌后是否仍有优势，可以这样收集对照。

```bash
python -m gtn_ai.p3.trials "${ENGINE[@]}" --stage draft --align-draft --sites 4 \
  --policy-a 'runs/draft.pt|runs/ranked.pt' --policy-b 'runs/draft.pt|runs/ranked.pt' \
  --continuation-b runs/previous-battle.pt --seed 8190001 --trials 1024 \
  --record-positions --output runs/draft-switch.jsonl.gz
```

在每条分支内，B 由原策略完成组牌与换牌，第一回合起才换对手。模拟器逐条核对初始手牌和牌堆。使用随机组牌对照时，同时恢复两边的选牌随机数状态。原选和改选允许产生不同的牌组，各自与换人后的同一条分支比较。

同一原局的所有选牌点共用一次换人后的原选结局。若一局抽到 4 个选牌点，只需再打 5 条分支。用 `treatment - control` 和 `rival_treatment - rival_control` 比较两位对手下的收益。组牌训练默认只用原对手的结果，换人结果供分析。要检验不同的组牌习惯，还需另换 `--policy-b` 的组牌策略。

### 反制还是留牌

```bash
P='runs/draft.pt|runs/ranked.pt'
python -m gtn_ai.p3.trials "${ENGINE[@]}" --stage battle --contrast response --sites 5 \
  --policy-a "$P" --policy-b "$P" --record-positions --trials 2048 --seed 1300001 \
  --output runs/guards.jsonl.gz
python -m gtn_ai.p3.guard runs/guards.jsonl.gz --positions runs/guards.positions.gz \
  --init runs/ranked.pt --output runs/responses.pt
python -m gtn_ai.p3.export runs/responses.pt --opening runs/balanced.pt \
  --verify runs/smoke.jsonl.gz --output runs/responses.onnx
```

只比较战斗策略当前最看好的合法反制与放弃。估计对手还能打出的伤害时，同时扣除每张牌的 E 与 M，避免把付不起的几张牌合计为一次威胁。还会考虑使用反制后是否有资源应对下一击。威胁只是估算，选择仍从规则引擎给出的动作中产生。

每个对照文件可配一份后续局面记录，顺序一一对应。省略 `--positions` 时只用实际得分差。默认每种反制至少需要 64 次可辨认的对照，估计差值绝对值达到 0.009 才改选。来牌或候选反制受致盲隐藏、样本不足、没有放弃选项时沿用原策略。比较器在同一次推理中执行。旧权重和旧 ONNX 可继续使用。

### 选择对手的装备

```bash
P='runs/draft.pt|runs/responses.pt'
python -m gtn_ai.p3.trials "${ENGINE[@]}" --stage battle --contrast equipment \
  --sites 3 --uniform-sites --policy-a "$P" --policy-b "$P" --record-positions \
  --trials 4096 --seed 1360001 --output runs/targets.jsonl.gz
python -m gtn_ai.p3.equipment runs/targets.jsonl.gz --positions runs/targets.positions.gz \
  --init runs/responses.pt --output runs/targets.pt
```

采样时在原选择以外等概率抽取一个装备槽，对照两种选择的终局得分。训练对同一局面的两个槽位做差，学习每种装备的影响和装备时长的共同影响。同名装备也能按入场时间区分。可以配合 `--continuation-b` 和 `--continuation-weight` 复测不同对手。

只在必须单选且候选列表与对手整排装备逐项对应时改选。双方装备相同、身份不明、遇到未学过的装备或预测优势不超过阈值（默认 0.03）时保留原选择。排序表在加载时计算，随战斗策略一起导出，无需增加推理轮次。

### 继续出牌还是结束回合

锁定主动牌、装备和目标的排序，再学习何时结束。这样只需要比较原策略最偏好的主动动作和结束回合，出牌时不会改选另一张牌。没有结束选项时沿用原策略，包括被强制出牌的回合。反制窗口仍由原来的反制策略决定。

```bash
P='runs/draft.pt|runs/responses.pt'
python -m gtn_ai.p3.trials "${ENGINE[@]}" --stage battle --contrast end_turn --contrast-rate .42 \
  --uniform-sites --sites 5 --policy-a "$P" --policy-b "$P" --record-positions \
  --trials 2048 --seed 1310001 --output runs/turns.jsonl.gz
python -m gtn_ai.p3.timing runs/turns.jsonl.gz --positions runs/turns.positions.gz \
  --forecast-cache runs/forecasts --init runs/responses.pt --output runs/timed.pt
```

训练按「继续出牌的得分减去结束回合的得分」统一方向。收益估计使用当时的资源、双方威胁、原策略分差和候选动作。默认估计差值绝对值超过 0.05 且与原选择不同才改选。可用 `--threshold` 调整。指定多个对照文件时，每份轨迹独立估计局面价值。只用终局结果时省略 `--positions` 和 `--forecast-cache`。

混合几种陪练时，默认每个决策等权。加上 `--source-counts 12300 12300 2700 2700`，训练就按四个输入文件各自的平均损失加权，前两份合占 82%，后两份合占 18%。所有样本都会保留。权重总和影响正则项的相对强度，比较不同配比时保持总和不变。各文件的随机种子必须互不重叠。

用生成原局的战斗权重作为 `--init`。如果主动排序更新，要从更新后的权重重新采样和拟合。评估时分别报告对不同对手的换座得分，另做只改一次和整局持续改选的对照。有些动作单次影响很小，重复多次却会改变整局节奏。

#### 按继续出牌后剩下的手牌和资源复核

先用带出牌排序和停手判断的 PyTorch 模型采集新样本。采集时若原策略停手，程序会算出继续时实际会打出的牌和目标，包括排序对原选择的调整。普通对战不需要保存这个备选项。

```bash
python -m pip install -e '.[training,arena,p3-planning]'
P='runs/opening.pt|runs/ordered.pt'
python -m gtn_ai.p3.trials "${ENGINE[@]}" --stage battle --contrast end_turn \
  --uniform-sites --sites 5 --policy-a "$P" --policy-b "$P" \
  --trials 6144 --seed 1610001 --output runs/choices.jsonl.gz
python -m gtn_ai.p3.train_turn_plan runs/choices.jsonl.gz \
  --init runs/ordered.pt --output runs/plan.pt
```

每个分支只改变当下动作，再按同一策略打完。训练目标为「继续打的终局得分减去现在停手的终局得分」，胜、平、负分别计 1、0.5、0。若采样时另加 `--continuation-b`，可以用 `--continuation-weight .32` 将第二个对手的结果计入 32%。切分训练和评估时应以整局种子为单位。

复核依据包括出牌后剩余的手牌空间、能量、魔力、能否反制、标签、对手手牌和接下来可能摸到的牌。在普通规则下按回复 5 E、最多抽 3 张估算。状态、费用调整和结算顺序可能改变实际结果。模型只在双方手牌可见、估计分差的绝对值超过阈值（默认 0.025）且与原决策不同时改选。估计分差属于动作排序依据，不是校准后的胜率。训练需要 LightGBM，运行导出的单席 ONNX 模型只需要 `p3-runtime`。

### 下一张先出哪张

先由原策略决定是否继续。若选择了主动出牌或发动装备，再比较至多两张其他牌。每张牌只考虑原策略最看好的目标和副本，手牌与已装备的同名牌分开。相近的候选中有未知标签时保留原选择。结束回合与反制不参与改选。

```bash
P='runs/draft.pt|runs/timed.pt'
python -m gtn_ai.p3.trials "${ENGINE[@]}" --stage battle --contrast sequence --sites 5 \
  --uniform-sites --policy-a "$P" --policy-b "$P" --record-positions \
  --seed 1320001 --trials 2048 --output runs/order.jsonl.gz
python -m gtn_ai.p3.sequence runs/order.jsonl.gz --positions runs/order.positions.gz \
  --init runs/timed.pt --output runs/ordered.pt
python -m gtn_ai.p3.export runs/ordered.pt --opening runs/draft.pt \
  --verify runs/smoke.jsonl.gz --output runs/ordered.onnx
```

从原选分差 6 以内的候选中随机抽一个，只训练实际续打过的两条路线。使用同一局的其他时点时，共用原局结果并在同一折估计局面价值。省略 `--positions` 时只用终局。异机计算的折外估计可通过 `--estimates` 传入，按样本顺序提供每行一个 JSON 数组的 gzip，依次为种子、原选、改选、两条路线的终局得分和估计得分差。导出的单次推理直接包含改选，不在对战时续打。

#### 用新对局更新出牌顺序

新的试验使用正在评估的策略。训练时先还原排序前的选择，再对两张实际续打过的牌求分差。即使这两张牌原先分列第二和第三，得分也只归给这一次比较。每轮替换原有排序权重，推理时仍只比较一次。

```bash
P='runs/draft.pt|runs/ordered.pt'
python -m gtn_ai.p3.trials "${ENGINE[@]}" --stage battle --contrast sequence --sites 4 \
  --uniform-sites --policy-a "$P" --policy-b "$P" --continuation-b runs/timed.pt \
  --seed 1360001 --trials 2048 --record-positions --output runs/refresh.jsonl.gz
python -m gtn_ai.p3.sequence runs/refresh.jsonl.gz --positions runs/refresh.positions.gz \
  --init runs/ordered.pt --prior-weight 1 --ridge 600 --continuation-weight .35 \
  --output runs/refreshed.pt
```

`--prior-weight 1` 让正则项约束新旧权重的差距，`--ridge` 越大，越倾向保留旧判断。默认的 `--prior-weight 0` 从零重新拟合。`--continuation-weight .35` 将原对手的估计与换对手后的终局得分差按 65% 和 35% 混合，要求每条记录都有两种续打结果。只用一个对手时省略 `--continuation-b` 和 `--continuation-weight`。升级前另取新种子，换座复核完整对局，并在不同对手上分别比较。

### 验证两步配合

给 `trials` 或 `iterate` 的战斗采样增加 `--followup-margin 4`，对原打法和新打法各自再试一次同回合的后续选择。两条路线都按同一分差上限选择不同的备选动作。如果没有合适的下一步就沿用原结果。对手始终由原策略控制。每个种子至多四条路线，已执行的共同前缀只需要计算一次。恢复后核对局面、可选动作和原始选择，任何一处不符就丢弃整批。

`improve` 比较两条起手路线各自可达到的最高得分，同时在各自的第二步学习所测动作的偏好。所有分支按根种子一起保留。用同一批记录加 `--one-step` 训练可忽略后续分支，检验两步学习的增量。模拟中某条路线打赢过，不代表模型在陌生对局中一定能找到它。

可选安装 `python -m pip install -e '.[arena]'` 加速对局消息解析。使用 `arena --pairs N --by-seed` 可按种子顺序输出每对两局的平均分，便于在不同模型对同一陪练、同一批种子时计算配对差。缺少完整对局的批次不输出分组得分。

### 自动轮换

一次给出多轮决策类型。每轮都用当前优胜模型和全新的种子做配对试验。以下命令从已通过复测的组牌模型开始，依次尝试战斗、组牌和换牌，训练及评估都在本机完成。

```bash
python -m gtn_ai.p3.iterate "${A[@]}" --init runs/draft.pt --history runs/seed.pt \
  --cache runs/open --dir runs/series --seed 520001 --stages battle draft mulligan \
  --trials 4096 --pairs 200 --retest-pairs 500
```

评估打算启用短线斩杀检查的模型时，加上 `--finish-search`。直接交手和历史对照中双方都启用。和公开视野的固定对手交手时，只有受测一方启用。采样和训练仍然关闭。对照工具会把相同权重下不同的检查设置区分开，避免把对手的变化算成候选的进步。

每轮 4,096 组单步对照最多运行 8,192 局。训练中一半对手复用当前模型，另一半由固定对手与历史模型平分，全部只看公开信息。没有历史模型时全部剩余名额给固定对手。可重复传入 `--history`，每轮选一个，晋级后自动将原模型加入历史池。阶段列表按顺序执行一次，同一阶段可以重复。

初筛后用全新的种子复测。对上代和历史模型时双方都能看牌，固定对手和用 `--field-opponent` 传入的陪练只能看到公开信息。每轮从历史池最多抽取 3 个不同版本参加复测，训练阶段仍只选其中一个。额外陪练只参加复测。每个对手都在相同种子下依次对阵上代和候选，两场换座先合并成一个种子得分。

有历史版本或额外陪练时，先在固定对手、历史版本和额外陪练各组内平均新旧得分差，再对实际参与的组等权平均。组内和总评都按种子统计 95% 区间，保留共用种子的相关性。单一对手的退步保留在报告里，95% 区间上端仍低于 −2 个百分点时标记 `regression`。如果分组平均下降超过 2 个百分点、总评区间整体低于零，或额外陪练组的区间整体低于零，本轮保留上代。只有固定对手时沿用原有 2 个百分点门槛。

新旧直接交手仍需在初筛和复测分别达到 52%，且 95% 区间下端高于 50%。指定 `--candidate` 或 `--field-opponent` 时，即使直接对战未通过，也会完成已配置的分组复测。前者适合单独复核，后者让每轮训练的新版本都接受相同检查，需预留额外对局时间。未晋级的版本保留在当前轮次的目录或原路径。`gains_to_review` 列出区间整体高于零的组，供复核时选择对手和新种子。`result.json` 保存各组和各对手的变化、选中的 `incumbent` 与 `next_seed`。训练和筛选种子均不在后续轮次重复使用。

已有完整对局的 `--by-seed` 报告也可独立比较。每个 `--match` 依次传入组名、上代和候选的报告。同组可以列出不同的对手。保留固定牌组、共用换牌、切换视角等单独对照，避免把这些结果混入完整对局。

```sh
python -m gtn_ai.p3.panel \
  --match history old-vs-history.json new-vs-history.json \
  --match rules old-vs-rules.json new-vs-rules.json \
  --match field old-vs-rival.json new-vs-rival.json
```

想知道结论是否依赖某个旧模型，可以看每个对手的 `without_opponent`。它给出移除这个对手后的总评变化和 95% 区间。同组还有其他对手时，组的权重不变。移除最后一个对手时，剩余各组重新等权。只剩一个对手可测时，不提供这一项。

`without_family` 给出逐组移除后的结果。`gap` 等于该组的进步幅度减去其余各组的平均进步幅度。例如历史组为 −1 个百分点，其余组平均为 +3 个百分点，差距就是 −4 个百分点。`gap_interval` 按共同种子计算，保留各组相关性。只有一组时表为空。这些诊断不改变晋级规则。

这里的区间描述给定对手集合下的随机发牌波动。模拟玩家偏好的陪练可帮助发现打法差异，不能代替真实玩家对战。比较多个候选后还应保留未参与筛选的一组种子和对手做最后确认。

性能比较需区分两件事。同视角换座对战衡量策略改进。将同一全视角模型遮去对方卡牌是输入消融，缺失训练时见过的字段也可能改变表现，其得分差不能单独解释为信息本身的价值。

### PPO 自我对局

```bash
python -m gtn_ai.p3.iterate "${A[@]}" --init runs/seed.pt --dir runs/league \
  --rounds 2 --seed 100001 --games 512 --pairs 100 --anchor baseline
```

每轮用当前模型采样，一半对自己，一半对固定对手。PPO 只接受当前采样模型的数据，重算采样动作的概率和价值，排除对手与贪心动作。开局至战斗统一按最终胜负回传，平局记零。候选先挑战上一版，再与上一版分别对同一个固定对手换座评估。每组至少 100 对，挑战得分需达到 52%，按种子配对的均值减 1.96 倍标准误须超过 50%，且对固定对手不能比旧模型低 2 个百分点以上。该门槛用于初筛，仍需独立复测。结果只写入本地，每轮 `result.json` 中有后续种子起点。跨任务自行错开种子，未晋级保留原模型。

## 离线训练与导出

```bash
python -m gtn_ai.p3.bundle --cache runs/open --output runs/offline.zip
python -m gtn_ai.p3.arena "${A[@]}" --games 8 --seed 64001 --output runs/check.jsonl.gz
python -m gtn_ai.p3.export runs/seed.pt --verify runs/check.jsonl.gz --output runs/seed.onnx
python -m gtn_ai.inference_server --policy "p3-onnx:runs/seed.onnx" --host 127.0.0.1
```

离线包内含最小训练代码、缓存、校验表和说明。制作 PPO 包时同时提供 `--init` 和对应采样缓存。设备使用配套 PyTorch，先验证算子、数值一致性和完整训练耗时。探针的单批驻卡吞吐不等于整套数据生成与训练吞吐。打包命令不会连接超算或提交作业。华中一区 BW-1 使用[单卡环境和 Slurm 脚本](PHELREN_SCNET.md)。

导出使用本地 PyTorch 和 `p3-export` 依赖，在独立菜单上比对分数、价值与动作后写入 ONNX。贪心决策将距最高分不超过 0.00002 的动作按菜单顺序取首项，避免重复牌的浮点舍入误差让两端选中不同槽位。随机采样仍按原始分数计算。推理只需 `p3-runtime`。健康接口返回 `pregame`、`opponent_view`、模型标识及规则指纹。游戏服仍需显式切换，任意训练或评估命令都不会部署。

若两条训练路线分别擅长组牌和战斗，可将两个规则及视角相同的权重打包进一个 ONNX。开局包括选择事件、组牌、子选及换牌。第一回合起切换到战斗模型。两个网络驻留内存，每次决策只执行一条分支。继续训练时仍分别使用原始 `.pt`。先对两份单模型各自换座复测，再以同一固定对手检查整体表现。

```bash
python -m gtn_ai.p3.export runs/battle.pt --opening runs/draft.pt \
  --verify runs/check.jsonl.gz --output runs/split.onnx
python -m gtn_ai.p3.arena "${A[@]}" --policy-a p3-onnx:runs/split.onnx \
  --policy-b runs/battle.pt --view both --pairs 500 --seed 600001
python -m gtn_ai.p3.arena "${A[@]}" --policy-a p3-onnx:runs/split.onnx \
  --policy-b baseline --view a --pairs 500 --seed 601001
```

直接使用 `p3-onnx:` 会走与服务相同的 CPU 推理代码。它只接受和导出时相同的视角，不做随机采样。若需做遮挡对照，使用同一份 PyTorch 权重在离线引擎中实验。
