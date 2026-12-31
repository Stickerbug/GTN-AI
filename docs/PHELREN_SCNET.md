# 在 SCNet 华中一区运行 Phelren 3

适用于 D003 的共享队列 `hx1hdtest`。把 `tools/scnet/` 中的文件放到自己的 `~/phelren3/`。登录节点只处理文件、安装软件和管理作业。配对训练包可在计算节点上并行模拟对局。最终换座评估和 ONNX 导出留在本地。

## 准备

当前环境使用 Sugon OS 8.9、Python 3.12、DTK 26.10、OpenMPI 5.0.3 和海光适配的 PyTorch 2.11。安装脚本只写当前目录的虚拟环境、软件包和运行目录，不改登录配置。环境已安装且已通过检查时跳过这一步。

环境依赖包含 `orjson`，用于读取引擎响应和训练记录。已有环境若缺少它，可以在计算前用同一套 Python 安装 `tools/scnet/requirements.txt` 中指定的版本。缺少时仍可用标准库运行。

批量读取组牌或战斗轨迹时，8 核作业默认留 2 核处理解压和汇总，6 个工作进程处理局面。各进程按文件顺序合并数据，切换进程数不会改变特征列顺序。小批试跑可以在提交前设置 `export PHELREN_PACK_WORKERS=1`，省去启动时间。

位置预测只需一张卡。本目录的 `train.sbatch` 在 DTK 26.10 下默认开启 `PHELREN_FORECAST_GRAPH=1`，让完整批次复用计算图。直接从命令行运行训练模块时默认关闭。若加速库不支持图捕获，改用 `PHELREN_FORECAST_GRAPH=0` 并从已校验的对照样本重新拟合，无需重跑采样。

单卡模式也需要加载 OpenMPI。海光 PyTorch 依赖 `libmpi.so.40` 中的 `MPIX_Query_rocm_support`，已确认 4.1.5 缺少该符号。准备脚本用 `ldd -r` 逐项检查扩展依赖和符号，结果保存在 `packages/runtime-libs.txt`。

```bash
cd ~/phelren3
bash prepare.sh
```

在训练仓库使用 `python -m gtn_ai.p3.bundle` 生成离线包。PPO 包需要与生成轨迹时完全相同的 `--init`。先在本地执行 `sha256sum <压缩包>`，将可信包传至 `~/phelren3/bundles/`。不要在同一次传输里用远端计算的哈希值代替本地记录。

```bash
cd ~/phelren3
name=Phelren-3-PPO.zip
digest=7ed9ee69a1d59ec2b7023f880ba94914701ba02e817b437e489f3c232b94d0c3
bash stage.sh "bundles/$name" "$digest"
```

上例对应首批 512 局 PPO 数据。换一批数据时同时换文件名和摘要。解压目录以内容摘要命名，重复准备不会覆盖旧数据。

## 配对训练包

当瓶颈是模拟对局时，用配套的原版模组、验签公钥、完整视野的两段权重和演练缓存打包。只放离线引擎与训练数据，包内不含签名私钥、线上配置或数据库。模拟器必须能在目标节点的 Linux 上运行。建议使用静态链接的 x86-64 二进制，并先在空目录中验证握手、验签及一组固定对局。

```bash
python -m gtn_ai.p3.bundle --cache runs/open \
  --opening runs/draft.pt --battle runs/battle.pt --engine "$BIN" \
  --vanilla "$PACK/Vanilla Cards.gtnmod" --public-key "$PACK/public.pem" \
  --output runs/paired.zip
```

按上节方法把压缩包传到自己的私有目录，核对本地记录的摘要并解包。根据目标选择阶段。

| 参数 | 训练内容 | 每局最多取点 |
| --- | --- | ---: |
| `opening` | 开局事件 | 1 |
| `draft` | 只改选牌，保留原有重抽决策 | 4 |
| `decks` | 按席位和选牌顺序对齐随机数，结合实际发牌估计牌组价值，学习选牌和重抽 | 5 |
| `draft-review` | 对齐后续发牌，均匀抽取组牌比较点，使用两种折外模型估计收益 | 5 |
| `draft-menu` | 均匀抽取一次选牌，从相同局面逐一走完所有合法选择，包含重抽 | 1 |
| `exchange` | 以当前换牌方案为起点，逐张比较保留和换出，要求已有换牌权重 | 8 |
| `shortlist` | 组牌时均匀抽取分差不超过 6 的决策，比较首选和次选 | 5 |
| `battle` | 出牌并比较第二步 | 4 |
| `positions` | 对比分数接近的动作，用后续局面辅助估值 | 5 |
| `refine` | 在当前战术判断上继续学习主动出牌，保留已有反制策略 | 5 |
| `response` | 只重训反制，比较同一时点响应和放弃的后果 | 5 |
| `timing` | 在整局内均匀抽取符合条件的位置，只调整结束回合的时机 | 5 |

`decks`、`shortlist`、`draft-review` 和 `draft-menu` 需要支持 `--align-draft` 的模拟器。开局和组牌训练兼容两种战斗权重。普通战斗网络用 `battle` 或 `positions`。已有战术比较器时可用 `refine`、`response` 或 `timing`，均保留基础网络。主动出牌排序和反制训练完成后，用尚未调整停手时机的战斗权重训练 `timing`。反制样本较少，默认只训练至少出现 64 次的反制牌。小样本试跑可能达不到门槛，可以合并多批模拟数据后再训练。

模式后两个参数为新种子起点和原局数。将下一节的提交命令替换为下面这条，再检查资源并释放作业。

```bash
job=$(sbatch --hold --parsable train.sbatch "$PWD/releases/$digest" opening 40000001 512)
```

若已有组牌比较器，使用 `draft-review` 采集五个均匀抽取的选牌点，每个点对比实际选择与另一条完整分支，保持后续发牌对齐。打包时可以省略 `--cache`，仅携带模拟所需的签名卡包、公钥、引擎、代码和两段权重。需要 `improve` 的阶段仍要带演练缓存。

```bash
job=$(sbatch --hold --parsable --time=00:20:00 train.sbatch "$PWD/releases/$digest" draft-review 42000001 8192)
```

需要比较同一次选牌的全部候选时，可把上面的阶段改为 `draft-menu`。每局只抽一个位置，但有几个合法选项就完整模拟几局。同一位置的各个结果共享发牌和起始状态，统计时按原局分组。

`draft-review` 和 `draft-menu` 都将局面估计保存为 `gains.jsonl.gz`。核对 `SHA256SUMS` 后按 [组牌续训](PHELREN_3.md#在已有组牌模型上继续学习) 在本地执行第二条命令。稀疏拟合不占卡时，修改正则强度和更新范围时可以复用估计。其余阶段按下面的流程产出候选权重。

每个 CPU 进程各跑一个 Rust 模拟器。训练侧能看见对手手牌和牌堆，陪练只用公开信息。模拟完成后，用一张卡更新候选权重。结果目录同时保存 `trials.jsonl.gz`、`trials.json`、`training.json`。保留这些文件即可在本地重新训练或和其他陪练样本合并。独立评估时固定另一段权重，给受训的开局和战斗分别搭配 `--fixed-battle`、`--fixed-opening`。

模拟完成后先写入 `ROLLOUTS.sha256`，即使训练中断，也可先用 `sha256sum -c ROLLOUTS.sha256` 验证模拟数据并带回本地。`positions`、`exchange`、`decks`、`draft-review`、`draft-menu`、`shortlist`、`refine`、`response`、`timing` 还要取回配套的 `trials.positions.gz`。重用 `timing` 的局面预测还需 `estimates/` 和对应的 `ESTIMATES.sha256`。完成训练的作业另有 `SHA256SUMS`，它同时覆盖数据、训练摘要与模型。五分钟作业先用小批量估算耗时，不能用排队时间推算可用卡时。

开局、组牌和基础战斗训练会先用当前设备执行一次带权嵌入和优化器更新，检查节点上的算子是否可用。预检使用独立模型。若模拟已经完成，后面的训练因节点问题中断，可在原模式、种子和局数后追加原作业编号，直接复用模拟数据。

```bash
# source_job 是同一 runs 目录下已完成模拟的数字作业编号
job=$(sbatch --hold --parsable train.sbatch "$PWD/releases/$digest" decks 5200001 4096 "${source_job:?}")
```

新作业只复制用于训练的输入文件。脚本会核对原校验清单、规则、双方模型、种子范围和采样参数，不覆盖原目录。该操作从发布包内的模型重新拟合，不延续中断时的优化器状态。更换游戏规则或采样方式时，使用新的种子重新模拟。

## 单卡验证

确认资源包及有效期。脚本限制在一个节点、一张卡、一个进程、5 分钟以内，禁用自动重新排队，采用共享分配。下面的命令先把作业挂起。检查队列、时间和 `ReqTRES` 的 `gres/dcu=1` 后再释放。释放并开始运行会消耗卡时。若资源请求与预期不符，使用 `scancel "$job"` 取消自己的挂起作业。

```bash
job=$(sbatch --hold --parsable train.sbatch "$PWD/releases/$digest")
job=${job%%;*}
scontrol show job "$job"
```

```bash
scontrol release "$job"
squeue -j "$job"
sacct -X -j "$job" -o JobID,State,ElapsedRaw,AllocTRES%80,ExitCode
cat "runs/phelren3-$job.log"
```

普通缓存包先确认单卡可见并比较 CPU 与 DCU 的前向分数，再检查损失、梯度更新、缓存来源和规则版本。PPO 还会重新计算采样概率和值。探针吞吐只计算驻卡批次，完整训练还要读取分片并重组动作菜单。

作业完成后，按 `sacct -X` 的整作业记录估算用量。单卡运行秒数除以 3600 即为卡时，5 分钟最多约 0.0833 卡时。不要把作业步骤或排队时间加进去。核对时看 `gres/dcu` 分配数，实际扣减以 SCNet 账单为准。

## 取回候选并在本地评估

成功后将 `runs/<作业号>/candidate.pt` 和同目录的 `SHA256SUMS` 传回本地目录 `runs/download`。在 GTN-AI 根目录执行，沿用[本地训练手册](PHELREN_3.md)的 `A` 参数，指定相同的游戏、引擎、卡包和验签公钥。将 `--init` 指向生成这批轨迹的模型。首包可以直接使用包内的 `init.pt`。

```bash
(cd runs/download && sha256sum -c SHA256SUMS) &&
python -m gtn_ai.p3.iterate "${A[@]}" --init runs/seed.pt \
  --candidate runs/download/candidate.pt --dir runs/check-01 \
  --pairs 100 --seed 230001 --anchor baseline
```

`--candidate` 会跳过采样和训练。对于 PPO，先核对起始权重，再换座对战原模型，最后双方分别对战同一个固定对手。三组共 600 局。结果写入 `runs/check-01/000/result.json`。下轮使用新的目录、独立的评估种子和重新采集的训练数据。通过初筛仍需独立复测。这个命令不会推送、部署或申请计算资源。

依据 [SCNet 计费说明](https://www.scnet.cn/help/docs/mainsite/hpc/advanced-guide/billing-rule/)、[SCNet 环境说明](https://www.scnet.cn/help/docs/mainsite/ai/appendix/environment-conda/)和[海光 DAS 软件包](https://download.sourcefind.cn:65024/4/main/pytorch/DAS2.0/)。
