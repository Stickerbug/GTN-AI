"""Package a prepared cache and the small training-only dependency set for an offline worker."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

from .features import FORMAT
from .model import load_policy
from .train import SPLIT_VERSION


def paired_files(args, info):
    """Check the standalone signed simulator before sending it to a compute node."""
    from .arena import engine
    from .model import StagedPolicy

    policy = StagedPolicy(load_policy(args.opening), load_policy(args.battle))
    key = args.public_key.read_text(encoding="ascii").strip()
    if (not key.startswith("-----BEGIN PUBLIC KEY-----") or not key.endswith("-----END PUBLIC KEY-----")
            or "PRIVATE KEY" in key):
        raise ValueError("expected a verification public key only")
    with tempfile.TemporaryDirectory() as work:
        with engine(args.engine, Path(work), args.vanilla, args.public_key,
                    require_full=True, checkpoint=True) as (_, fingerprint):
            if not info:
                info.update(fingerprint=fingerprint, opponent_view="full", count=0, seeds=0)
            if not (fingerprint == policy.fingerprint == info["fingerprint"]
                    and policy.opponent_view == info.get("opponent_view") == "full"):
                raise ValueError("arena, weights and rehearsal cache must match")
    return {"gtn-server": args.engine, "Vanilla Cards.gtnmod": args.vanilla, "public.pem": args.public_key,
            "opening.pt": args.opening, "battle.pt": args.battle}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="omit for paired estimation without neural rehearsal")
    parser.add_argument("--init", type=Path, help="exact sampling checkpoint for PPO")
    for name in ("opening", "battle", "engine", "vanilla", "public-key"):
        parser.add_argument("--" + name, type=Path, help="paired simulated training only")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = (args.opening, args.battle, args.engine, args.vanilla, args.public_key)
    paired = all(inputs)
    if any(inputs) and (not paired or args.init):
        parser.error("paired training requires --opening, --battle, --engine, --vanilla and --public-key only")
    if not paired and not args.cache:
        parser.error("provide --cache or a full paired simulator")
    policy = load_policy(args.init, trainable=True) if args.init else None
    files, info = {}, {}
    if args.cache:
        manifest = args.cache / "manifest.json"
        info = json.loads(manifest.read_text(encoding="utf-8"))
        if info["format"] != FORMAT or info.get("split_version") != SPLIT_VERSION:
            parser.error("rebuild stale cache before packaging")
        if not paired and info["source"] != (policy.digest if policy else "baseline"):
            parser.error("cache and sampling policy mismatch")
        if policy and (policy.fingerprint != info["fingerprint"]
                       or policy.opponent_view != info.get("opponent_view", "public")):
            parser.error("cache and sampling policy mismatch")
        files["cache/manifest.json"] = manifest
        for i in range(info["shards"]):
            name = f"{i:06d}.pt"
            files[f"cache/{name}"] = args.cache / name
    for name in ("__init__", "model", "features", "probe", "train"):
        files[f"p3/{name}.py"] = Path(__file__).with_name(f"{name}.py")
    if policy:
        files["init.pt"] = args.init
    if paired:
        files.update(paired_files(args, info))
        for name in ("arena", "matched", "trials", "improve", "positions", "packing", "value", "decks", "draft_forecast", "tactics", "rank", "guard", "timing",
                     "composition", "draft_rank", "sequence", "exchange", "mulligan", "comparison", "equipment", "continuations",
                     "planning", "turn_plan", "train_turn_plan"):
            files[f"p3/{name}.py"] = Path(__file__).with_name(f"{name}.py")
    if not all(path.is_file() for path in files.values()):
        parser.error("missing files")
    objective = "--objective ppo --init init.pt" if policy else "--objective imitate"
    readme = f"""# Phelren 3 离线训练

本包有 {info['seeds']} 个种子、{info['count']} 次决策。对方信息范围为 `{info.get('opponent_view','public')}`。规则指纹为 `{info['fingerprint']}`。
只含训练所需的张量、代码和必要的采样权重。无需游戏进程、联网或账号。
解压至可写目录，使用 Python 3.10+、NumPy 和设备配套的 PyTorch。保留平台提供的驱动与 PyTorch。

先在普通 CPU 环境运行。每次训练指定新的输出文件名。

```sh
sha256sum -c SHA256SUMS
python -m p3.probe --cache cache --device cpu
python -m p3.train --cache cache {objective} --device cpu --epochs 1 --output trial.pt
```

仅在获得算力使用许可后，若平台 PyTorch 用 torch.cuda 暴露 DCU，可将两处 cpu 换为 cuda。
先跑 probe 验证前向、反向与优化器，再比较完整训练耗时。探针的驻卡吞吐不含数据读取。
输出目录需要支持硬链接及原子替换。将 .pt 带回原游戏规则下做换座评估。
PPO 只能使用采样时的权重更新一次，新一轮需要重新采集。任何训练都不会自动发布。
"""
    if paired:
        readme = f"""# Phelren 3 配对自博弈

规则指纹为 `{info['fingerprint']}`。同一对局只有受训一方能看见完整的对手牌区。
包含离线模拟器、签名原版模组及验签公钥、两段权重和 {info['count']} 个演练决策。
先核对压缩包摘要，解压后执行 `sha256sum -c SHA256SUMS`。只在计算节点运行。
使用配套的 tools/scnet/train.sbatch，按解压目录、阶段、起始种子、对局数传参。
本地使用时先给 gtn-server 执行权限。训练结果仍需独立换座复测。
"""
    hashes = []
    with zipfile.ZipFile(args.output, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as out:
        out.writestr("README.md", readme)
        for name, path in files.items():
            data = path.read_bytes()
            out.writestr(name, data)
            hashes.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
        out.writestr("SHA256SUMS", "".join(hashes))


if __name__ == "__main__":
    main()
