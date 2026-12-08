"""Aggregate completed optimizer probes. Run with the standard-library Python."""
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/action_optimizer_probe_v1"
MODES = ("native", "zero_gpu", "zero_cpu")
LABELS = {"native": "GPU AdamW", "zero_gpu": "ZeRO-2 GPU AdamW", "zero_cpu": "ZeRO-2 CPUAdam offload"}


def main():
    if not (OUT / "DONE.json").exists():
        raise RuntimeError("Benchmark is incomplete; inspect controller.log before reporting.")
    rows = []
    for path in sorted(OUT.glob("*/summary.json")):
        if path.parent.name.endswith("_pilot"):
            continue
        row = json.loads(path.read_text())
        row["run"] = path.parent.name
        rows.append(row)
    reference_indices = None
    for row in rows:
        folder = OUT / row["run"]
        records = json.loads((folder / "records.json").read_text())
        assert len(records) == 25
        assert [r["update"] for r in records] == list(range(25))
        assert [r["warmup"] for r in records] == [True] * 5 + [False] * 20
        assert all(math.isfinite(r["loss"]) and 0 < r["seconds"] < 3600 for r in records)
        assert (row["checkpoint_calls"] > 0) == row["checkpointing"]
        state = json.loads((folder / "optimizer_state.json").read_text())
        assert state["dtypes"] == ["torch.float32"]
        expected_device = "cpu" if row["mode"] == "zero_cpu" else "cuda:0"
        assert state["devices"] == [expected_device]
        assert abs(state["bytes"] - 8 * row["trainable_parameters"]) <= 16
        deltas = json.loads((folder / "parameter_update.json").read_text())
        assert any(v > 0 for v in deltas.values())
        indices = json.loads((folder / "sample_indices.json").read_text())
        assert len(indices) == 100
        if reference_indices is None:
            reference_indices = indices
        assert indices == reference_indices
    assert len(rows) == json.loads((OUT / "DONE.json").read_text())["runs"]
    (OUT / "verification.json").write_text(json.dumps({
        "completed_runs": len(rows), "all_runs_validated": True,
        "timed_optimizer_updates": len(rows) * 20,
        "identical_training_sample_order": True,
        "state_precision_and_device_verified": True,
        "actual_parameter_updates_verified": True,
        "checkpoint_execution_verified": True,
    }, indent=2))
    base = {}
    for mode in MODES:
        runs = [r for r in rows if r["mode"] == mode and r["micro"] == 1 and r["checkpointing"]]
        assert len(runs) == 2, (mode, len(runs))
        base[mode] = {
            "median_seconds": statistics.mean(r["median_seconds"] for r in runs),
            "repeat_medians": [r["median_seconds"] for r in runs],
            "peak_allocated_GiB": max(r["peak_allocated_GiB"] for r in runs),
            "peak_reserved_GiB": max(r["peak_reserved_GiB"] for r in runs),
            "gpu_process_GiB": max(r["gpu_process_GiB"] for r in runs),
            "rss_GiB": max(r["rss_GiB"] for r in runs),
        }
    reference = base["native"]
    for row in base.values():
        row["speedup"] = reference["median_seconds"] / row["median_seconds"]
        row["time_reduction_percent"] = 100 * (1 - row["median_seconds"] / reference["median_seconds"])
        row["memory_saved_GiB"] = reference["peak_allocated_GiB"] - row["peak_allocated_GiB"]
        row["memory_saved_percent"] = 100 * row["memory_saved_GiB"] / reference["peak_allocated_GiB"]
    best = {mode: min((r for r in rows if r["mode"] == mode), key=lambda r: r["median_seconds"]) for mode in MODES}
    parity = json.loads((OUT / "loss_parity.json").read_text())
    offload_only = {
        "speedup_vs_zero_gpu": base["zero_gpu"]["median_seconds"] / base["zero_cpu"]["median_seconds"],
        "time_change_percent": 100 * (base["zero_cpu"]["median_seconds"] / base["zero_gpu"]["median_seconds"] - 1),
        "memory_saved_GiB": base["zero_gpu"]["peak_allocated_GiB"] - base["zero_cpu"]["peak_allocated_GiB"],
    }
    comparison = {"matched_config": base, "offload_vs_same_zero_framework": offload_only, "fastest_observed": best, "initial_loss_parity": parity}
    (OUT / "comparison.json").write_text(json.dumps(comparison, indent=2))

    lines = [
        "# Action DiT 优化器基准实测", "",
        "测试日期：2026-12-03。单卡 RTX PRO 5000 72GB Blackwell；Threadripper PRO 7955WX（16 核 / 32 线程），125 GiB RAM。",
        "PyTorch 2.11.0+cu130，DeepSpeed 0.18.5；CPUAdam 使用 8 个 OpenMP 线程。", "",
        f"实测结论：在本机当前 Action-only 设置下，CPU offload 相对原生 AdamW 节省 {base['zero_cpu']['memory_saved_percent']:.1f}% allocated 峰值显存，但同配置每次更新耗时为原生的 {base['zero_cpu']['median_seconds']/base['native']['median_seconds']:.2f} 倍。",
        f"本次扫描最快的原生配置为 micro={best['native']['micro']}、累积={best['native']['accumulation']}、checkpointing={best['native']['checkpointing']}，{best['native']['median_seconds']:.3f} 秒/update；CPU offload 最快为 {best['zero_cpu']['median_seconds']:.3f} 秒/update。当前有效 batch=4 下，优先使用原生 AdamW。", "",
        "## 相同训练配置", "",
        "micro batch=1，梯度累积=4，有效 batch=4，Action gradient checkpointing 开启。每个独立进程预热 5 个 optimizer update，再测量 20 个；重复两次。表中时间为两次运行中位数的平均值，显存为两次峰值的最大值。", "",
        "| 配置 | 秒/update | 样本/秒 | 加速倍数 | 耗时变化 | allocated 峰值 GiB | 显存节省 | reserved 峰值 GiB | CPU RSS 峰值 GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, r in base.items():
        lines.append(f"| {LABELS[mode]} | {r['median_seconds']:.3f} | {4/r['median_seconds']:.3f} | {r['speedup']:.3f}× | {-r['time_reduction_percent']:+.1f}% | {r['peak_allocated_GiB']:.2f} | {r['memory_saved_GiB']:.2f} GiB ({r['memory_saved_percent']:.1f}%) | {r['peak_reserved_GiB']:.2f} | {r['rss_GiB']:.2f} |")
    lines += ["", "重复运行的中位耗时（秒/update）：", ""]
    for mode, r in base.items():
        lines.append(f"- {LABELS[mode]}：" + ", ".join(f"{x:.3f}" for x in r["repeat_medians"]))
    lines += ["", f"在相同 ZeRO-2 框架内，CPU offload 相对 GPU optimizer 的时间变化为 {offload_only['time_change_percent']:+.1f}%，allocated 显存减少 {offload_only['memory_saved_GiB']:.2f} GiB。这个比较将 ZeRO 框架本身的开销与 offload 的额外影响分开。"]
    lines += ["", "## 各模式最快观察配置", "",
              "| 配置 | micro / 累积 | checkpointing | 秒/update | allocated GiB |",
              "|---|---:|---|---:|---:|"]
    for mode, r in best.items():
        lines.append(f"| {LABELS[mode]} | {r['micro']} / {r['accumulation']} | {r['checkpointing']} | {r['median_seconds']:.3f} | {r['peak_allocated_GiB']:.2f} |")
    ratio = best["native"]["median_seconds"] / best["zero_cpu"]["median_seconds"]
    lines += ["", f"各自选择本次扫描中最快配置后，CPU offload 相对原生 AdamW 的吞吐比为 {ratio:.3f}×。"]
    lines += ["", "## Batch / checkpointing 扫描", "", "以下扫描各一次，不能将微小差异当作稳定收益；仅在每种模式 checkpointing 开启时最快的 micro batch 上尝试关闭 checkpointing。", "",
              "| 配置 | micro / 累积 | checkpointing | 秒/update | allocated GiB | reserved GiB |",
              "|---|---:|---|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {LABELS[r['mode']]} | {r['micro']} / {r['accumulation']} | {r['checkpointing']} | {r['median_seconds']:.3f} | {r['peak_allocated_GiB']:.2f} | {r['peak_reserved_GiB']:.2f} |")
    failures = [p.parent.name for p in OUT.glob("*/FAILED.json") if not (p.parent / "summary.json").exists()]
    if failures:
        lines += ["", "未成功完成的配置（详细原因见各目录 FAILED.json）：" + ", ".join(failures)]
    lines += ["", "## 数值与测量边界", "",
              f"三组首个 update 的平均初始 loss：`{json.dumps(parity['initial_losses'])}`。相对 native 的最大偏差 {100*max(parity['relative_error'].values()):.4f}%，阈值 1%。",
              "每次运行检查 Adam 两组动量均为 FP32，并确认其所在设备；CPU offload 的动量在 CPU，其余两组在 GPU。采样参数确实发生更新；冻结 Video DiT 无梯度且参数版本保持不变；实际 gradient checkpoint 调用数与开关一致。",
              "训练对象为原版 LIBERO 权重的完整 Action DiT + proprio encoder（929,436,167 参数）；Video DiT 冻结。使用官方 action-only flow-matching loss。输入是主视角首帧复制到横向两半，224×448，声明 17 帧未来视频、32 步动作。这个基准不等价于 Video DiT LoRA 训练，也不包含未来多步视频去噪。",
              "三组均显式启用 BF16 autocast。三组均保留 FP32 可训练参数和 FP32 Adam state，初始参数统一从 BF16 权重量化值开始。DeepSpeed 使用 torch_autocast 而不启用全模型 BF16 存储转换；梯度累积/裁剪存在框架实现差别，不宣称整个更新过程逐位相等。",
              "同一 micro batch 的样本及随机种子完全一致；不同 micro batch 的随机噪声分组不同，故只用于吞吐/显存扫描，不用于比较训练效果。训练集样本预载入 CPU，计时包含 batch 拼接、传输、冻结视频条件编码、Action 前后向和 optimizer update；不包含模型加载、磁盘读数据、验证或存盘。",
              "allocated/reserved 是预热后 PyTorch 峰值；NVML 进程显存和 CPU RSS 每 0.2 秒采样，包括预热，因此为辅助指标。模型加载时 CPU 峰值另记为 cpu_lifetime_maxrss_GiB。optimizer_host_seconds 对 GPU 只测异步调用提交时间，不能直接与 CPU 更新耗时比较。",
              "setup_attempts 保留精度配置与 checkpoint 生效检查修正前的调试记录，不参与结果统计。所有训练参数在进程退出时丢弃，没有保存或覆盖正式模型检查点。", "",
              "复现入口：`python training/optimizer_probe/launch.py`；聚合：`python training/optimizer_probe/report.py`。详细环境与限制见 `training/optimizer_probe/README.md`。", ""]
    (OUT / "report.md").write_text("\n".join(lines))
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
