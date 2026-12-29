#!/usr/bin/env python3
"""题 04：本机 RTX 5070 Ti GEMM/带宽校准与 Granite 纯 Prefill / 固定 KV 单步 Decode 拆测。

标准用法（完成 TODO 后在 mini_basalt/ 下执行，对齐规划 3.3 B）：
    python bench/roofline.py --config configs/granite.yaml --out results/raw/04
    python bench/roofline.py --config configs/granite.yaml --mode calibrate --out results/raw/04
    python bench/roofline.py --config configs/granite.yaml --mode tiny --out results/raw/04
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
import copy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.common import (  # noqa: E402
    load_yaml,
    set_deterministic_seed,
    write_csv,
    write_json,
    write_manifest,
    time_callable,
)
from analysis.ledger import (  # noqa: E402
    decode_traffic,
    granite_3_0_1b_a400m_spec,
    kv_bytes,
    layer_flops,
    tiny_decoder_spec,
    weight_bytes,
)
from analysis.roofline import (  # noqa: E402
    HardwareCalibration,
    RooflinePoint,
    find_max_deviation_point,
    plot_roofline_comparison,
    predict_time_floor,
)


def _dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping[name.strip().lower()]


# ---------------------------------------------------------------------------
# 核心 TODO：本机微基准校准 + 纯 Prefill / 固定 KV 单步 Decode 拆测
# ---------------------------------------------------------------------------


def calibrate_gemm_tflops(
    m: int,
    n: int,
    k: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
    warmup: int = 2,
    repeat: int = 5,
) -> dict[str, Any]:
    """用大矩阵稠密 GEMM 实测本机在目标 dtype 下的可持续算力 `P_sust`。

    契约与输入/输出：
    - `m, n, k`: GEMM 矩阵尺寸（推荐 >= 4096 以打满 Tensor Core）。
    - `dtype`, `device`: 必须与后续被测模型保持同一 dtype（如 BF16）与同一 GPU。
    - `warmup`, `repeat`: 预热轮次与正式重复轮次（通过 `analysis.common.time_callable` 计时）。
    - 返回字典，必含键：
      `"sustained_flops_per_s"` (float), `"sustained_tflops"` (float),
      `"cuda_ms_median"` (float | None), `"wall_ms_median"` (float),
      `"flops"` (int, 2*M*N*K), `"shape"` (`[m, n, k]`), `"dtype"` (str)。

    关键纪律：
    - 禁止在被测函数体内插入逐算子同步；使用 `time_callable` 获取 CUDA Event + 边界同步墙钟中位数。
    - 验收标准：见 `实习规划.md` 题 04 与 `tests/test_roofline.py`。
    """
    # raise NotImplementedError(
    #     "TODO(Q04-BENCH-1): Benchmark dense GEMM to calibrate sustained P_sust (FLOP/s & TFLOP/s)"
    # )
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"Invalid GEMM shape: m={m}, n={n}, k={k} must all be positive integers.")
    with torch.inference_mode():
        O = torch.empty((m, n), dtype=dtype, device=device)
        A = torch.rand((m, k), dtype=dtype, device=device)
        B = torch.rand((k, n), dtype=dtype, device=device)
        dev = torch.device(device)
        flops = 2 * m * n * k
        time = time_callable(lambda: torch.mm(A, B, out=O), warmup=warmup, repeat=repeat,use_cuda=(dev.type == "cuda"))
        cuda_ms_median = float(time.cuda_ms_median) if time.cuda_ms_median is not None else None
        wall_ms_median = float(time.wall_ms_median) if time.wall_ms_median is not None else None
        sustained_flops_per_s = flops / (cuda_ms_median * 1e-3) if cuda_ms_median is not None else flops / (wall_ms_median * 1e-3)
        return {
            "sustained_flops_per_s": sustained_flops_per_s,
            "sustained_tflops": sustained_flops_per_s / 1e12,
            "cuda_ms_median": cuda_ms_median,
            "wall_ms_median": wall_ms_median,
            "flops": flops,
            "shape": [m, n, k],
            "dtype": str(dtype),
        }

def calibrate_memory_bandwidth_gbps(
    buffer_bytes: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
    warmup: int = 2,
    repeat: int = 5,
) -> dict[str, Any]:
    """用超过 GPU L2 容量的连续大数组读写实测本机可持续显存带宽 `BW_sust`。

    契约与输入/输出：
    - `buffer_bytes`: 单缓冲区字节数（本机 RTX 5070 Ti 建议 >= 256 MiB 以彻底打穿 L2 Cache）。
    - `dtype`, `device`: 目标精度与设备。
    - 返回字典，必含键：
      `"sustained_bytes_per_s"` (float), `"sustained_gbps"` (float),
      `"buffer_bytes"` (int), `"total_traffic_bytes"` (int),
      `"cuda_ms_median"` (float | None), `"wall_ms_median"` (float)。

    关键坑点：
    1. 一次数组拷贝 `dst.copy_(src)` 同时包含读 `src` 与写 `dst`，总显存流量 `total_traffic_bytes`
       为两倍单缓冲字节（必须在返回字段明确记录口径，避免带宽少算一半或虚高一倍）。
    2. 缓冲区尺寸过小会命中 L2 Cache，测出虚高的伪显存带宽；当 `buffer_bytes <= 0` 抛 `ValueError`。
    3. 验收标准：见 `实习规划.md` 题 04 与 `tests/test_roofline.py`。
    """
    if buffer_bytes <= 0:
        raise ValueError(f"Invalid buffer size: buffer_bytes={buffer_bytes} must be a positive integer.")
    if buffer_bytes // torch.empty((), dtype=dtype).element_size() <= 0:
        raise ValueError(f"Invalid buffer size: buffer_bytes={buffer_bytes} is too small for dtype={dtype}.")
    # raise NotImplementedError(
    #     "TODO(Q04-BENCH-2): Benchmark >L2 streaming array copy to calibrate sustained BW_sust (B/s & GB/s)"
    # )
    dev = torch.device(device)
    with torch.inference_mode():
        src = torch.rand(buffer_bytes//torch.empty((), dtype=dtype).element_size(), dtype=dtype, device=device)
        dst = torch.empty(buffer_bytes//torch.empty((), dtype=dtype).element_size(), dtype=dtype, device=device)
        time = time_callable(
            lambda: dst.copy_(src),
            warmup=warmup,
            repeat=repeat,
            use_cuda=(dev.type == "cuda"),
            )
        cuda_ms_median = float(time.cuda_ms_median) if time.cuda_ms_median is not None else None
        wall_ms_median = float(time.wall_ms_median) if time.wall_ms_median is not None else None
        sustained_bytes_per_s = (2 * buffer_bytes) / (cuda_ms_median * 1e-3) if cuda_ms_median is not None else (2 * buffer_bytes) / (wall_ms_median * 1e-3)
        return {
            "sustained_bytes_per_s": sustained_bytes_per_s,
            "sustained_gbps": sustained_bytes_per_s / 1e9,
            "buffer_bytes": buffer_bytes,
            "total_traffic_bytes": 2 * buffer_bytes,
            "cuda_ms_median": cuda_ms_median,
            "wall_ms_median": wall_ms_median,
        }


def benchmark_prefill_and_decode_split(
    model: Any,
    *,
    seq_len: int,
    batch_size: int,
    vocab_size: int,
    device: torch.device | str = "cuda",
    warmup: int = 2,
    repeat: int = 5,
) -> dict[str, Any]:
    """分离测量模型的【纯 Prefill】与【给定固定历史 KV 快照的单步 Decode】耗时。

    契约与输入/输出：
    - `model`: HuggingFace CausalLM（或兼容 `model(input_ids=..., past_key_values=..., use_cache=True)` 的模型，
      亦支持题 02 的 `TinyDecoder`）。
    - `seq_len`: Prefill 长度 / Decode 历史 KV 长度 (`>= 1`)。
    - `batch_size`: 批大小 (`>= 1`)。
    - `vocab_size`: 用于生成确定性合法 `input_ids`。
    - 返回字典，必含键：
      `"seq_len"`, `"batch_size"`,
      `"prefill_cuda_ms_median"`, `"prefill_wall_ms_median"`, `"prefill_timing"` (dict),
      `"decode_cuda_ms_median"`, `"decode_wall_ms_median"`, `"decode_timing"` (dict)。

    关键计时红线（规划题 04）：
    1. 必须在 `model.eval()` + `torch.inference_mode()` 下运行。
    2. 历史 KV 快照的预构建与隔离复制必须完全放在 **计时区域之外**；
       同时确保 `repeat` 轮重复测 Decode 时，历史快照长度始终锁定为 `seq_len`，
       绝不能因原地 append 导致每轮长度递增（`seq_len, seq_len+1, ...`）污染对比！
    3. 正式轮先预热再重复 `repeat` 次（建议 `>= 5`），不把冷启动计入稳态。
    4. 验收标准：见 `实习规划.md` 题 04 与 `tests/test_roofline.py`。
    """
    # raise NotImplementedError(
    #     "TODO(Q04-BENCH-3): Measure isolated pure Prefill and fixed-KV single-step Decode latencies"
    # )
    if seq_len < 1 or batch_size < 1:
        raise ValueError(f"Invalid seq_len={seq_len} or batch_size={batch_size}: must be >= 1.")
    model.eval()
    model.to(device)
    dev = torch.device(device)
    is_tiny_decoder = hasattr(model, "make_kv_cache")
    with torch.inference_mode():
        p = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long, device=device)
        if is_tiny_decoder:
            prefill_time = time_callable(lambda: model(input_ids=p, past_kv=model.make_kv_cache()), warmup=warmup, repeat=repeat, use_cuda=(dev.type == "cuda"))
        else:
            prefill_time = time_callable(lambda: model(input_ids=p, use_cache=True),warmup=warmup, repeat=repeat, use_cuda=(dev.type == "cuda"))
        prefill_cuda_ms_median = float(prefill_time.cuda_ms_median) if prefill_time.cuda_ms_median is not None else None
        prefill_wall_ms_median = float(prefill_time.wall_ms_median) if prefill_time.wall_ms_median is not None else None

        if is_tiny_decoder:
            past_kv = model.make_kv_cache()
            model(input_ids=p, past_kv=past_kv)  # 预填充 KV
        else:
            past_kv = model(input_ids=p, use_cache=True).past_key_values  # 预填充 KV
        next_token_input = torch.randint(0, vocab_size, (batch_size, 1), dtype=torch.long, device=device)
        sanpshot_kv = [copy.deepcopy(past_kv) for _ in range(warmup + repeat)]  # 深拷贝 KV 快照，避免原地 append 污染后续轮次
        kv_iter = iter(sanpshot_kv)
        if is_tiny_decoder:
            decode_time = time_callable(lambda: model(input_ids=next_token_input, past_kv=next(kv_iter)), warmup=warmup, repeat=repeat, use_cuda=(dev.type == "cuda"))
        else:
            decode_time = time_callable(lambda: model(input_ids=next_token_input, past_key_values=next(kv_iter), use_cache=True), warmup=warmup, repeat=repeat, use_cuda=(dev.type == "cuda"))
        decode_cuda_ms_median = float(decode_time.cuda_ms_median) if decode_time.cuda_ms_median is not None else None
        decode_wall_ms_median = float(decode_time.wall_ms_median) if decode_time.wall_ms_median is not None else None
        
        return {
            "seq_len": seq_len,
            "batch_size": batch_size,
            "prefill_cuda_ms_median": prefill_cuda_ms_median,
            "prefill_wall_ms_median": prefill_wall_ms_median,
            "prefill_timing": prefill_time.to_dict(),
            "decode_cuda_ms_median": decode_cuda_ms_median,
            "decode_wall_ms_median": decode_wall_ms_median,
            "decode_timing": decode_time.to_dict(),
        }

# ---------------------------------------------------------------------------
# 校准 + 扫描 + 落盘 CLI 编排外壳（AI 完整实现）
# ---------------------------------------------------------------------------


def run_calibration(cfg: dict[str, Any], device: torch.device) -> HardwareCalibration:
    roof = cfg.get("roofline", {})
    timing = cfg.get("timing", {})
    dtype_name = str(roof.get("dtype", cfg["model"].get("dtype", "bfloat16")))
    dtype = _dtype_from_name(dtype_name) if device.type == "cuda" else torch.float32
    m = int(roof.get("gemm_m", 4096))
    n = int(roof.get("gemm_n", 4096))
    k = int(roof.get("gemm_k", 4096))
    buf_bytes = int(roof.get("bw_buffer_mib", 512)) * (1024**2)
    warmup = int(timing.get("warmup_iters", 2))
    repeat = int(timing.get("repeat_iters", 5))

    gemm_res = calibrate_gemm_tflops(m, n, k, dtype=dtype, device=device, warmup=warmup, repeat=repeat)
    bw_res = calibrate_memory_bandwidth_gbps(buf_bytes, dtype=dtype, device=device, warmup=warmup, repeat=repeat)
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    return HardwareCalibration(
        device_name=dev_name,
        dtype=str(dtype).replace("torch.", ""),
        peak_sust_flops_per_s=float(gemm_res["sustained_flops_per_s"]),
        bw_sust_bytes_per_s=float(bw_res["sustained_bytes_per_s"]),
        gemm_shape=(m, n, k),
        bw_buffer_bytes=buf_bytes,
        warmup=warmup,
        repeat=repeat,
    )


def run_roofline_experiment(
    cfg: dict[str, Any],
    *,
    mode: str,
    out_dir: Path,
    figures_dir: Path,
) -> Path:
    set_deterministic_seed(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    cal = run_calibration(cfg, device)
    cal_path = write_json(out_dir / "calibration.json", cal.to_dict())
    print(
        f"[roofline] Calibrated {cal.device_name} ({cal.dtype}): "
        f"P_sust={cal.peak_sust_tflops:.2f} TFLOP/s, BW_sust={cal.bw_sust_gbps:.1f} GB/s"
    )
    if mode == "calibrate":
        return cal_path

    roof = cfg.get("roofline", {})
    timing = cfg.get("timing", {})
    warmup = int(timing.get("warmup_iters", 2))
    repeat = int(timing.get("repeat_iters", 5))

    if mode == "tiny":
        from labs.tiny_decoder import TinyDecoder, TinyDecoderConfig

        tiny_cfg = TinyDecoderConfig()
        model = TinyDecoder(tiny_cfg).to(device).eval()
        spec = tiny_decoder_spec(tiny_cfg, dtype_bytes=4)
        seq_lens = [32, 128]
        batches = [1, 4]
    else:
        from transformers import AutoModelForCausalLM

        mcfg = cfg["model"]
        dtype = _dtype_from_name(str(mcfg.get("dtype", "bfloat16")))
        model = AutoModelForCausalLM.from_pretrained(
            mcfg["name"],
            revision=mcfg["revision"],
            torch_dtype=dtype,
        ).to(device).eval()
        spec = granite_3_0_1b_a400m_spec(dtype_bytes=2)
        seq_lens = [int(x) for x in roof.get("seq_lens", [128, 512, 2048])]
        batches = [int(x) for x in roof.get("batches", [1, 4])]

    w_summary = weight_bytes(spec)
    points: list[RooflinePoint] = []
    for batch in batches:
        for seq_len in seq_lens:
            measured = benchmark_prefill_and_decode_split(
                model,
                seq_len=seq_len,
                batch_size=batch,
                vocab_size=spec.vocab_size,
                device=device,
                warmup=warmup,
                repeat=repeat,
            )

            # Prefill Roofline 点
            pf_flops = layer_flops(spec, seq_len=seq_len, batch_size=batch, past_len=0)["total_flops"]
            pf_kv = kv_bytes(spec, seq_len=seq_len, batch_size=batch).effective_kv_bytes
            pf_bytes = w_summary.total_bytes + pf_kv
            pf_pt = predict_time_floor(
                label=f"prefill_b{batch}_s{seq_len}",
                phase="prefill",
                batch_size=batch,
                seq_len=seq_len,
                flops=float(pf_flops),
                bytes_moved=float(pf_bytes),
                calibration=cal,
            )
            pf_pt.attach_measurement(
                measured["prefill_cuda_ms_median"],
                float(measured["prefill_wall_ms_median"]),
            )
            points.append(pf_pt)

            # Decode Roofline 点
            dc_flops = layer_flops(spec, seq_len=1, batch_size=batch, past_len=seq_len)["total_flops"]
            dc_traffic = decode_traffic(spec, history_len=seq_len, batch_size=batch)
            dc_bytes = dc_traffic.total_read_bytes + dc_traffic.kv_new_write_bytes
            dc_pt = predict_time_floor(
                label=f"decode_b{batch}_s{seq_len}",
                phase="decode",
                batch_size=batch,
                seq_len=seq_len,
                flops=float(dc_flops),
                bytes_moved=float(dc_bytes),
                calibration=cal,
            )
            dc_pt.attach_measurement(
                measured["decode_cuda_ms_median"],
                float(measured["decode_wall_ms_median"]),
            )
            points.append(dc_pt)

    csv_path = write_csv(out_dir / "roofline.csv", [p.to_dict() for p in points])
    worst = find_max_deviation_point(points)
    write_json(out_dir / "max_deviation_point.json", worst.to_dict())
    fig_path = plot_roofline_comparison(
        csv_path,
        figures_dir / "q04_roofline_pred_vs_meas.png",
        subtitle=f"{cal.device_name} ({cal.dtype}) | P={cal.peak_sust_tflops:.1f} TF/s, BW={cal.bw_sust_gbps:.0f} GB/s | n={repeat}",
    )
    write_manifest(
        out_dir,
        run_id=f"q04_roofline_{mode}",
        experiment="q04_roofline",
        command=[sys.executable, *sys.argv],
        config=cfg,
        artifacts={
            "calibration": str(cal_path),
            "csv": str(csv_path),
            "figure": str(fig_path),
        },
        seed=int(cfg.get("seed", 42)),
        model_name=spec.name,
        model_revision=str(cfg["model"]["revision"]) if mode != "tiny" else None,
    )
    print(f"[roofline] Saved CSV -> {csv_path}, Figure -> {fig_path}")
    print(f"[roofline] Max deviation point for NCU/NSYS attribution: {worst.label} (gap={worst.gap_ratio:.2f}x)")
    return csv_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Q04 local hardware Roofline calibration & Prefill/Decode split.")
    parser.add_argument("--config", type=Path, default=Path("configs/granite.yaml"))
    parser.add_argument("--mode", choices=("calibrate", "tiny", "granite"), default="granite")
    parser.add_argument("--out", type=Path, default=Path("results/raw/04"))
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_yaml(args.config)
    run_roofline_experiment(cfg, mode=args.mode, out_dir=args.out, figures_dir=args.figures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
