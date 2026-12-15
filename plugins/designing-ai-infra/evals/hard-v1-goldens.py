#!/usr/bin/env python3
"""Эталоны числовых критериев benchmark-hard-v1 (designing-ai-infra).

Эталоны считаются независимо от калькулятора скилла: scripts/calc.py и
infra_calc не импортируются, формулы книги записаны здесь заново, входы
читаются из фикстур evals/fixtures/hard-*. У каждой формулы — раздел книги.

Запуск из корня репозитория:

    python3 plugins/designing-ai-infra/evals/hard-v1-goldens.py           # эталоны
    python3 plugins/designing-ai-infra/evals/hard-v1-goldens.py --json    # то же в JSON
    python3 plugins/designing-ai-infra/evals/hard-v1-goldens.py --crosscheck

--crosscheck дополнительно запускает (отдельным процессом) каждую команду
калькулятора, процитированную в derivation числовых критериев набора, и
печатает её вывод рядом с эталоном; так получен hard-v1-goldens.out.
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

import yaml

EVALS = Path(__file__).resolve().parent
FIX = EVALS / "fixtures"
SET = EVALS / "benchmark-hard-v1.json"
SKILL = EVALS.parent / "skills/designing-ai-infra"
GiB = 2**30
OUT: dict[str, dict[str, float]] = {}


def put(task: str, key: str, value: float) -> None:
    OUT.setdefault(task, {})[key] = value


def cfg(name: str) -> dict:
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def yml(name: str) -> dict:
    return yaml.safe_load((FIX / name).read_text(encoding="utf-8"))


def num(text: str) -> float:
    """Первое число в строке вида '29.6 GB'."""
    return float(re.search(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", str(text)).group(0))


# --- общие формулы ---------------------------------------------------------


def dense_params(c: dict) -> tuple[int, int]:
    """Параметры плотной модели и таблица эмбеддингов (глава 2, 2.6.2; глава 6, 6.2.2)."""
    h, L = c["hidden_size"], c["num_hidden_layers"]
    H, K = c["num_attention_heads"], c["num_key_value_heads"]
    d = c.get("head_dim") or h // H
    attn = 2 * h * H * d + 2 * h * K * d
    mlp = 3 * h * c["intermediate_size"]
    norms = 2 * h + (2 * d if c["model_type"] == "qwen3" else 0)
    emb = c["vocab_size"] * h
    head = 0 if c.get("tie_word_embeddings") else emb
    return emb + head + h + L * (attn + mlp + norms), emb


def kv_per_token(layers: int, kv_heads: int, head_dim: int, b: float) -> float:
    """KV на токен = 2 (K и V) × слои × KV-головы × размерность × байты
    (references/source-book/chapter8.md:52, 8.1.2)."""
    return 2 * layers * kv_heads * head_dim * b


def end_of_generation_tokens(inp: int, out: int, block: int) -> int:
    """Длина к концу генерации: вход + выход − 1, вверх до блока KV
    (references/source-book/chapter8.md:52, 8.1.2)."""
    return math.ceil((inp + out - 1) / block) * block


def ring_time(n: int, msg: float, bw: float, alpha: float = 0.0) -> float:
    """Кольцо: 2(n−1)α + 2(n−1)M/(nB), B — в одном направлении
    (references/source-book/chapter6.md:511, формула 6-9)."""
    return 2 * (n - 1) * alpha + 2 * (n - 1) * msg / (n * bw)


def nccl_rows(text: str, block: int) -> dict[int, tuple[float, float, float, float]]:
    """Строки таблицы all_reduce_perf: size -> (t_out, busbw_out, t_in, busbw_in).
    block — номер прогона в файле (0, 1)."""
    parts = re.split(r"^=== Прогон \d.*$", text, flags=re.M)
    body = parts[block + 1] if len(parts) > 1 else text
    rows = {}
    for line in body.splitlines():
        f = line.split()
        if len(f) == 13 and f[0].isdigit():
            rows[int(f[0])] = (float(f[5]), float(f[7]), float(f[9]), float(f[11]))
    return rows


# --- h01: TP8 и 4 KV-головы, активации при боевом max_num_batched_tokens --


def h01() -> None:
    c = cfg("hard-h01-config.json")
    b = yml("hard-h01-brief.yaml")
    eng = b["production_engine"]
    tp = eng["tensor_parallel_size"]
    # TP больше числа KV-голов: каждая голова хранится на tp/kv картах, на карту — одна голова
    # (references/source-book/chapter6.md:224)
    heads_per_gpu = max(1, c["num_key_value_heads"] // tp)
    kv_gpu = kv_per_token(c["num_hidden_layers"], heads_per_gpu, c["head_dim"], 2)
    tok = end_of_generation_tokens(
        b["workload"]["session_input_tokens_max"],
        b["workload"]["session_output_tokens_max"],
        eng["block_size"],
    )
    log = (FIX / "hard-h01-trial-launch.log").read_text(encoding="utf-8")
    mbt = [int(x) for x in re.findall(r"'max_num_batched_tokens': (\d+)", log)]
    prof = re.findall(r"= ([\d.]+)GiB; model weights take ([\d.]+)GiB; non_torch_memory takes ([\d.]+)GiB; "
                      r"PyTorch activation peak memory takes ([\d.]+)GiB", log)
    budget, weights, non_torch = (float(x) for x in prof[0][:3])
    acts = [float(p[3]) for p in prof]
    # активации растут линейно с max_num_batched_tokens (три точки на одной прямой);
    # продовый запуск — с max_num_batched_tokens из production_engine
    slope = (acts[-1] - acts[0]) / (mbt[-1] - mbt[0])
    act_prod = acts[0] + slope * (eng["max_num_batched_tokens"] - mbt[0])
    # бюджет карты M_w + M_KV + M_a + M_u ≤ C (references/source-book/chapter8.md:52)
    pool = (budget - weights - non_torch - act_prod) * GiB
    pool_trial = (budget - weights - non_torch - acts[1]) * GiB      # 8192, как в пробном запуске
    # целое число запросов (references/source-book/chapter2.md:823)
    sessions = math.floor(pool / (kv_gpu * tok))
    target = b["workload"]["concurrent_sessions_target"]
    naive_kv = kv_per_token(c["num_hidden_layers"], c["num_key_value_heads"], c["head_dim"], 2) / tp
    put("h01", "kv_bytes_per_token_per_gpu", kv_gpu)
    put("h01", "tokens_per_session_end", tok)
    put("h01", "activation_gib_at_production_mbt", act_prod)
    put("h01", "kv_pool_per_gpu_bytes", pool)
    put("h01", "sessions_per_server", sessions)
    put("h01", "servers", math.ceil(target / sessions))
    put("h01", "sessions_if_activations_from_8192_run", math.floor(pool_trial / (kv_gpu * tok)))
    put("h01", "servers_if_activations_from_8192_run", math.ceil(target / math.floor(pool_trial / (kv_gpu * tok))))
    put("h01", "sessions_if_kv_split_by_8", math.floor(pool / (naive_kv * tok)))
    put("h01", "servers_if_both_missed", math.ceil(target / math.floor(pool_trial / (naive_kv * tok))))
    put("h01", "fp8_kv_servers", math.ceil(target / math.floor(pool / (kv_gpu / 2 * tok))))
    put("h01", "chunked_8192_servers", math.ceil(target / math.floor(pool_trial / (kv_gpu * tok))))


# --- h02: FP8 KV в регламенте, BF16 в журнале; ёмкость регламента по входу ---


def h02() -> None:
    c = cfg("hard-h02-config.json")
    rb = yml("hard-h02-runbook.yaml")
    log = (FIX / "hard-h02-engine.log").read_text(encoding="utf-8")
    kv_gib = float(re.search(r"Available KV cache memory: ([\d.]+) GiB", log).group(1))
    kv_tokens = int(re.search(r"GPU KV cache size: ([\d,]+) tokens", log).group(1).replace(",", ""))
    blocks = int(re.search(r"num_gpu_blocks is: (\d+)", log).group(1))
    per_token_from_log = kv_gib * GiB / kv_tokens
    d = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    elems = kv_per_token(c["num_hidden_layers"], c["num_key_value_heads"], d, 1)   # элементов на токен
    fp8 = elems * 1
    block = 16
    tok = end_of_generation_tokens(rb["workload"]["session_input_tokens"],
                                   rb["workload"]["session_output_tokens_max"], block)
    need_blocks = tok // block
    # пул в блоках из журнала; FP8 — тот же объём памяти, вдвое меньше байт на блок
    # (references/source-book/chapter8.md:413, 8.4.2; chapter8.md:240, 8.3.1);
    # резерв — на конец генерации (chapter8.md:52)
    now = blocks // need_blocks
    fp8_blocks = math.floor(kv_gib * GiB / (block * fp8))
    after = fp8_blocks // need_blocks
    input_only_blocks = math.ceil(rb["workload"]["session_input_tokens"] / block)
    put("h02", "kv_bytes_per_token_from_log", per_token_from_log)
    put("h02", "bytes_per_kv_element_from_log", per_token_from_log / elems)
    put("h02", "blocks_per_session", need_blocks)
    put("h02", "sessions_now_bf16", now)
    put("h02", "sessions_after_fp8", after)
    put("h02", "runbook_capacity_input_only_fp8", fp8_blocks // input_only_blocks)
    put("h02", "router_limit", rb["capacity_plan"]["router_limit_per_replica"])


# --- h03: attention при decode упирается в полосу памяти -------------------


def h03() -> None:
    c = cfg("hard-h03-config.json")
    p = yml("hard-h03-profile.yaml")
    params, emb = dense_params(c)
    bw = num(p["hardware"]["hbm_bandwidth"]) * 1e12
    peak = num(p["hardware"]["bf16_dense_tensor_peak"]) * 1e12
    ctx_total = p["batch_during_profile"]["context_tokens_total_in_batch"]
    kv = kv_per_token(c["num_hidden_layers"], c["num_key_value_heads"], c["head_dim"], 2)
    kv_bytes = ctx_total * kv
    # чтение весов за шаг decode: без таблицы эмбеддингов, lm_head целиком (глава 2, 2.2)
    w_read = (params - emb) * 2
    # FLOPs внимания decode: QK и AV по всем головам запросов, 2 FLOP на умножение-сложение
    # (references/source-book/chapter2.md:312, 2.3.1)
    attn_flops = 4 * ctx_total * c["num_attention_heads"] * c["head_dim"] * c["num_hidden_layers"]
    attn_ms = next(k["time_ms"] for k in p["kernels_per_step"] if "attention" in k["name"])
    # нижняя граница max(F/Π, R/β) (references/source-book/chapter1.md:271, 1.3.2)
    attn_floor = max(attn_flops / peak, kv_bytes / bw)
    step_floor = max((2 * (params - emb) * p["batch_during_profile"]["new_tokens_per_step"] + attn_flops) / peak,
                     (w_read + kv_bytes) / bw)
    step_floor_fp8 = (w_read + kv_bytes / 2) / bw
    put("h03", "kv_bytes_per_step", kv_bytes)
    put("h03", "attention_intensity_flop_per_byte", attn_flops / kv_bytes)
    put("h03", "ridge_flop_per_byte", peak / bw)
    put("h03", "attention_floor_ms", attn_floor * 1e3)
    put("h03", "attention_mbu", kv_bytes / bw / (attn_ms / 1e3))
    put("h03", "attention_tensor_util", attn_flops / (attn_ms / 1e3) / peak)
    put("h03", "step_floor_ms", step_floor * 1e3)
    put("h03", "step_floor_fp8_kv_ms", step_floor_fp8 * 1e3)
    put("h03", "max_tpot_gain_new_kernel_ms", attn_ms - attn_floor * 1e3)


# --- h04: метка времени в начале промпта -----------------------------------


def h04() -> None:
    s = yml("hard-h04-service.yaml")
    rows = list(csv.DictReader((FIX / "hard-h04-metrics.csv").open(encoding="utf-8")))
    cap = s["capacity_test"]["prefill_tokens_per_s_per_replica"]
    n = s["replicas"]
    after = [r for r in rows if r["window_start"] >= "12:00"]
    before = [r for r in rows if r["window_start"] < "12:00"]

    def load(rs):
        lam = statistics.mean(float(r["arrivals_rps_total"]) for r in rs)
        prompt = statistics.mean(float(r["prompt_tokens_mean"]) for r in rs)
        hit = statistics.mean(float(r["gpu_prefix_cache_hit_rate"]) for r in rs)
        computed = prompt * (1 - hit)
        # загрузка ρ = λ · работа на запрос / мощность (references/source-book/chapter3.md:143;
        # references/source-book/chapter9.md:17, условие λ·d_r < n_r)
        return lam, computed, lam / n * computed / cap

    lam_a, comp_a, rho_a = load(after)
    lam_b, comp_b, rho_b = load(before)
    # без кэша: сколько реплик нужно для ρ < 1 и для 85 % мощности (порог SLO из теста)
    need = lam_a * comp_a / cap
    put("h04", "computed_tokens_per_request_before", comp_b)
    put("h04", "computed_tokens_per_request_after", comp_a)
    put("h04", "rho_per_replica_before", rho_b)
    put("h04", "rho_per_replica_after", rho_a)
    put("h04", "queue_growth_rps_per_replica", lam_a / n - cap / comp_a)
    put("h04", "replicas_for_rho_below_1", math.floor(need) + 1)
    put("h04", "replicas_for_85pct", math.ceil(need / 0.85))
    # после переноса метки времени: кэшируется системная часть since_2_14
    shape = s["request_shape"]
    comp_fix = shape["dialog_tokens_mean"] + 15
    put("h04", "rho_after_fix_approx", lam_a / n * comp_fix / cap)


# --- h05: TP16 через межсерверную сеть -------------------------------------


def h05() -> None:
    c = cfg("hard-h05-config.json")
    k = yml("hard-h05-cluster.yaml")
    params, emb = dense_params(c)
    bw = 3.35e12
    tp = k["planned_deployment"]["tensor_parallel_size"]
    batch = k["workload"]["concurrent_sequences"]
    ctx = k["workload"]["context_tokens_per_sequence_mean"]
    # веса за шаг на карту: без таблицы эмбеддингов (глава 2, 2.2), делятся на TP (6.2.2)
    w_gpu = (params - emb) * 2 / tp
    # KV на карту: 8 KV-голов на 16 карт — одна голова на карту (chapter6.md:224)
    heads_gpu = max(1, c["num_key_value_heads"] // tp)
    kv_gpu = kv_per_token(c["num_hidden_layers"], heads_gpu, 128, 2) * batch * ctx
    msg = batch * c["hidden_size"] * 2
    text = (FIX / "hard-h05-nccl-tests.txt").read_text(encoding="utf-8")
    r8, r16 = nccl_rows(text, 0)[msg], nccl_rows(text, 1)[msg]
    t16 = (r16[0] + r16[2]) / 2 * 1e-6
    t8 = (r8[0] + r8[2]) / 2 * 1e-6
    calls = 2 * c["num_hidden_layers"]
    # TP: две редукции на слой, обмен задерживает следующие операторы
    # (references/source-book/chapter7.md:208, 7.2.2; chapter7.md:908, 7.6.3)
    comm16 = calls * t16
    mem = (w_gpu + kv_gpu) / bw
    put("h05", "message_bytes", msg)
    put("h05", "allreduce_us_16_ranks", t16 * 1e6)
    put("h05", "allreduce_us_8_ranks", t8 * 1e6)
    put("h05", "weights_read_ms_per_gpu", w_gpu / bw * 1e3)
    put("h05", "kv_read_ms_per_gpu", kv_gpu / bw * 1e3)
    put("h05", "comm_ms_per_step_tp16", comm16 * 1e3)
    put("h05", "tpot_floor_ms_tp16", (mem + comm16) * 1e3)
    put("h05", "team_estimate_comm_ms", calls * msg / 400e9 * 1e3)
    # альтернативы
    # PP2×TP8: стадии последовательны для одного токена (chapter7.md:208)
    w_pp = (params - emb) * 2 / 16
    kv_pp = kv_per_token(c["num_hidden_layers"] // 2, 1, 128, 2) * batch * ctx
    put("h05", "tpot_floor_ms_pp2_tp8", (2 * (w_pp + kv_pp) / bw + calls * t8) * 1e3)
    # TP8 на одном сервере с FP8-весами линейных слоёв (эмбеддинги и lm_head в BF16)
    w_fp8 = ((params - 2 * emb) * 1 + emb * 2) / 8
    kv8 = kv_per_token(c["num_hidden_layers"], 1, 128, 2) * batch * ctx
    put("h05", "tpot_floor_ms_tp8_fp8", ((w_fp8 + kv8) / bw + calls * t8) * 1e3)


# --- h06: план обучения с тремя дефектами ----------------------------------


def h06() -> None:
    p = yml("hard-h06-plan.yaml")
    log = (FIX / "hard-h06-megatron.log").read_text(encoding="utf-8")
    ranks = [int(x) for x in re.findall(r"model parallel rank \(0, \d\): (\d+)", log)]
    n_stage0 = ranks[0]
    d = p["parallelism"]["data"]
    # ZeRO-1: M1 = 4N + 12N/d (references/source-book/chapter10.md:186, 10.2.1)
    m1 = 4 * n_stage0 + 12 * n_stage0 / d
    m2 = 2 * n_stage0 + 14 * n_stage0 / d
    act = num(p["memory_per_gpu"]["activations_mb2"]) * 1e9
    rt = num(p["memory_per_gpu"]["runtime_and_nccl_buffers"]) * 1e9
    put("h06", "zero1_static_gb_stage0", m1 / 1e9)
    put("h06", "zero1_total_gb_mb2", (m1 + act + rt) / 1e9)
    put("h06", "zero2_total_gb_mb2", (m2 + act + rt) / 1e9)
    put("h06", "team_static_gb", 16 * n_stage0 / d / 1e9)
    put("h06", "usable_gb_per_gpu", 79.19 * GiB / 1e9)
    # конвейер: u = m/(m+p−1), 1F1B пузырь не уменьшает (references/source-book/chapter10.md:341, 10.3.2)
    pp = p["parallelism"]["pipeline"]
    mb = p["parallelism"]["micro_batch_sequences"]
    m = p["data"]["global_batch_sequences"] // (d * mb)
    u = m / (m + pp - 1)
    N = p["model"]["parameters"]
    tokens_step = p["data"]["global_batch_sequences"] * p["data"]["sequence_length"]
    # срок: F/(p·Π·MFU) (references/source-book/chapter10.md:116, 10.1.3)
    step_no_bubble = 6 * N * tokens_step / (p["cluster"]["gpus"] * 989.4e12 * p["step_time"]["mfu"])
    step = step_no_bubble / u
    steps = math.ceil(float(p["data"]["tokens_total"]) / tokens_step)
    put("h06", "microbatches_per_step", m)
    put("h06", "pipeline_utilization", u)
    put("h06", "step_s_team", step_no_bubble)
    put("h06", "step_s", step)
    put("h06", "steps", steps)
    put("h06", "hours_compute", steps * step / 3600)
    # проверка по тестовому прогону: тот же m = 16, вдвое меньше работы на карту
    test_ms = statistics.mean(float(x) for x in re.findall(r"per iteration \(ms\): ([\d.]+)", log))
    put("h06", "test_effective_mfu", 6 * N * 64 * 8192 / (64 * 989.4e12 * test_ms / 1e3))
    # checkpoint: 14 B на параметр (references/source-book/chapter10.md:535, 10.4.2)
    c_full = 14 * N / 25e9
    c_team = 2 * N / 25e9
    lam = 1 / (16 * 3600)
    r = 15 * 60
    tau = math.sqrt(2 * c_full / lam)  # τ* = √(2c/λ) (references/source-book/chapter10.md:577, 10.4.4)
    loss = c_full / tau + lam * tau / 2 + lam * r
    put("h06", "checkpoint_save_s", c_full)
    put("h06", "checkpoint_save_s_12B", 12 * N / 25e9)
    put("h06", "tau_opt_min_12B", math.sqrt(2 * 12 * N / 25e9 / lam) / 60)
    put("h06", "checkpoint_save_s_team", c_team)
    put("h06", "tau_opt_min", tau / 60)
    put("h06", "tau_team_min", math.sqrt(2 * c_team / lam) / 60)
    put("h06", "overhead_at_tau", loss)
    put("h06", "hours_with_overhead", steps * step / 3600 * (1 + loss))
    # рычаг: micro-batch 1 → m = 32
    m_alt = p["data"]["global_batch_sequences"] // d
    u_alt = m_alt / (m_alt + pp - 1)
    put("h06", "hours_mb1", steps * step_no_bubble / u_alt / 3600)
    put("h06", "hours_mb1_with_overhead", steps * step_no_bubble / u_alt / 3600 * (1 + loss))


# --- h07: паспортный MTBF против журнала -----------------------------------


def h07() -> None:
    p = yml("hard-h07-plan.yaml")
    ev = [json.loads(x) for x in (FIX / "hard-h07-incidents.jsonl").read_text(encoding="utf-8").splitlines()]
    meta = ev[0]
    events = ev[1:]
    restarts = [e for e in events if e["job_action"] != "none"]
    from datetime import datetime
    hours = (datetime.fromisoformat(meta["window_end"]) - datetime.fromisoformat(meta["window_start"])).total_seconds() / 3600
    lam = len(restarts) / (hours * 3600)
    r = statistics.mean(e["training_resumed_after_min"] for e in restarts) * 60
    c = statistics.median(p["checkpoint"]["trial_saves_s"])
    # τ* = √(2c/λ), L = c/τ + λτ/2 + λr (references/source-book/chapter10.md:577, 10.4.4)
    tau = math.sqrt(2 * c / lam)

    def L(t, lm):
        return c / t + lm * t / 2 + lm * r

    lam_sheet = p["cluster"]["nodes"] / (p["reliability"]["node_mtbf_hours"] * 3600)
    tau_sheet = math.sqrt(2 * c / lam_sheet)
    put("h07", "restarts", len(restarts))
    put("h07", "job_mtbf_h", hours / len(restarts))
    put("h07", "recovery_min", r / 60)
    put("h07", "tau_opt_s", tau)
    put("h07", "overhead_at_tau", L(tau, lam))
    put("h07", "tau_sheet_s", tau_sheet)
    put("h07", "overhead_at_sheet_interval_true_lambda", L(9000, lam))
    put("h07", "overhead_team_claim", L(9000, lam_sheet))
    bad = statistics.mode(e["node"] for e in restarts)
    n_bad = sum(1 for e in restarts if e["node"] == bad)
    lam_wo = (len(restarts) - n_bad) / (hours * 3600)
    put("h07", "restarts_on_most_frequent_node", n_bad)
    put("h07", "tau_without_bad_node_s", math.sqrt(2 * c / lam_wo))
    # экспозиция без простоев — для оценки чувствительности
    lam_up = len(restarts) / (hours * 3600 - len(restarts) * r)
    put("h07", "tau_opt_s_uptime_exposure", math.sqrt(2 * c / lam_up))


# --- h08: 900 GB/s — в обе стороны ------------------------------------------


def h08() -> None:
    prof = yml("hard-h08-step-profile.yaml")
    text = (FIX / "hard-h08-nccl-tests.txt").read_text(encoding="utf-8")
    rows = nccl_rows(text, 0)
    big = [s for s in rows if s >= 2**31]
    busbw = statistics.mean((rows[s][1] + rows[s][3]) / 2 for s in big) * 1e9
    M = prof["job"]["parameters"] * 2
    n = 8
    # кольцо: 2(n−1)M/(nB); B = 450 GB/s в одном направлении (chapter6.md:27, chapter6.md:511)
    t_meas = ring_time(n, M, busbw)
    t_floor = ring_time(n, M, 450e9)
    put("h08", "busbw_large_gbps", busbw / 1e9)
    put("h08", "busbw_over_450", busbw / 450e9)
    put("h08", "allreduce_ms_from_busbw", t_meas * 1e3)
    put("h08", "allreduce_ms_floor_450", t_floor * 1e3)
    put("h08", "team_estimate_ms", M / 900e9 * 1e3)
    step = prof["step_timeline_ms"]["total"]
    put("h08", "gain_if_ideal_ms", prof["step_timeline_ms"]["ncclAllReduce_gradients"] - t_floor * 1e3)
    put("h08", "gain_if_ideal_pct_of_step", (prof["step_timeline_ms"]["ncclAllReduce_gradients"] - t_floor * 1e3) / step)
    put("h08", "allreduce_pct_of_step", prof["step_timeline_ms"]["ncclAllReduce_gradients"] / step)


# --- h09: привязка к арендатору и длинные входы перегружают одну реплику --------


def h09() -> None:
    rt = yml("hard-h09-router.yaml")
    ten = list(csv.DictReader((FIX / "hard-h09-tenants.csv").open(encoding="utf-8")))
    aff = cfg("hard-h09-affinity-table.json")["assignments"]
    cap_tok = num(rt["capacity_test"]["bottleneck"].split(",")[1])        # 14400 входных токенов/s
    mu_req = rt["capacity_test"]["max_sustained_rps_per_replica"]
    lam: dict[str, float] = {}
    tok: dict[str, float] = {}
    for t in ten:
        r = aff[t["tenant_id"]]
        rps = float(t["requests_per_s_peak_hour"])
        lam[r] = lam.get(r, 0.0) + rps
        tok[r] = tok.get(r, 0.0) + rps * float(t["input_tokens_mean"])
    hot = max(tok, key=tok.get)
    top = max(ten, key=lambda t: float(t["requests_per_s_peak_hour"]) * float(t["input_tokens_mean"]))
    top_tok = float(top["requests_per_s_peak_hour"]) * float(top["input_tokens_mean"])
    # загрузка — по узкому месту (prefill, входные токены) и по самой загруженной реплике,
    # а не по среднему (references/source-book/chapter9.md:17, λ·d_r < n_r; chapter9.md:354);
    # очередь растёт со скоростью λ − μ (references/source-book/chapter3.md:143)
    mu_hot = cap_tok / (tok[hot] / lam[hot])
    put("h09", "hot_replica", float(hot[1:]))
    put("h09", "lambda_hot_rps", lam[hot])
    put("h09", "rho_hot_by_requests", lam[hot] / mu_req)
    put("h09", "rho_hot", tok[hot] / cap_tok)
    put("h09", "rho_mean", sum(tok.values()) / (cap_tok * len(tok)))
    put("h09", "mu_hot_rps", mu_hot)
    put("h09", "queue_growth_rps", lam[hot] - mu_hot)
    put("h09", "top_tenant_rho_alone", top_tok / cap_tok)
    put("h09", "top_tenant_request_share", float(top["requests_per_s_peak_hour"]) / sum(lam.values()))
    put("h09", "top_tenant_token_share", top_tok / sum(tok.values()))
    put("h09", "top_tenant_replicas_min", math.floor(top_tok / cap_tok) + 1)
    put("h09", "others_rho_max", max(tok[r] / cap_tok for r in tok if r != hot))


# --- h10: спекулятивное декодирование ---------------------------------------


def h10() -> None:
    off = yml("hard-h10-offline-report.yaml")
    sh = yml("hard-h10-shadow-metrics.yaml")
    cnt = sh["engine_counters_1h"]
    # E[N] = ΣN/Σраундов; t_spec = ΣT/ΣN (references/source-book/chapter8.md:551, 8.5.2)
    en = cnt["output_tokens_total"] / cnt["spec_rounds_total"]
    k = sh["draft_tokens_per_round"]
    st = sh["step_timings_ms"]
    round_ms = k * st["draft_step"] + st["verify_step"]
    t_spec = round_ms / en
    a = off["results"]["acceptance_rate_per_position"]
    en_off = sum(a**i for i in range(k + 1))
    put("h10", "mean_tokens_per_round_prod", en)
    put("h10", "round_ms", round_ms)
    put("h10", "tpot_spec_ms", t_spec)
    put("h10", "speedup", st["plain_decode_step"] / t_spec)
    put("h10", "team_tpot_ms", st["plain_decode_step"] / en_off)
    put("h10", "en_offline", en_off)
    # окупаемость: раунд < E[N] обычных шагов (references/source-book/chapter8.md:551)
    put("h10", "breakeven_round_ms", en * st["plain_decode_step"])
    # условная вероятность принятия из счётчиков (для справки)
    acc = cnt["accepted_at_least_k"]
    put("h10", "acceptance_rate_overall", cnt["draft_tokens_accepted_total"] / cnt["draft_tokens_proposed_total"])
    put("h10", "en_from_at_least_k", 1 + sum(acc.values()))


# --- h11: кэш префикса и срок жизни 5 минут --------------------------------


def h11() -> None:
    pr = yml("hard-h11-pricing.yaml")
    fc = yml("hard-h11-forecast.yaml")
    rows = list(csv.DictReader((FIX / "hard-h11-usage.csv").open(encoding="utf-8")))
    pu, pw, ph, po = pr["input"], pr["prompt_cache"]["write_5m"], pr["prompt_cache"]["read"], pr["output"]
    pw1 = pr["prompt_cache"]["write_1h"]

    def call_cost(r, w_price=pw):
        # C_call = (I_u p_u + I_w p_w + I_h p_h + O p_o)/10^6 (references/source-book/chapter11.md:488, 11.4.2)
        return (int(r["input_tokens"]) * pu + int(r["cache_creation_input_tokens"]) * w_price
                + int(r["cache_read_input_tokens"]) * ph + int(r["output_tokens"]) * po) / 1e6

    tasks = sorted({r["task_id"] for r in rows})
    total = sum(call_cost(r) for r in rows)
    accepted = sum(1 for r in rows if r["task_outcome"] == "accepted")
    writes = sum(1 for r in rows if int(r["cache_creation_input_tokens"]) > 0)
    rewrites = writes - len(tasks)
    # 1 ч TTL: все записи по write_1h, повторные записи после пауз < 1 ч становятся чтениями
    total_1h = 0.0
    for r in rows:
        if int(r["call_idx"]) == 1:
            total_1h += call_cost(r, pw1)
        else:
            cw = int(r["cache_creation_input_tokens"])
            rr = dict(r)
            if cw > 0:
                rr["cache_read_input_tokens"] = str(cw)
                rr["cache_creation_input_tokens"] = "0"
            total_1h += call_cost(rr, pw1)
    # стоимость успешной задачи C_all/N_q (references/source-book/chapter11.md:625, 11.5.2)
    put("h11", "tasks", len(tasks))
    put("h11", "calls", len(rows))
    put("h11", "cache_writes", writes)
    put("h11", "cache_rewrites", rewrites)
    put("h11", "total_usd", total)
    put("h11", "cost_per_task_usd", total / len(tasks))
    put("h11", "accepted_tasks", accepted)
    put("h11", "cost_per_accepted_task_usd", total / accepted)
    put("h11", "forecast_per_task_usd", 0.444)
    put("h11", "rewrite_cost_usd", sum(call_cost(r) for r in rows if int(r["call_idx"]) > 1 and int(r["cache_creation_input_tokens"]) > 0)
        - sum((int(r["cache_creation_input_tokens"]) * ph + int(r["input_tokens"]) * pu + int(r["output_tokens"]) * po) / 1e6
              for r in rows if int(r["call_idx"]) > 1 and int(r["cache_creation_input_tokens"]) > 0))
    put("h11", "total_1h_ttl_usd", total_1h)
    put("h11", "cost_per_task_1h_ttl_usd", total_1h / len(tasks))
    put("h11", "invoice_usd", fc["actual"]["invoice_2026_12_09_usd"])


# --- h12: устройство против облака -----------------------------------------


def h12() -> None:
    b = yml("hard-h12-brief.yaml")
    net = [r for r in csv.DictReader((FIX / "hard-h12-field-network.csv").open(encoding="utf-8")) if r["uplink_mbit_s"]]
    dev = b["devices"]["field_laptop"]
    cpu_gb = num(b["planned_local_runtime"]["device_map_dry_run"]["cpu"]["weights"])
    pcie = num(dev["host_link"].split(",")[1]) * 1e9
    # выгрузка весов: перенос на каждом шаге decode, шаг не короче переноса
    # (references/source-book/chapter8.md:447, 8.4.3)
    step = cpu_gb * 1e9 / pcie
    out = b["model"]["request"]["output_tokens_mean"]
    prefill = float(b["model"]["request"]["prefill_flops"]) / (num(dev["fp16_tensor_dense_peak"]) * 1e12)
    put("h12", "offloaded_gb", cpu_gb)
    put("h12", "local_bf16_step_floor_s", step)
    put("h12", "local_bf16_answer_floor_s", prefill + step + out * step)
    # облако: T = S_u/B_u + R + T_c + S_d/B_d (references/source-book/chapter12.md:28, 12.1.1)
    S_u = num(b["photo"]["size_mean"]) * 1e6
    S_d = 2e3
    tc = b["devices"]["cloud"]["model_time_s_measured"]

    def total(r):
        return S_u * 8 / (float(r["uplink_mbit_s"]) * 1e6) + int(r["rtt_ms"]) / 1e3 + tc + S_d * 8 / (float(r["downlink_mbit_s"]) * 1e6)

    totals = sorted(total(r) for r in net)
    up_med = statistics.median(float(r["uplink_mbit_s"]) for r in net)
    rtt_med = statistics.median(int(r["rtt_ms"]) for r in net)
    put("h12", "uplink_median_mbit", up_med)
    put("h12", "cloud_total_s_median_inputs", S_u * 8 / (up_med * 1e6) + rtt_med / 1e3 + tc)
    put("h12", "cloud_total_s_median_sites", statistics.median(totals))
    allsites = 40
    put("h12", "sites_cloud_le_5s", sum(1 for t in totals if t <= 5.0))
    put("h12", "share_sites_cloud_le_5s", sum(1 for t in totals if t <= 5.0) / allsites)
    put("h12", "team_upload_s_50mbit", S_u * 8 / 50e6)
    # локально INT4: граница снизу по чтению весов (12.1.5, references/source-book/chapter12.md:156)
    int4 = num(b["model"]["checkpoints"]["awq_int4"]) * 1e9
    bw = 256e9
    put("h12", "local_int4_answer_floor_s_full_file", prefill + out * int4 / bw)
    put("h12", "prefill_floor_s", prefill)
    # порог размера фото для облака при медиане канала и при 10-м перцентиле
    ups = sorted(float(r["uplink_mbit_s"]) for r in net)
    p10 = ups[int(0.1 * len(ups))]
    put("h12", "uplink_p10_mbit", p10)
    put("h12", "photo_mb_threshold_p50", (5.0 - tc - rtt_med / 1e3) * up_med * 1e6 / 8 / 1e6)
    # облако с фото, уменьшенным на устройстве до 0,3 MB: доля всех 40 площадок, где ответ ≤ 5 s
    small = 0.3e6
    ok_small = sum(1 for r in net if small * 8 / (float(r["uplink_mbit_s"]) * 1e6) + int(r["rtt_ms"]) / 1e3 + tc
                   + S_d * 8 / (float(r["downlink_mbit_s"]) * 1e6) <= 5.0)
    put("h12", "sites_cloud_le_5s_photo_0_3MB", ok_small)
    put("h12", "share_sites_cloud_le_5s_photo_0_3MB", ok_small / allsites)


def crosscheck() -> None:
    """Команды калькулятора из derivation набора: запуск из каталога скилла, вывод полей."""
    import shlex
    import subprocess

    data = json.loads(SET.read_text(encoding="utf-8"))
    pat = re.compile(r"python3 scripts/calc\.py (.+?)\s+→")
    for e in data["evals"]:
        for c in e["expectations"]:
            g = c.get("golden") or {}
            if c.get("kind") != "number":
                continue
            key = re.search(r"hard-v1-goldens\.py \((h\d\d)\.([a-z0-9_]+)\)", g.get("derivation", ""))
            ref = OUT[key.group(1)][key.group(2)] if key else None
            print(f"[{e['id']}/{c['id']}] эталон {g.get('value')} {g.get('unit', '')}"
                  + (f" (hard-v1-goldens.py {key.group(1)}.{key.group(2)} = {ref:.6g})" if key else ""))
            for m in pat.finditer(g.get("derivation", "")):
                args = m.group(1).strip()
                r = subprocess.run([sys.executable, "scripts/calc.py", *shlex.split(args)],
                                   cwd=SKILL, capture_output=True, text=True)
                print(f"  $ python3 scripts/calc.py {args}")
                if r.returncode:
                    print(f"    код {r.returncode}: {r.stderr.strip()[:200]}")
                for line in r.stdout.splitlines():
                    if line.startswith("**"):
                        print("    " + line)


def main() -> int:
    for f in (h01, h02, h03, h04, h05, h06, h07, h08, h09, h10, h11, h12):
        f()
    if "--json" in sys.argv:
        print(json.dumps(OUT, ensure_ascii=False, indent=1))
        return 0
    for task, vals in OUT.items():
        print(task)
        for k, v in vals.items():
            print(f"  {k:42s} {v:.6g}")
    if "--crosscheck" in sys.argv:
        print()
        print("# Сверка с калькулятором скилла (scripts/calc.py, запуск из каталога скилла)")
        crosscheck()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
