#!/usr/bin/env python3
"""Эталоны числовых критериев benchmark-domain-draft (designing-ai-infra).

Эталоны считаются независимо от калькулятора скилла: scripts/calc.py и
infra_calc не импортируются, формулы книги записаны здесь заново. Входы —
числа из запросов набора (они продублированы константами у каждой задачи)
и config.json из evals/fixtures/domain-h02-config.json. У каждой формулы —
строка книги. Только стандартная библиотека; пути — от каталога скрипта.

Запуск (из любого каталога):

    python3 plugins/designing-ai-infra/evals/domain-goldens.py           # эталоны
    python3 plugins/designing-ai-infra/evals/domain-goldens.py --json    # то же в JSON
    python3 plugins/designing-ai-infra/evals/domain-goldens.py --crosscheck

--crosscheck дополнительно сверяет каждый golden.value набора с выводом
этого скрипта (ключ задачи берётся из derivation, вид
«domain-goldens.py (hNN.ключ)») и запускает отдельным процессом каждую
команду калькулятора скилла, процитированную в derivation
(«python3 scripts/calc.py … →»), печатая её вывод рядом с эталоном.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

EVALS = Path(__file__).resolve().parent
FIX = EVALS / "fixtures"
SET = EVALS / "benchmark-domain-draft.json"
SKILL = EVALS.parent / "skills/designing-ai-infra"
KiB, MiB, GiB = 2**10, 2**20, 2**30
OUT: dict[str, dict[str, float]] = {}


def put(task: str, key: str, value: float) -> None:
    OUT.setdefault(task, {})[key] = value


def cfg(name: str) -> dict:
    return json.loads((FIX / name).read_text(encoding="utf-8"))


# --- общие формулы -----------------------------------------------------------


def ring_allreduce(n: int, msg: float, bw: float, alpha: float = 0.0) -> float:
    """Кольцо: 2(n−1)α + 2(n−1)M/(nB), B — в одном направлении
    (references/source-book/chapter7.md:128, раунды и объём на участника)."""
    return 2 * (n - 1) * alpha + 2 * (n - 1) * msg / (n * bw)


def layer_matmul_params(c: dict) -> int:
    """Матрицы слоёв без эмбеддингов, выходного слоя и нормализаций
    (references/source-book/chapter2.md:45, правило одной матрицы)."""
    h, L = c["hidden_size"], c["num_hidden_layers"]
    H, K, d = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    attn = h * H * d + 2 * h * K * d + H * d * h
    mlp = 3 * h * c["intermediate_size"]
    return L * (attn + mlp)


def prefill_flops(c: dict, n: int) -> float:
    """Только матричные умножения слоёв: 2·W·n + причинное внимание
    4·L·H·d·n(n+1)/2 (QKᵀ и PV, references/source-book/chapter8.md:195)."""
    L, H, d = c["num_hidden_layers"], c["num_attention_heads"], c["head_dim"]
    return 2 * layer_matmul_params(c) * n + 4 * L * H * d * n * (n + 1) / 2


def kv_per_token(c: dict, b: int = 2) -> int:
    """2 (K и V) × слои × KV-головы × размерность × байты
    (references/source-book/chapter8.md:52)."""
    return 2 * c["num_hidden_layers"] * c["num_key_value_heads"] * c["head_dim"] * b


# --- memory ------------------------------------------------------------------


def h01() -> None:
    """SSD как уровень KV: ресурс записи (references/source-book/chapter9.md:605),
    ёмкость C ≥ rT (references/source-book/chapter9.md:541)."""
    kv_tok = 256 * KiB            # Qwen3-32B BF16: 2 × 64 × 8 × 128 × 2 B
    tokens_s = 9000               # новых токенов prefill в секунду на карту
    disk = 7.68e12                # B, один диск на карту
    dwpd = 1.0                    # полных перезаписей в сутки на весь срок
    r = tokens_s * kv_tok         # скорость создания KV, B/s
    allowed = dwpd * disk / 86400  # допустимая средняя скорость записи, B/s
    put("h01", "kv_rate_gb_s", r / 1e9)
    put("h01", "allowed_write_mb_s", allowed / 1e6)
    put("h01", "write_share_pct", 100 * allowed / r)
    put("h01", "excess_factor", r / allowed)
    put("h01", "days_to_wear_out_if_all", 5 * 365 / (r / allowed))
    put("h01", "retention_minutes_if_all", disk / r / 60)


def h02() -> None:
    """Допуск в кэш по выгоде на MiB: V = p(T_r − T_f) − T_m
    (references/source-book/chapter8.md:371, :385, :387)."""
    c = cfg("domain-h02-config.json")
    peak, eff, link, p = 989.4e12, 0.55, 64e9, 0.4
    res = {}
    for name, n in (("A", 16384), ("B", 4096)):
        t_r = prefill_flops(c, n) / (peak * eff)
        size = n * kv_per_token(c)
        t_f = size / link
        t_m = t_f                   # обслуживание = одна передача (условие запроса)
        v = p * (t_r - t_f) - t_m
        res[name] = (t_r, t_f, v, size)
        put("h02", f"recompute_{name}_s", t_r)
        put("h02", f"fetch_{name}_ms", t_f * 1e3)
        put("h02", f"value_{name}_ms", v * 1e3)
        put("h02", f"value_per_mib_{name}_ms", v * 1e3 / (size / MiB))
    put("h02", "value_four_B_ms", 4 * res["B"][2] * 1e3)
    t_r, t_f, _, _ = res["A"]
    put("h02", "threshold_A_pct", 100 * t_f / (t_r - t_f))
    put("h02", "prefill_flops_A", prefill_flops(c, 16384))
    put("h02", "recompute_ratio_A_over_B", res["A"][0] / res["B"][0])


def h03() -> None:
    """Пул памяти: B_usable = min(B_path, uq/L) (references/source-book/chapter6.md:856)."""
    path, rtt, q, u, borrowed = 50e9, 9e-6, 256, 128, 30e9
    window = u * q / rtt
    put("h03", "window_bw_gb_s", window / 1e9)
    put("h03", "full_read_s_at_window", borrowed / min(path, window))
    put("h03", "full_read_s_at_path", borrowed / path)
    put("h03", "min_outstanding", math.ceil(path * rtt / q))


def h04() -> None:
    """Выгрузка весов: байты за цикл (references/source-book/chapter8.md:459, :473),
    буферы предвыборки (references/source-book/chapter8.md:451),
    сжатие перед переносом R_dec > B/(1 − r) (references/source-book/chapter8.md:475)."""
    ffn = 3 * 5120 * 17408 * 2           # B, FFN одного слоя Qwen3-14B в BF16
    layers_off = 40 // 4
    off = layers_off * ffn
    link = 64e9
    put("h04", "ffn_layer_mib", ffn / MiB)
    put("h04", "offloaded_mib", off / MiB)
    put("h04", "copy_per_step_ms", off / link * 1e3)
    kv_req = 16384 * 2 * 40 * 8 * 128 * 2  # B, полный запрос 16K
    for bufs in (1, 2):
        net = off - bufs * ffn
        put("h04", f"net_freed_mib_{bufs}buf", net / MiB)
        put("h04", f"extra_requests_{bufs}buf", net // kv_req)
    r, dec = 0.25, 40e9
    put("h04", "compressed_path_ms", (r * off / link + off / dec) * 1e3)
    put("h04", "decompressor_threshold_gb_s", link / (1 - r) / 1e9)
    put("h04", "copy_per_step_c2c_ms", off / 450e9 * 1e3)


# --- parallel ----------------------------------------------------------------


def h06() -> None:
    """Окупаемость реплик: N_min = ⌊T_copy/Δt⌋ + 1
    (references/source-book/chapter9.md:434, :441)."""
    expert = 3 * 4096 * 1536 * 2            # B, 36 MiB
    n_rep, launch = 6, 5e-6
    dt = (0.71 - 0.46) * 1e-3               # экономия на пакет, s
    vol = n_rep * expert
    t_nv = vol / 450e9 + n_rep * launch
    t_net = vol / 50e9 + n_rep * launch
    put("h06", "copy_nvlink_ms", t_nv * 1e3)
    put("h06", "copy_net_ms", t_net * 1e3)
    put("h06", "payback_batch_nvlink", math.floor(t_nv / dt) + 1)
    put("h06", "payback_batch_net", math.floor(t_net / dt) + 1)
    put("h06", "net_gain_16_batches_net_ms", (16 * dt - t_net) * 1e3)
    put("h06", "replica_all_layers_mib", 94 * expert / MiB)


def h07() -> None:
    """Dispatch/combine по матрице трафика: max(отправка, приём, сечение)
    (references/source-book/chapter9.md:401, :408), combine — транспонированная
    матрица (references/source-book/chapter7.md:265)."""
    hidden, nic, eff = 7168, 50e9, 494.7e12
    groups = [7168, 3072, 3072, 3072]        # назначений на группу экспертов
    sources, per_source = 4, 4096
    flop_assign = 6 * hidden * 2048

    def exchange(d_bytes: int) -> float:
        recv = max(groups) * d_bytes / nic
        send = per_source * d_bytes / nic
        return max(recv, send)

    comp = max(groups) * flop_assign / eff
    bf16 = exchange(2 * hidden)
    fp8 = exchange(hidden)
    put("h07", "dispatch_bf16_ms", bf16 * 1e3)
    put("h07", "compute_hot_ms", comp * 1e3)
    put("h07", "total_bf16_ms", (bf16 + comp + bf16) * 1e3)
    put("h07", "total_fp8_dispatch_ms", (fp8 + comp + bf16) * 1e3)
    # восемь групп при идеальном распределении: предел — отправка сервера A
    spread_recv = (sum(groups) / 8) * 2 * hidden / nic
    spread_send = per_source * 2 * hidden / nic
    spread_comp = (sum(groups) / 8) * flop_assign / eff
    put("h07", "total_8groups_ms",
        (max(spread_recv, spread_send) * 2 + spread_comp) * 1e3)
    assert sources * per_source == sum(groups)


def h08() -> None:
    """Причинные пары при непрерывном разбиении CP (references/source-book/chapter6.md:288)."""
    S, p = 262144, 4
    n = S // p
    pairs = [n * (k * n) + n * (n + 1) / 2 for k in range(p)]
    total = S * (S + 1) / 2
    put("h08", "last_card_share_pct", 100 * pairs[-1] / total)
    put("h08", "max_over_min", pairs[-1] / pairs[0])
    # зигзаг: 2p блоков, карта i получает блоки i и 2p−1−i
    m = S // (2 * p)
    zz = []
    for i in range(p):
        z = 0.0
        for blk in (i, 2 * p - 1 - i):
            z += m * (blk * m) + m * (m + 1) / 2
        zz.append(z)
    put("h08", "zigzag_max_share_pct", 100 * max(zz) / total)
    put("h08", "attn_speedup_zigzag", pairs[-1] / max(zz))


# --- serving -----------------------------------------------------------------


def largest_chunk(h: int, budget_ms: float, per_tok_ms: float, per_pair_ms: float) -> int:
    """Наибольший c: per_tok·c + per_pair·(c·h + c(c+1)/2) ≤ budget
    (references/source-book/chapter8.md:199, :216, :226)."""
    c = 0
    while per_tok_ms * (c + 1) + per_pair_ms * ((c + 1) * h + (c + 1) * (c + 2) / 2) <= budget_ms:
        c += 1
    return c


def h09() -> None:
    base, itl = 22.0, 60.0
    tok, pair = 0.030, 3e-6           # ms на новый токен и на пару внимания
    put("h09", "chunk_at_0", largest_chunk(0, itl - base, tok, pair))
    put("h09", "chunk_at_30720", largest_chunk(30720, itl - base, tok, pair))
    # проверка исходных наблюдений запроса: блок 2048 и 256 у конца 32K-промпта
    for c, h in ((2048, 30720), (256, 32512)):
        t = base + tok * c + pair * (c * h + c * (c + 1) / 2)
        put("h09", f"round_ms_c{c}_h{h}", t)


def h10() -> None:
    """Длина проверки: E(k) = Σ_j Π_{i≤j} a_i, выдача (1 + E(k))/t(k)
    (references/source-book/chapter8.md:612, упражнение 8-8 :618)."""
    a = [0.97, 0.93, 0.85, 0.70, 0.45]
    e, prod = [], 1.0
    for x in a:
        prod *= x
        e.append((e[-1] if e else 0.0) + prod)
    for name, t in (("prod", lambda k: 180 + 45 * k), ("audit", lambda k: 260 + 5 * k)):
        rate = {k: (1 + e[k - 1]) / t(k) for k in range(1, 6)}
        best = max(rate, key=rate.get)
        put("h10", f"best_k_{name}", best)
        put("h10", f"gain_best_vs_5_{name}_pct", 100 * (rate[best] / rate[5] - 1))
        put("h10", f"ratio_best_vs_5_{name}", rate[best] / rate[5])
        put("h10", f"gain_k4_vs_5_{name}_pct", 100 * (rate[4] / rate[5] - 1))


def best_pd(a100: int, h20: int, p_a: float, p_h: float, d_a: float, d_h: float) -> tuple[float, int, int]:
    """μ_PD = min(μ_P, μ_D) по целочисленным пулам (references/source-book/chapter9.md:154, :222)."""
    best = (0.0, 0, 0)
    for a in range(a100 + 1):
        for b in range(h20 + 1):
            mu_p = a / p_a + b / p_h
            mu_d = (a100 - a) / d_a + (h20 - b) / d_h
            best = max(best, (min(mu_p, mu_d), a, b))
    return best


def h11() -> None:
    base = (4 / 0.90, 4 / 0.90)
    put("h11", "current_req_s", min(base))
    mu, a, b = best_pd(4, 4, 0.25, 0.53, 1.80, 0.90)
    put("h11", "best_prefix_req_s", mu)
    put("h11", "best_prefix_a100_on_p", a)
    put("h11", "best_prefix_h20_on_p", b)
    put("h11", "prefix_naive_req_s", min(4 / 0.25, 4 / 0.90))
    mu2, a2, b2 = best_pd(4, 4, 0.90, 1.90, 1.80 / 8, 0.90 / 8)
    put("h11", "best_short_req_s", mu2)
    put("h11", "best_short_a100_on_p", a2)
    put("h11", "best_short_h20_on_p", b2)
    colo = 4 / (0.90 + 1.80 / 8) + 4 / (1.90 + 0.90 / 8)
    put("h11", "colocated_short_req_s", colo)
    put("h11", "pd_gain_short_pct", 100 * (mu2 / colo - 1))
    kv = 8192 * 144 * KiB
    put("h11", "link_gb_s_at_best_prefix", mu * kv / 1e9)


def h12() -> None:
    """R_good = ΣQ·D/T_obs, энергия на годный результат E/N_g
    (references/source-book/chapter8.md:645, :734)."""
    window = 30.0
    rows = {2: (60, 53, 51, 18.0e3), 4: (70, 62, 57, 20.4e3),
            8: (71, 62, 33, 21.0e3), 16: (72, 63, 18, 21.3e3)}
    for rate, (done, correct, ontime, joules) in rows.items():
        put("h12", f"completion_req_s_{rate}", done / window)
        put("h12", f"goodput_req_s_{rate}", ontime / window)
        put("h12", f"j_per_good_{rate}", joules / ontime)


# --- cost --------------------------------------------------------------------


def h13() -> None:
    """Резерв против посекундной оплаты: N > F/(c − v), загрузка = отношение цен
    (references/source-book/chapter11.md:556, :566, :568)."""
    gpus, hours, reserve, serverless = 8, 720, 2.49, 3.95
    F = gpus * hours * reserve
    put("h13", "reserve_usd_month", F)
    for name, gpus_s in (("now", 0.9), ("fast", 0.6)):
        c = gpus_s * serverless / 3600
        n_eq = F / c
        cap = gpus * hours * 3600 / gpus_s
        put("h13", f"breakeven_mtasks_{name}", n_eq / 1e6)
        put("h13", f"capacity_mtasks_{name}", cap / 1e6)
        put("h13", f"breakeven_util_pct_{name}", 100 * n_eq / cap)
        put("h13", f"serverless_usd_at_18m_{name}", 18e6 * c)


def h14() -> None:
    """Окупаемость специализации V* = F_0/Δc за срок модели D·u·q·L
    (references/source-book/chapter4.md:1153, :1159); выигрыш ROM 1 + W/(BK)
    (references/source-book/chapter4.md:955, :958)."""
    F0, dc = 12e6, 0.60 / 1e6
    machines, q, u = 60, 12000, 0.45
    L = 0.75 * 365 * 86400
    v_star = F0 / dc
    volume = machines * q * u * L
    put("h14", "payback_tokens", v_star)
    put("h14", "volume_tokens_lifetime", volume)
    put("h14", "volume_share_pct", 100 * volume / v_star)
    put("h14", "machines_needed", math.ceil(machines * v_star / volume))
    W, K = 15.1, 1.21
    put("h14", "rom_read_ratio_b1", 1 + W / K)
    put("h14", "rom_read_ratio_b24", 1 + W / (24 * K))
    put("h14", "kv_equals_weights_batch", W / K)


def h15() -> None:
    """C_on_time = C_occupied / N_on_time (references/source-book/chapter6.md:937, :945)."""
    t = {2: 0.120, 4: 0.070, 8: 0.045}   # s на 16 шагов одного сеанса
    sessions, deadline, gpus = 6, 0.150, 8
    for tp, step in t.items():
        inst = gpus // tp
        finish = []
        for i in range(sessions):
            pos = i // inst                # round-robin: номер сеанса в очереди экземпляра
            finish.append((pos + 1) * step)
        on_time = sum(f <= deadline + 1e-12 for f in finish)
        occupied = gpus * max(finish)
        put("h15", f"on_time_tp{tp}", on_time)
        put("h15", f"occupied_gpu_s_tp{tp}", occupied)
        put("h15", f"cost_per_on_time_tp{tp}", occupied / on_time)
        busy = sum(tp * f for f in [step * (len(range(j, sessions, inst))) for j in range(inst)])
        put("h15", f"naive_busy_per_session_tp{tp}", busy / sessions)


def h16() -> None:
    """Q* = ΔC_0/Δc (references/source-book/chapter3.md:677, :683); MFU сокращается
    (references/source-book/chapter3.md:599)."""
    big, small = (3e9, 60e9), (1.5e9, 300e9)
    P, G = 600, 80
    d_c0 = 6 * small[0] * small[1] - 6 * big[0] * big[1]
    d_c = 2 * big[0] * (P + G - 1) - 2 * small[0] * (P + G - 1)
    put("h16", "breakeven_mreq", d_c0 / d_c / 1e6)
    rate = 989.4e12 * 0.40
    put("h16", "extra_train_gpu_h", d_c0 / rate / 3600)
    put("h16", "saving_per_req_gpu_s", d_c / rate)
    put("h16", "net_saving_at_2b_gpu_h", (2e9 * d_c - d_c0) / rate / 3600)


# --- hardware ----------------------------------------------------------------


def h17() -> None:
    """Плоское кольцо против иерархии на общем слоте
    (references/source-book/chapter7.md:161, :182)."""
    M = 256 * MiB
    slot, port, pcie = 32e9, 25e9, 32e9
    put("h17", "flat_one_port_ms", ring_allreduce(8, M, port) * 1e3)
    put("h17", "flat_two_ports_ms", ring_allreduce(8, M, min(slot, 2 * port, pcie)) * 1e3)
    local = 2 * 3 * (M / 4) / pcie                 # ReduceScatter + AllGather по кольцу из 4
    cross = 2 * 4 * (M / 8) / slot                 # 2 раунда, 4 карты делят слот
    put("h17", "hier_local_ms", local * 1e3)
    put("h17", "hier_cross_ms", cross * 1e3)
    put("h17", "hier_ms", (local + cross) * 1e3)
    flat = ring_allreduce(8, M, slot)
    put("h17", "local_bw_for_parity_gb_s", 6 * (M / 4) / (flat - cross) / 1e9)
    put("h17", "hier_if_all_edges_300_ms", (6 * (M / 4) / 300e9 + cross) * 1e3)


def h18() -> None:
    """Два кристалла: время этапа — по более медленному потоку
    (references/source-book/chapter4.md:661, :663)."""
    half = 24 * GiB
    put("h18", "current_ms", max(half / 1.6e12, half / 270e9) * 1e3)
    put("h18", "local_ms", half / 1.6e12 * 1e3)
    put("h18", "ratio_link_to_hbm", 270e9 / 1.6e12)


def h19() -> None:
    """R_eff ≤ min(R, N·s/L), N ≥ ⌈R·L/s⌉ (references/source-book/chapter4.md:458, :464)."""
    n, s, lat = 2048, 128, 600e-9
    kv = 16384 * 144 * KiB
    win = n * s / lat
    put("h19", "window_bw_gb_s", win / 1e9)
    put("h19", "kv_read_ms_4090", kv / min(1.008e12, win) * 1e3)
    put("h19", "kv_read_ms_5090", kv / min(1.792e12, win) * 1e3)
    put("h19", "needed_outstanding_600ns", math.ceil(1.792e12 * lat / s - 1e-9))
    put("h19", "needed_outstanding_800ns", math.ceil(1.792e12 * 800e-9 / s - 1e-9))


def h20() -> None:
    """N_session = ⌊(C − W_card − U)/K⌋, W_card = W_rep + W_split/S
    (references/source-book/chapter6.md:1028)."""
    C, rep, experts, tables, U, K = 141.0, 12.0, 420.0, 160.0, 6.0, 0.35
    for S in (8, 64, 128, 256):
        w = rep + (experts + tables) / S
        put("h20", f"sessions_S{S}", math.floor((C - w - U) / K + 1e-9))
    w_host = rep + experts / 8
    put("h20", "sessions_S8_tables_in_host", math.floor((C - w_host - U) / K + 1e-9))


# --- training ----------------------------------------------------------------


def h21() -> None:
    """T_c = G/B + 3G/C_c, T_g = 3G/C_g + 2G/B, B* = 1/(3(1/C_c − 1/C_g))
    (references/source-book/chapter10.md:256, :274)."""
    G = 256 * MiB
    for name, B, cc, cg in (("pcie", 64e9, 307.2e9, 2.0e12), ("gh200", 450e9, 500e9, 4.0e12)):
        put("h21", f"t_cpu_path_ms_{name}", (G / B + 3 * G / cc) * 1e3)
        put("h21", f"t_gpu_path_ms_{name}", (3 * G / cg + 2 * G / B) * 1e3)
        put("h21", f"b_star_gb_s_{name}", 1 / (3 * (1 / cc - 1 / cg)) / 1e9)
    put("h21", "gpu_path_peak_mib", 3 * G / MiB)


def h22() -> None:
    """P = 1 − (1 − p)^N, p ≤ 1 − 0.99^(1/N) (references/source-book/chapter10.md:645, :653)."""
    p = 2e-5
    for N in (512, 4096):
        put("h22", f"affected_pct_{N}", 100 * (1 - (1 - p) ** N))
        put("h22", f"p_for_1pct_{N}", 1 - 0.99 ** (1 / N))
    put("h22", "exclude_cost_s", 900 / 2 + 180)


def h23() -> None:
    """Пик при переключении (references/source-book/chapter10.md:705, :707);
    q > T_async/T_sync (references/source-book/chapter10.md:767)."""
    train, gen_w, kv, common = 72.0, 30.5, 40.0, 6.0
    put("h23", "card_gib", 141e9 / GiB)
    put("h23", "peak_now_gib", train + gen_w + kv + common)
    put("h23", "peak_fixed_gib", train + gen_w + common)
    put("h23", "generation_state_gib", gen_w + kv + common)
    gen, trn, sync = 45.0, 25.0, 6.0
    t_sync, t_async = gen + trn + sync, max(gen, trn) + sync
    put("h23", "q_threshold_pct", 100 * t_async / t_sync)
    put("h23", "gain_at_q070_pct", 100 * (0.70 * t_sync / t_async - 1))


def h24() -> None:
    """Пузырь (p − 1)/(m + p − 1) и чередующийся (p − 1)/(vm + p − 1)
    (references/source-book/chapter10.md:423, :426); объёмы HSDP по кольцу
    (references/source-book/chapter10.md:430)."""
    p, m, v = 4, 8, 2
    put("h24", "bubble_1f1b_pct", 100 * (p - 1) / (m + p - 1))
    put("h24", "bubble_interleaved_pct", 100 * (p - 1) / (v * m + p - 1))
    w = 7168 * 2048 * 2 / MiB        # MiB, веса BF16
    g = 7168 * 2048 * 4 / MiB        # MiB, градиенты FP32
    s, r = 4, 4
    put("h24", "hsdp_intra_mib", 2 * (s - 1) / s * w + (s - 1) / s * g)
    put("h24", "hsdp_inter_mib", 2 * (r - 1) / r * (g / s))
    d = s * r
    put("h24", "flat_fsdp_mib", 2 * (d - 1) / d * w + (d - 1) / d * g)


TASKS = (h01, h02, h03, h04, h06, h07, h08, h09, h10, h11, h12,
         h13, h14, h15, h16, h17, h18, h19, h20, h21, h22, h23, h24)


def crosscheck() -> int:
    """Сверка golden.value набора с выводом скрипта и команды калькулятора скилла."""
    import shlex
    import subprocess

    data = json.loads(SET.read_text(encoding="utf-8"))
    pat = re.compile(r"python3 scripts/calc\.py (.+?)\s+→")
    bad = 0
    for e in data["evals"]:
        for c in e["expectations"]:
            if c.get("kind") != "number":
                continue
            g = c["golden"]
            key = re.search(r"domain-goldens\.py \((h\d\d)\.([A-Za-z0-9_]+)\)", g["derivation"])
            ref = OUT[key.group(1)][key.group(2)] if key else None
            ok = ref is not None and abs(g["value"] - ref) <= 1e-3 * max(1.0, abs(ref))
            bad += not ok
            mark = "ок" if ok else "РАСХОЖДЕНИЕ"
            print(f"[{e['id']}/{c['id']}] эталон {g['value']} {g['unit']}"
                  + (f" — скрипт {key.group(1)}.{key.group(2)} = {ref:.6g}" if key else " — нет ключа")
                  + f" — {mark}")
            for mm in pat.finditer(g["derivation"]):
                args = mm.group(1).strip()
                r = subprocess.run([sys.executable, "scripts/calc.py", *shlex.split(args)],
                                   cwd=SKILL, capture_output=True, text=True)
                print(f"  $ python3 scripts/calc.py {args}")
                if r.returncode:
                    print(f"    код {r.returncode}: {r.stderr.strip()[:200]}")
                for line in r.stdout.splitlines():
                    if line.startswith("**"):
                        print("    " + line)
    return 1 if bad else 0


def main() -> int:
    for f in TASKS:
        f()
    if "--json" in sys.argv:
        print(json.dumps(OUT, ensure_ascii=False, indent=1))
        return 0
    for task, vals in OUT.items():
        print(task)
        for k, val in vals.items():
            print(f"  {k:36s} {val:.6g}")
    if "--crosscheck" in sys.argv:
        print()
        print("# Сверка набора с эталонами и калькулятором скилла (scripts/calc.py, из каталога скилла)")
        return crosscheck()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
