#!/usr/bin/env python3
"""
eksperimen_kp_logistik.py
=========================
Skrip eksperimen komparatif 0/1 Knapsack Problem (0/1 KP) untuk:
  - Jalur A: Skenario Simulasi Logistik Darurat Indonesia (23 item terkalibrasi
             berbasis Tabel 3.1 Banjir Demak BNPB 2025 & Perka BNPB No. 7/2008).
  - Jalur B: Benchmark Korelasi Standar Martello & Toth (1990, Sec. 2.10)
             (Uncorrelated, Weakly Correlated, Strongly Correlated) +
             Uji Sensitivitas Penskalaan Kapasitas W (Erickson, 2019, Sec. 3.8).

Algoritma yang diuji:
  1. greedy_standard     : Greedy berbasis rasio v_i / w_i menurun, O(n log n)
  2. greedy_modified     : Greedy berjaminan rasio >= 1/2 (Martello & Toth, 1990)
  3. dp_01_knapsack      : DP tabel 2D (DP1), O(nW) waktu & ruang + pengaman RAM
  4. branch_and_bound_kp : Best-First B&B dengan Dantzig upper bound U_1 + timeout

Output:
  - hasil_jalur_a.csv
  - hasil_jalur_b.csv
  - hasil_jalur_b2_skala_w.csv
  - (Opsional jika matplotlib tersedia) grafik PNG resolusi tinggi di folder ./grafik/
"""

import csv
import heapq
import math
import os
import platform
import random
import sys
import time
import tracemalloc
from typing import Any, Dict, List, Sequence, Tuple

# ==============================================================================
# KONFIGURASI EKSPERIMEN (Dapat disesuaikan jika ingin memperbanyak sampel)
# ==============================================================================
RANDOM_SEED = 42
RUNTIME_TRIALS_FAST = 5         # Jumlah pengulangan pengukuran waktu (algoritma cepat)
RUNTIME_TRIALS_SLOW = 1         # Pengulangan jika durasi > 0.25 detik
DP_MAX_CELLS = 10_000_000       # Pengaman memori DP 2D (~10 juta sel) agar RAM aman
BB_TIMEOUT_SEC = 5.0            # Batas waktu B&B per instans (detik)
B1_SIZES = [20, 50, 100, 200]   # Variasi n pada Sub-eksperimen B1
B1_INSTANCES_PER_CLASS = 3      # Jumlah instans acak per (kelas, n)
B2_FIXED_N = 40                 # Nilai n tetap pada Sub-eksperimen B2 (skala W)
B2_SCALE_FACTORS = [1, 10, 100, 1000]


# ==============================================================================
# 1. IMPLEMENTASI EMPAT ALGORITMA 0/1 KNAPSACK PROBLEM
# ==============================================================================
def greedy_standard(
    weights: Sequence[int],
    values: Sequence[int],
    capacity: int,
) -> Dict[str, Any]:
    """
    Algoritma Greedy standar berbasis rasio nilai-terhadap-bobot (v_i / w_i) menurun.
    Kompleksitas waktu: O(n log n), ruang: O(n).
    """
    n = len(weights)
    order = sorted(
        range(n),
        key=lambda i: (values[i] / weights[i], values[i], -weights[i]),
        reverse=True,
    )
    rem_w = capacity
    total_val = 0
    total_wt = 0
    selected: List[int] = []

    for idx in order:
        if weights[idx] <= rem_w:
            selected.append(idx)
            rem_w -= weights[idx]
            total_wt += weights[idx]
            total_val += values[idx]

    selected.sort()
    return {
        "value": total_val,
        "weight": total_wt,
        "selected": selected,
        "status": "HEURISTIC",
        "nodes_explored": 0,
        "nodes_pruned": 0,
    }


def greedy_modified(
    weights: Sequence[int],
    values: Sequence[int],
    capacity: int,
) -> Dict[str, Any]:
    """
    Algoritma Greedy termodifikasi (Martello & Toth, 1990, Sec. 2.4, hlm. 28-29).
    Membandingkan solusi Greedy standar dengan satu item tunggal bernilai terbesar
    yang muat (w_i <= W), menjamin rasio worst-case >= 1/2 dari optimum global.
    Kompleksitas waktu: O(n log n), ruang: O(n).
    """
    base = greedy_standard(weights, values, capacity)

    best_single_idx = -1
    best_single_val = -1
    for i, (w, v) in enumerate(zip(weights, values)):
        if w <= capacity and v > best_single_val:
            best_single_val = v
            best_single_idx = i

    if best_single_idx != -1 and best_single_val > base["value"]:
        return {
            "value": best_single_val,
            "weight": weights[best_single_idx],
            "selected": [best_single_idx],
            "status": "HEURISTIC",
            "nodes_explored": 0,
            "nodes_pruned": 0,
        }
    return base


def dp_01_knapsack(
    weights: Sequence[int],
    values: Sequence[int],
    capacity: int,
    max_cells: int = DP_MAX_CELLS,
    mode: str = "2d",
) -> Dict[str, Any]:
    """
    Dynamic Programming eksak untuk 0/1 KP.
    - mode='2d' (default): Tabel 2D (DP1, Martello & Toth, 1990, hlm. 39),
      waktu O(nW), ruang O(nW), lengkap dengan rekonstruksi item terpilih.
    - mode='1d': Array tunggal 1D (Fast DP, Buayen & Werapun, 2018),
      waktu O(nW), ruang O(W), hanya mengembalikan nilai total optimum.
    """
    n = len(weights)
    if capacity <= 0 or n == 0:
        return {
            "value": 0,
            "weight": 0,
            "selected": [],
            "status": "OPTIMAL",
            "nodes_explored": 0,
            "nodes_pruned": 0,
        }

    if mode == "1d":
        if capacity + 1 > max_cells:
            return {
                "value": None,
                "weight": None,
                "selected": [],
                "status": "MEMORY_LIMIT",
                "nodes_explored": 0,
                "nodes_pruned": 0,
            }
        dp_1d = [0] * (capacity + 1)
        for i in range(n):
            wi = weights[i]
            vi = values[i]
            if wi <= capacity:
                for c in range(capacity, wi - 1, -1):
                    cand = dp_1d[c - wi] + vi
                    if cand > dp_1d[c]:
                        dp_1d[c] = cand
        return {
            "value": dp_1d[capacity],
            "weight": None,
            "selected": [],
            "status": "OPTIMAL",
            "nodes_explored": 0,
            "nodes_pruned": 0,
        }

    # Mode 2D (DP1 klasik)
    total_cells = (n + 1) * (capacity + 1)
    if total_cells > max_cells:
        return {
            "value": None,
            "weight": None,
            "selected": [],
            "status": "MEMORY_LIMIT",
            "nodes_explored": 0,
            "nodes_pruned": 0,
        }

    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        wi = weights[i - 1]
        vi = values[i - 1]
        prev_row = dp[i - 1]
        curr_row = dp[i]
        # Salin bagian c < wi
        limit = min(wi, capacity + 1)
        curr_row[:limit] = prev_row[:limit]
        # Isi bagian c >= wi
        for c in range(wi, capacity + 1):
            without_item = prev_row[c]
            with_item = prev_row[c - wi] + vi
            curr_row[c] = with_item if with_item > without_item else without_item

    # Rekonstruksi himpunan item terpilih (backtracking O(n))
    selected: List[int] = []
    c = capacity
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            selected.append(i - 1)
            c -= weights[i - 1]
    selected.reverse()

    total_val = dp[n][capacity]
    total_wt = sum(weights[i] for i in selected)
    return {
        "value": total_val,
        "weight": total_wt,
        "selected": selected,
        "status": "OPTIMAL",
        "nodes_explored": 0,
        "nodes_pruned": 0,
    }


def branch_and_bound_kp(
    weights: Sequence[int],
    values: Sequence[int],
    capacity: int,
    timeout_sec: float = BB_TIMEOUT_SEC,
) -> Dict[str, Any]:
    """
    Branch and Bound (Best-First Search) eksak untuk 0/1 KP menggunakan:
      - Pengurutan menurun berdasarkan rasio v_i / w_i
      - Lower bound awal (incumbent) dari Greedy termodifikasi
      - Dantzig upper bound U_1 (relaksasi linear dibulatkan ke bawah)
      - Pengaman batas waktu (timeout_sec) untuk instans strongly correlated besar
    """
    start_t = time.perf_counter()

    # Saring item yang tidak melebihi kapasitas (Martello & Toth, 1990, eq. 2.6)
    valid_items = [
        (i, weights[i], values[i])
        for i in range(len(weights))
        if weights[i] <= capacity
    ]
    if not valid_items or capacity <= 0:
        return {
            "value": 0,
            "weight": 0,
            "selected": [],
            "status": "OPTIMAL",
            "nodes_explored": 0,
            "nodes_pruned": 0,
        }

    # Urutkan menurun berdasarkan rasio v/w
    valid_items.sort(key=lambda item: (item[2] / item[1], item[2], -item[1]), reverse=True)
    m = len(valid_items)
    orig_idx = [it[0] for it in valid_items]
    sw = [it[1] for it in valid_items]
    sv = [it[2] for it in valid_items]

    # Lower bound awal (incumbent) menggunakan Greedy termodifikasi pada item terurut
    rem = capacity
    g_val = 0
    g_mask = 0
    best_single_pos = 0
    best_single_val = sv[0]
    for pos in range(m):
        if sv[pos] > best_single_val:
            best_single_val = sv[pos]
            best_single_pos = pos
        if sw[pos] <= rem:
            rem -= sw[pos]
            g_val += sv[pos]
            g_mask |= 1 << pos

    if best_single_val > g_val:
        best_val = best_single_val
        best_mask = 1 << best_single_pos
    else:
        best_val = g_val
        best_mask = g_mask

    def dantzig_upper_bound(level: int, cur_val: int, cur_wt: int) -> int:
        bound = cur_val
        tot_wt = cur_wt
        idx = level
        while idx < m and tot_wt + sw[idx] <= capacity:
            tot_wt += sw[idx]
            bound += sv[idx]
            idx += 1
        if idx < m:
            bound += ((capacity - tot_wt) * sv[idx]) // sw[idx]
        return bound

    root_ub = dantzig_upper_bound(0, 0, 0)
    nodes_explored = 0
    nodes_pruned = 0
    status = "OPTIMAL"

    # Max-heap via negasi upper bound: (-ub, level, cur_val, cur_wt, bitmask)
    heap: List[Tuple[int, int, int, int, int]] = []
    if root_ub > best_val:
        heapq.heappush(heap, (-root_ub, 0, 0, 0, 0))
    else:
        # Solusi awal Greedy sudah mencapai batas atas Dantzig -> terbukti optimal
        nodes_pruned += 1

    while heap:
        if (nodes_explored & 1023) == 0 and (time.perf_counter() - start_t) > timeout_sec:
            status = "TIMEOUT"
            break

        neg_ub, level, cur_val, cur_wt, mask = heapq.heappop(heap)
        ub = -neg_ub

        # Karena max-heap, jika simpul terbaik <= best_val maka seluruh sisa heap dapat dipangkas
        if ub <= best_val:
            nodes_pruned += len(heap) + 1
            break

        nodes_explored += 1
        next_level = level + 1

        # Cabang 1: Sertakan item pada posisi `level` (x = 1)
        inc_wt = cur_wt + sw[level]
        if inc_wt <= capacity:
            inc_val = cur_val + sv[level]
            inc_mask = mask | (1 << level)
            if inc_val > best_val:
                best_val = inc_val
                best_mask = inc_mask
            if next_level < m:
                ub_inc = dantzig_upper_bound(next_level, inc_val, inc_wt)
                if ub_inc > best_val:
                    heapq.heappush(heap, (-ub_inc, next_level, inc_val, inc_wt, inc_mask))
                else:
                    nodes_pruned += 1
        else:
            nodes_pruned += 1

        # Cabang 2: Kecualikan item pada posisi `level` (x = 0)
        if next_level < m:
            ub_exc = dantzig_upper_bound(next_level, cur_val, cur_wt)
            if ub_exc > best_val:
                heapq.heappush(heap, (-ub_exc, next_level, cur_val, cur_wt, mask))
            else:
                nodes_pruned += 1

    selected = sorted(orig_idx[pos] for pos in range(m) if (best_mask >> pos) & 1)
    total_wt = sum(weights[i] for i in selected)

    return {
        "value": best_val,
        "weight": total_wt,
        "selected": selected,
        "status": status,
        "nodes_explored": nodes_explored,
        "nodes_pruned": nodes_pruned,
    }


# ==============================================================================
# 2. UTILITAS PENGUKURAN (WAKTU & MEMORI TERPISAH) + VALIDASI SILANG
# ==============================================================================
def measure_algorithm(
    func,
    weights: Sequence[int],
    values: Sequence[int],
    capacity: int,
    trials: int = RUNTIME_TRIALS_FAST,
    **kwargs,
) -> Dict[str, Any]:
    """
    Mengukur waktu eksekusi rata-rata (ms) TANPA tracemalloc agar akurat,
    lalu mengukur puncak memori (KB) pada pass terpisah menggunakan tracemalloc.
    """
    # Pass 1: Pengukuran waktu bersih
    t0 = time.perf_counter()
    res = func(weights, values, capacity, **kwargs)
    first_elapsed = time.perf_counter() - t0

    # Jika lambat atau timeout/memory limit, cukup 1 pengulangan
    actual_trials = (
        1
        if (first_elapsed > 0.25 or res["status"] in ("TIMEOUT", "MEMORY_LIMIT"))
        else trials
    )
    total_time = first_elapsed
    for _ in range(actual_trials - 1):
        ts = time.perf_counter()
        _ = func(weights, values, capacity, **kwargs)
        total_time += time.perf_counter() - ts
    avg_time_ms = (total_time / actual_trials) * 1000.0

    # Pass 2: Pengukuran puncak memori (KB)
    tracemalloc.start()
    _ = func(weights, values, capacity, **kwargs)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_kb = peak_bytes / 1024.0

    res["runtime_ms"] = avg_time_ms
    res["peak_mem_kb"] = peak_kb
    res["trials"] = actual_trials
    return res


def validate_solution(
    weights: Sequence[int],
    values: Sequence[int],
    capacity: int,
    res: Dict[str, Any],
) -> None:
    """Memastikan solusi tidak melanggar kapasitas dan nilai cocok dengan item terpilih."""
    if res["value"] is None:
        return
    sel = res["selected"]
    assert len(sel) == len(set(sel)), "Duplikasi indeks item ditemukan!"
    calc_w = sum(weights[i] for i in sel)
    calc_v = sum(values[i] for i in sel)
    assert calc_w <= capacity, f"Pelanggaran kapasitas: {calc_w} > {capacity}"
    assert calc_w == res["weight"], f"Ketidaksesuaian bobot: {calc_w} != {res['weight']}"
    assert calc_v == res["value"], f"Ketidaksesuaian nilai: {calc_v} != {res['value']}"


def run_verification_tests() -> None:
    """Validasi silang terhadap contoh buku teks & instans acak sebelum eksperimen utama."""
    print("[1/4] Menjalankan validasi silang (unit test & assert)...")

    # Uji 1: Martello & Toth (1990) Example 2.1 (n=8, c=102, opt=280)
    w1 = [2, 20, 20, 30, 40, 30, 60, 10]
    v1 = [15, 100, 90, 60, 40, 15, 10, 1]
    c1 = 102
    assert dp_01_knapsack(w1, v1, c1)["value"] == 280
    assert branch_and_bound_kp(w1, v1, c1)["value"] == 280

    # Uji 2: Martello & Toth (1990) Example 2.2 (n=7, c=50, opt=107)
    w2 = [31, 10, 20, 19, 4, 3, 6]
    v2 = [70, 20, 39, 37, 7, 5, 10]
    c2 = 50
    assert dp_01_knapsack(w2, v2, c2)["value"] == 107
    assert branch_and_bound_kp(w2, v2, c2)["value"] == 107

    # Uji 3: Buayen & Werapun (2018) Fig. 1 (n=6, C=18, opt=79, GH1=75)
    w3 = [10, 11, 11, 8, 10, 9]
    v3 = [42, 39, 38, 37, 35, 38]
    c3 = 18
    assert greedy_standard(w3, v3, c3)["value"] == 75
    assert dp_01_knapsack(w3, v3, c3)["value"] == 79
    assert branch_and_bound_kp(w3, v3, c3)["value"] == 79

    # Uji 4: 20 instans acak lintas kelas (DP == B&B, GreedyMod >= 0.5 * Opt)
    rng = random.Random(12345)
    for _ in range(20):
        n = rng.randint(8, 22)
        wt = [rng.randint(1, 100) for _ in range(n)]
        vl = [rng.randint(1, 100) for _ in range(n)]
        cap = max(1, int(0.5 * sum(wt)))
        r_gs = greedy_standard(wt, vl, cap)
        r_gm = greedy_modified(wt, vl, cap)
        r_dp = dp_01_knapsack(wt, vl, cap)
        r_bb = branch_and_bound_kp(wt, vl, cap, timeout_sec=5.0)
        for r in (r_gs, r_gm, r_dp, r_bb):
            validate_solution(wt, vl, cap, r)
        assert r_dp["value"] == r_bb["value"], "Ketidakcocokan solusi optimum DP vs B&B!"
        assert r_gs["value"] <= r_dp["value"]
        assert r_gm["value"] <= r_dp["value"]
        assert r_gm["value"] * 2 >= r_dp["value"], "Pelanggaran jaminan rasio 1/2 Greedy Mod!"

    print("      -> Seluruh validasi silang LULUS 100%.\n")


# ==============================================================================
# 3. DATASET JALUR A (23 ITEM TERKALIBRASI BNPB) & GENERATOR JALUR B
# ==============================================================================
def get_track_a_catalog() -> List[Dict[str, Any]]:
    """
    Katalog 23 lot logistik darurat terkalibrasi berbasis Tabel 3.1 Banjir Demak
    (BNPB, 2025, hlm. 25) dan standar kebutuhan dasar/prioritas kelompok rentan
    (Perka BNPB No. 7 Tahun 2008). Rumus: v_i = 10*U + 6*R + 4*C.
    """
    raw = [
        # (id, nama, w_kg, U, R, C)
        (1,  "Sembako (20 paket)",                     200, 5, 4, 5),
        (2,  "Makanan Siap Saji (100 pouch)",           40, 5, 5, 5),
        (3,  "Biskuit Protein (50 paket)",              25, 5, 5, 4),
        (4,  "Susu Anak (50 paket)",                    30, 5, 5, 4),
        (5,  "Hygiene Kit (30 paket)",                  45, 4, 4, 4),
        (6,  "Sabun Cair Hand Wash (50 botol)",         25, 3, 3, 4),
        (7,  "Sarung (50 lembar)",                      25, 3, 3, 3),
        (8,  "Jarik (50 lembar)",                       20, 3, 4, 3),
        (9,  "Pakaian Dalam Pria (50 pcs)",             10, 3, 2, 3),
        (10, "Pakaian Dalam Wanita (50 pcs)",           10, 3, 4, 3),
        (11, "Pembalut Wanita (60 paket)",              15, 4, 5, 4),
        (12, "Popok Bayi / Pampers (50 paket)",         25, 4, 5, 4),
        (13, "Pakaian Wanita (40 paket)",               30, 3, 4, 3),
        (14, "Matras (50 pcs)",                         60, 4, 4, 4),
        (15, "Selimut (50 pcs)",                        50, 4, 5, 4),
        (16, "Perahu Karet (1 unit)",                  120, 5, 4, 4),
        (17, "Pompa Alkon (1 unit)",                    65, 3, 2, 4),
        (18, "Tenda Pengungsi Komunal (1 unit)",       250, 4, 5, 5),
        (19, "Tenda Keluarga (5 unit)",                120, 4, 4, 4),
        (20, "Perahu Katamaran (1 unit)",              450, 4, 3, 5),
        (21, "Mesin Perahu 25 PK (1 unit)",             55, 3, 2, 3),
        (22, "Mesin Perahu 15 PK (1 unit)",             40, 3, 2, 3),
        (23, "Paket Peralatan Dapur Umum (1 set)",     350, 4, 4, 5),
    ]
    catalog = []
    for item_id, name, w, u, r, c in raw:
        v = 10 * u + 6 * r + 4 * c
        catalog.append({"id": item_id, "name": name, "weight": w, "value": v})
    return catalog


def generate_mt_instance(
    n: int,
    corr_class: str,
    rng: random.Random,
    data_range: int = 1000,
    offset: int = 100,
) -> Tuple[List[int], List[int], int]:
    """
    Generator instans standar Martello & Toth (1990, Sec. 2.10, hlm. 67):
      - uncorrelated        : w_i, v_i ~ U[1, R]
      - weakly_correlated   : w_i ~ U[1, R], v_i ~ U[max(1, w_i - offset), w_i + offset]
      - strongly_correlated : w_i ~ U[1, R], v_i = w_i + offset
    Kapasitas: W = floor(0.5 * sum(w_i)).
    """
    weights = [rng.randint(1, data_range) for _ in range(n)]
    if corr_class == "uncorrelated":
        values = [rng.randint(1, data_range) for _ in range(n)]
    elif corr_class == "weakly_correlated":
        values = [rng.randint(max(1, w - offset), w + offset) for w in weights]
    elif corr_class == "strongly_correlated":
        values = [w + offset for w in weights]
    else:
        raise ValueError(f"Kelas korelasi tidak dikenal: {corr_class}")

    capacity = max(1, int(0.5 * sum(weights)))
    return weights, values, capacity


# ==============================================================================
# 4. EKSEKUSI JALUR A, JALUR B1, DAN JALUR B2
# ==============================================================================
def run_track_a() -> List[Dict[str, Any]]:
    print("[2/4] Menjalankan Jalur A (Simulasi Logistik Darurat Indonesia, n=23)...")
    catalog = get_track_a_catalog()
    weights = [it["weight"] for it in catalog]
    values = [it["value"] for it in catalog]
    total_catalog_weight = sum(weights)
    assert total_catalog_weight == 2060

    scenarios = [
        ("W1_Motor_50kg",       50),
        ("W2_Perahu_150kg",    150),
        ("W3_Helikopter_500kg", 500),
        ("W4_Caravan_1000kg",  1000),
        ("W5_TrukKapal_1500kg", 1500),
    ]

    rows: List[Dict[str, Any]] = []
    for label, cap in scenarios:
        res_gs = measure_algorithm(greedy_standard, weights, values, cap)
        res_gm = measure_algorithm(greedy_modified, weights, values, cap)
        res_dp = measure_algorithm(dp_01_knapsack, weights, values, cap)
        res_bb = measure_algorithm(branch_and_bound_kp, weights, values, cap)

        for r in (res_gs, res_gm, res_dp, res_bb):
            validate_solution(weights, values, cap, r)
        assert res_dp["value"] == res_bb["value"], f"Mismatch pada {label}!"

        opt_val = res_dp["value"]
        for algo_name, r in [
            ("Greedy_Standar", res_gs),
            ("Greedy_Modifikasi", res_gm),
            ("DP_2D", res_dp),
            ("Branch_and_Bound", res_bb),
        ]:
            gap_pct = ((opt_val - r["value"]) / opt_val * 100.0) if opt_val > 0 else 0.0
            selected_ids = ";".join(str(catalog[i]["id"]) for i in r["selected"])
            rows.append({
                "skenario": label,
                "n": len(weights),
                "W_kg": cap,
                "algoritma": algo_name,
                "status": r["status"],
                "total_nilai_Z": r["value"],
                "total_bobot_kg": r["weight"],
                "utilisasi_pct": round((r["weight"] / cap) * 100.0, 2),
                "optimality_gap_pct": round(gap_pct, 4),
                "runtime_ms": round(r["runtime_ms"], 4),
                "peak_mem_kb": round(r["peak_mem_kb"], 2),
                "nodes_explored": r["nodes_explored"],
                "nodes_pruned": r["nodes_pruned"],
                "item_terpilih_id": selected_ids,
            })
    return rows


def run_track_b1() -> List[Dict[str, Any]]:
    print("[3/4] Menjalankan Jalur B1 (Benchmark 3 Kelas Korelasi Martello & Toth)...")
    rng = random.Random(RANDOM_SEED)
    classes = ["uncorrelated", "weakly_correlated", "strongly_correlated"]
    rows: List[Dict[str, Any]] = []

    for corr in classes:
        for n in B1_SIZES:
            for inst_id in range(1, B1_INSTANCES_PER_CLASS + 1):
                weights, values, cap = generate_mt_instance(n, corr, rng)

                res_gs = measure_algorithm(greedy_standard, weights, values, cap)
                res_gm = measure_algorithm(greedy_modified, weights, values, cap)
                res_dp = measure_algorithm(dp_01_knapsack, weights, values, cap)
                res_bb = measure_algorithm(
                    branch_and_bound_kp, weights, values, cap, timeout_sec=BB_TIMEOUT_SEC
                )

                for r in (res_gs, res_gm, res_dp, res_bb):
                    validate_solution(weights, values, cap, r)

                if res_dp["status"] == "OPTIMAL" and res_bb["status"] == "OPTIMAL":
                    assert res_dp["value"] == res_bb["value"], (
                        f"Mismatch B1 ({corr}, n={n}, inst={inst_id}): "
                        f"DP={res_dp['value']} vs BB={res_bb['value']}"
                    )

                # Nilai acuan optimum (utamakan DP jika optimal, atau B&B jika optimal)
                opt_val = (
                    res_dp["value"]
                    if res_dp["status"] == "OPTIMAL"
                    else (res_bb["value"] if res_bb["status"] == "OPTIMAL" else None)
                )

                for algo_name, r in [
                    ("Greedy_Standar", res_gs),
                    ("Greedy_Modifikasi", res_gm),
                    ("DP_2D", res_dp),
                    ("Branch_and_Bound", res_bb),
                ]:
                    gap_pct = (
                        round(((opt_val - r["value"]) / opt_val) * 100.0, 4)
                        if (opt_val and r["value"] is not None)
                        else None
                    )
                    rows.append({
                        "kelas_korelasi": corr,
                        "n": n,
                        "instans_id": inst_id,
                        "W": cap,
                        "algoritma": algo_name,
                        "status": r["status"],
                        "total_nilai_Z": r["value"],
                        "optimality_gap_pct": gap_pct,
                        "runtime_ms": round(r["runtime_ms"], 4),
                        "peak_mem_kb": round(r["peak_mem_kb"], 2),
                        "nodes_explored": r["nodes_explored"],
                        "nodes_pruned": r["nodes_pruned"],
                    })
    return rows


def run_track_b2() -> List[Dict[str, Any]]:
    print("[4/4] Menjalankan Jalur B2 (Uji Sensitivitas Penskalaan Kapasitas W)...")
    rng = random.Random(RANDOM_SEED + 100)
    base_w, base_v, base_cap = generate_mt_instance(B2_FIXED_N, "weakly_correlated", rng)
    rows: List[Dict[str, Any]] = []

    for k in B2_SCALE_FACTORS:
        weights = [w * k for w in base_w]
        values = list(base_v)  # Nilai tetap; hanya skala bobot & kapasitas yang membesar
        cap = base_cap * k

        res_gm = measure_algorithm(greedy_modified, weights, values, cap)
        res_dp = measure_algorithm(dp_01_knapsack, weights, values, cap)
        res_bb = measure_algorithm(
            branch_and_bound_kp, weights, values, cap, timeout_sec=BB_TIMEOUT_SEC
        )

        for r in (res_gm, res_dp, res_bb):
            validate_solution(weights, values, cap, r)

        if res_dp["status"] == "OPTIMAL" and res_bb["status"] == "OPTIMAL":
            assert res_dp["value"] == res_bb["value"], f"Mismatch B2 skala k={k}!"

        opt_val = res_bb["value"] if res_bb["status"] == "OPTIMAL" else res_dp["value"]

        for algo_name, r in [
            ("Greedy_Modifikasi", res_gm),
            ("DP_2D", res_dp),
            ("Branch_and_Bound", res_bb),
        ]:
            gap_pct = (
                round(((opt_val - r["value"]) / opt_val) * 100.0, 4)
                if (opt_val and r["value"] is not None)
                else None
            )
            rows.append({
                "faktor_skala_k": k,
                "n": B2_FIXED_N,
                "W": cap,
                "sel_dp_nW": (B2_FIXED_N + 1) * (cap + 1),
                "algoritma": algo_name,
                "status": r["status"],
                "total_nilai_Z": r["value"],
                "optimality_gap_pct": gap_pct,
                "runtime_ms": round(r["runtime_ms"], 4),
                "peak_mem_kb": round(r["peak_mem_kb"], 2),
                "nodes_explored": r["nodes_explored"],
                "nodes_pruned": r["nodes_pruned"],
            })
    return rows


# ==============================================================================
# 5. EKSPOR CSV, RINGKASAN TERMINAL, & GRAFIK OPSIONAL
# ==============================================================================
def save_csv(filepath: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_environment_info() -> None:
    print("=" * 78)
    print("SPESIFIKASI LINGKUNGAN EKSPERIMEN")
    print("=" * 78)
    print(f"OS / Platform : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Processor     : {platform.processor() or 'Tidak terdeteksi otomatis'}")
    print(f"CPU Logical   : {os.cpu_count()} core")
    print(f"Python        : {sys.version.split()[0]}")
    print(f"Random Seed   : {RANDOM_SEED}")
    print(f"DP Max Cells  : {DP_MAX_CELLS:,}")
    print(f"B&B Timeout   : {BB_TIMEOUT_SEC} detik")
    print("=" * 78 + "\n")


def print_summary_tables(
    rows_a: List[Dict[str, Any]],
    rows_b1: List[Dict[str, Any]],
    rows_b2: List[Dict[str, Any]],
) -> None:
    print("\n" + "=" * 78)
    print("RINGKASAN HASIL JALUR A (LOGISTIK DARURAT INDONESIA, n = 23)")
    print("=" * 78)
    hdr_a = f"{'Skenario':<21} {'Algoritma':<18} {'Z':>6} {'W_used':>7} {'Gap(%)':>8} {'Time(ms)':>10} {'Mem(KB)':>10} {'Nodes':>7}"
    print(hdr_a)
    print("-" * len(hdr_a))
    for r in rows_a:
        print(
            f"{r['skenario']:<21} {r['algoritma']:<18} {str(r['total_nilai_Z']):>6} "
            f"{str(r['total_bobot_kg']):>7} {r['optimality_gap_pct']:>8.3f} "
            f"{r['runtime_ms']:>10.3f} {r['peak_mem_kb']:>10.2f} {r['nodes_explored']:>7}"
        )

    print("\n" + "=" * 78)
    print("RINGKASAN RATA-RATA JALUR B1 (3 KELAS KORELASI MARTELLO & TOTH)")
    print("=" * 78)
    hdr_b1 = f"{'Kelas':<20} {'n':>4} {'Algoritma':<18} {'AvgGap%':>8} {'AvgTime(ms)':>12} {'AvgMem(KB)':>11} {'AvgNodes':>10} {'Status':<10}"
    print(hdr_b1)
    print("-" * len(hdr_b1))
    grouped: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
    for r in rows_b1:
        key = (r["kelas_korelasi"], r["n"], r["algoritma"])
        grouped.setdefault(key, []).append(r)

    for (corr, n, algo), grp in grouped.items():
        gaps = [x["optimality_gap_pct"] for x in grp if x["optimality_gap_pct"] is not None]
        avg_gap = sum(gaps) / len(gaps) if gaps else float("nan")
        avg_t = sum(x["runtime_ms"] for x in grp) / len(grp)
        avg_m = sum(x["peak_mem_kb"] for x in grp) / len(grp)
        avg_nd = sum(x["nodes_explored"] for x in grp) / len(grp)
        statuses = sorted(set(x["status"] for x in grp))
        st_str = "/".join(statuses)
        gap_str = f"{avg_gap:8.3f}" if not math.isnan(avg_gap) else "     N/A"
        print(
            f"{corr:<20} {n:>4} {algo:<18} {gap_str} {avg_t:>12.3f} "
            f"{avg_m:>11.1f} {avg_nd:>10.1f} {st_str:<10}"
        )

    print("\n" + "=" * 78)
    print(f"RINGKASAN HASIL JALUR B2 (SENSITIVITAS SKALA W, n = {B2_FIXED_N}, WEAKLY CORRELATED)")
    print("=" * 78)
    hdr_b2 = f"{'Skala':>6} {'W':>10} {'Algoritma':<18} {'Status':<13} {'Time(ms)':>10} {'Mem(KB)':>11} {'Nodes':>8}"
    print(hdr_b2)
    print("-" * len(hdr_b2))
    for r in rows_b2:
        print(
            f"{r['faktor_skala_k']:>5}x {r['W']:>10,} {r['algoritma']:<18} "
            f"{r['status']:<13} {r['runtime_ms']:>10.3f} {r['peak_mem_kb']:>11.1f} {r['nodes_explored']:>8}"
        )


def try_generate_plots(
    rows_b1: List[Dict[str, Any]],
    rows_b2: List[Dict[str, Any]],
) -> None:
    """Membuat grafik PNG otomatis jika matplotlib terpasang (opsional)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[Info] matplotlib tidak terpasang; ekspor grafik dilewati (CSV tetap tersimpan).")
        return

    os.makedirs("grafik", exist_ok=True)

    # Grafik 1: Runtime (log-scale) vs n per kelas korelasi (Jalur B1)
    classes = ["uncorrelated", "weakly_correlated", "strongly_correlated"]
    algos = ["Greedy_Modifikasi", "DP_2D", "Branch_and_Bound"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, corr in zip(axes, classes):
        for algo in algos:
            xs, ys = [], []
            for n in B1_SIZES:
                vals = [
                    r["runtime_ms"]
                    for r in rows_b1
                    if r["kelas_korelasi"] == corr
                    and r["n"] == n
                    and r["algoritma"] == algo
                    and r["status"] != "MEMORY_LIMIT"
                ]
                if vals:
                    xs.append(n)
                    ys.append(max(1e-4, sum(vals) / len(vals)))
            ax.plot(xs, ys, marker="o", label=algo)
        ax.set_title(corr.replace("_", " ").title())
        ax.set_xlabel("Jumlah Item (n)")
        ax.set_yscale("log")
        ax.grid(True, linestyle="--", alpha=0.5)
    axes[0].set_ylabel("Rata-Rata Runtime (ms, skala log)")
    axes[-1].legend()
    plt.tight_layout()
    plt.savefig("grafik/fig_b1_runtime_korelasi.png", dpi=200)
    plt.close()

    # Grafik 2: Peak Memory (KB) DP vs B&B terhadap skala kapasitas W (Jalur B2)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for algo in ["DP_2D", "Branch_and_Bound", "Greedy_Modifikasi"]:
        xs, ys = [], []
        for r in rows_b2:
            if r["algoritma"] == algo and r["status"] != "MEMORY_LIMIT":
                xs.append(r["W"])
                ys.append(r["peak_mem_kb"])
        if xs:
            ax.plot(xs, ys, marker="s", label=algo)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Kapasitas Knapsack W (skala log)")
    ax.set_ylabel("Peak Memory (KB, skala log)")
    ax.set_title(f"Sensitivitas Memori terhadap Skala Kapasitas W (n={B2_FIXED_N})")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig("grafik/fig_b2_memori_skala_w.png", dpi=200)
    plt.close()
    print("\n[Info] Grafik tersimpan di folder ./grafik/")


def main() -> None:
    print_environment_info()
    run_verification_tests()

    rows_a = run_track_a()
    rows_b1 = run_track_b1()
    rows_b2 = run_track_b2()

    save_csv("hasil_jalur_a.csv", rows_a)
    save_csv("hasil_jalur_b.csv", rows_b1)
    save_csv("hasil_jalur_b2_skala_w.csv", rows_b2)

    print_summary_tables(rows_a, rows_b1, rows_b2)
    try_generate_plots(rows_b1, rows_b2)

    print("\nSelesai! File output yang dihasilkan:")
    print("  1. hasil_jalur_a.csv")
    print("  2. hasil_jalur_b.csv")
    print("  3. hasil_jalur_b2_skala_w.csv")


if __name__ == "__main__":
    main()