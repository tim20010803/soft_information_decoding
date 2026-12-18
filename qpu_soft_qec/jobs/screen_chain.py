"""選鏈 + 短 QEC 篩檢：找出只有在 QEC 電路裡才會壞掉的 qubit，排除後重新選鏈。

只看 backend 的校準數據或雙量測校準不夠：第二次 d=21 的 ancilla 52、92 讀出正常，但在 QEC 裡
每輪 hard flip 高達 14-18%。所以在選好的鏈上先跑一個很短的 memory (預設 12 輪、1000 shots、
|0>_L 與 |1>_L)，用 detector 相關性量出每顆 qubit 在 QEC 中的錯誤率：

    ancilla：hard flip (t, t+1) 與 讀錯 (t, t+2) 的 p_ij
    data   ：相鄰兩顆 ancilla 同一輪的 p_ij；鏈兩端的 data qubit 用端點 ancilla 的觸發率扣掉其他 edge 估計

超過「同類中位數 x factor」而且超過絕對門檻 floor 的就排除，重新選鏈；新鏈若有沒篩過的 qubit
就再篩一次。篩出的壞 qubit 會存到 data/screen_bad_qubits_<backend>.json，之後選鏈自動排除
(預設只採用 3 天內的紀錄，因為 IBM 每天重新校準)。
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from qpu_soft_qec.decoding.edge_calibration import _pij

SCREEN_ROUNDS = 12


def blacklist_path(data_dir, backend_name):
    return Path(data_dir) / f"screen_bad_qubits_{backend_name}.json"


def load_blacklist(data_dir, backend_name, max_age_days=3.0):
    """回傳 {qubit: reasons}，只含 max_age_days 天內篩出的。"""
    path = blacklist_path(data_dir, backend_name)
    if not path.exists():
        return {}
    now = datetime.now(timezone.utc)
    out = {}
    for q, rec in json.loads(path.read_text()).items():
        age = (now - datetime.fromisoformat(rec["time"])).total_seconds() / 86400
        if age <= max_age_days:
            out[int(q)] = rec["reasons"]
    return out


def save_blacklist(data_dir, backend_name, bad):
    path = blacklist_path(data_dir, backend_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(path.read_text()) if path.exists() else {}
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for q, reasons in bad.items():
        old[str(q)] = {"time": stamp, "reasons": reasons}
    path.write_text(json.dumps(old, ensure_ascii=False, indent=1))
    return path


def measurements(syn, data, logical):
    """syn [shots, T, d-1]、data [shots, d] 的 bool -> decoder 用的 [shots, T*(d-1)+d]。"""
    syn, data = np.asarray(syn, bool), np.asarray(data, bool)
    z = np.concatenate([syn.reshape(len(syn), -1), data], 1)
    if logical:
        z[:, -data.shape[1]:] ^= True
    return z


def screen_stats(z, distance, rounds):
    """由 hard bits 量每顆 qubit 在 QEC 裡的錯誤率。回傳 dict of arrays。"""
    from qpu_soft_qec.analysis.decode_fixed import matcher_for

    if rounds < 8:
        raise ValueError("篩檢至少要 8 輪")
    n = distance - 1
    det, _ = matcher_for(distance, rounds).m2d.convert(measurements=z, separate_observables=True)
    x = det.reshape(len(z), rounds + 1, n)
    lo, hi = 2, rounds - 3
    hard = np.array([_pij(x[:, lo:hi, a], x[:, lo + 1:hi + 1, a]) for a in range(n)])
    misread = np.array([_pij(x[:, lo:hi, a], x[:, lo + 2:hi + 2, a]) for a in range(n)])
    inner = np.array([_pij(x[:, lo:hi, a], x[:, lo:hi, a + 1]) for a in range(n - 1)])

    def end(a, b):
        """鏈兩端的 data qubit 只接一顆 ancilla：用該 ancilla 的觸發率扣掉其他已知 edge 估計。"""
        keep = (1 - 2 * hard[a]) ** 2 * (1 - 2 * misread[a]) ** 2 * (1 - 2 * inner[b])
        return float(np.clip(0.5 * (1 - (1 - 2 * x[:, lo:hi, a].mean()) / keep), 0, 0.5))

    return {
        "hard": hard, "misread": misread,
        "data": np.r_[end(0, 0), inner, end(n - 1, n - 2)],     # 依 data qubit 順序 0..d-1
        "det_rate": x[:, :rounds].mean((0, 1)),
    }


def medians(stats):
    if isinstance(stats, dict):
        stats = [stats]
    return {k: float(np.median(np.max([s[k] for s in stats], 0))) for k in ("hard", "misread", "data")}


def flag_bad(stats, chain, factor=2.0, floor=0.03, ref=None):
    """stats 可以是多個 state 的 list；每項取最大值。回傳 ({physical qubit: [原因]}, 先保留的 ancilla)。

    門檻 = max(factor x 基準中位數, floor)。基準中位數取這條鏈與 ref (之前篩過最好的鏈) 中較小的，
    避免整條鏈都差的時候門檻跟著變寬。
    """
    if isinstance(stats, dict):
        stats = [stats]
    worst = {k: np.max([s[k] for s in stats], 0) for k in stats[0]}
    anc, data = chain[1::2], chain[::2]
    bad = {}

    def check(values, qubits, label, key):
        base = float(np.median(values))
        if ref is not None:
            base = min(base, ref[key])
        cut = max(factor * base, floor)
        for q, v in zip(qubits, values):
            if v > cut:
                bad.setdefault(int(q), []).append(f"QEC 中 {label} {v:.2%} (門檻 {cut:.2%})")

    check(worst["hard"], anc, "hard flip/輪", "hard")
    check(worst["misread"], anc, "讀錯/輪", "misread")
    check(worst["data"], data, "data error/輪", "data")

    # 壞 data qubit 的 CZ 也會讓兩側 ancilla 的 hard flip 變高。這種 ancilla 若只有 hard flip 超標，
    # 而且不比旁邊壞 data qubit 的錯誤率高 (可以被它解釋)，先不排除，等換鏈後重測。
    data_rate = {int(q): v for q, v in zip(data, worst["data"]) if q in bad}
    excused = set()
    for j, q in enumerate(anc):
        neighbor = max(data_rate.get(int(data[j]), 0.0), data_rate.get(int(data[j + 1]), 0.0))
        if q in bad and all(w.startswith("QEC 中 hard") for w in bad[q]) and worst["hard"][j] <= neighbor:
            excused.add(int(q))
            del bad[q]
    return bad, excused


def run_screen_job(backend, chain, shots, rounds=SCREEN_ROUNDS):
    """在真機上跑 |0>_L、|1>_L 的短 memory，等結果，回傳 [z0, z1]。會用到 QPU 時間。"""
    from qiskit_ibm_runtime import SamplerV2

    from qpu_soft_qec.jobs import paper_experiment as pe

    d = (len(chain) + 1) // 2
    circuits = []
    for logical in (0, 1):
        from qiskit.transpiler import generate_preset_pass_manager
        pm = generate_preset_pass_manager(backend=backend, optimization_level=0, initial_layout=chain)
        circuits.append(pm.run(pe.memory_circuit(d, rounds, logical)))
    job = SamplerV2(mode=backend).run([(c, None, shots) for c in circuits])
    print(f"  篩檢 job {job.job_id()} 已送出，等待結果 ...", flush=True)
    t0 = time.time()
    result = job.result()
    print(f"  完成 ({(time.time() - t0) / 60:.1f} 分鐘)")
    out = []
    for logical, pub in enumerate(result):
        bits = lambda name: getattr(pub.data, name).to_bool_array(order="little")
        syn = np.stack([bits(f"syn_{r}") for r in range(rounds)], 1)
        out.append(measurements(syn, bits("data"), logical))
    return out


def screened_chain(pick, backend_name, data_dir, distance, run, exclude=(), max_iters=4,
                   factor=2.0, floor=0.03, rounds=SCREEN_ROUNDS):
    """pick(exclude, prefer, seeds) -> chain；run(chain) -> [z0, z1]。重複篩檢直到鏈上沒有壞 qubit。

    重選時沿用已篩過的好 qubit (prefer) 並從上一條鏈的片段開始修補 (seeds)；
    門檻的基準是目前篩過最乾淨那條鏈的中位數，不會因為換到整片都差的區域而放寬。
    """
    exclude, screened, good, ref, seeds = set(exclude), set(), set(), None, []
    for it in range(1, max_iters + 1):
        chain = pick(exclude, good, seeds)
        new = [q for q in chain if q not in screened]
        if not new:
            print(f"篩檢第 {it} 輪：鏈上的 qubit 都已篩過，沒有壞的")
            return chain, exclude
        print(f"篩檢第 {it} 輪：{len(new)} 顆還沒篩過，在 {len(chain)} 顆的鏈上跑 {rounds} 輪 QEC")
        stats = [screen_stats(z, distance, rounds) for z in run(chain)]
        med = medians(stats)
        ref = med if ref is None else {k: min(ref[k], med[k]) for k in med}
        bad, excused = flag_bad(stats, chain, factor, floor, ref)
        screened |= set(chain) - excused
        good |= set(chain) - excused - set(bad)
        seeds = [chain]
        print("  hard flip/輪 (ancilla):", " ".join(f"{q}:{v:.1%}" for q, v in
                                                 zip(chain[1::2], np.max([s["hard"] for s in stats], 0))))
        for q in sorted(excused):
            print(f"  {q} 的 hard flip 偏高，但緊鄰壞 data qubit，先保留、之後重測")
        if not bad:
            print("  沒有壞 qubit，採用這條鏈")
            return chain, exclude
        for q, why in sorted(bad.items()):
            print(f"  排除 {q}: " + "；".join(why))
        save_blacklist(data_dir, backend_name, bad)
        exclude |= set(bad)
    raise RuntimeError(f"篩檢 {max_iters} 輪後仍有壞 qubit；加大 --screen-iters 或放寬 --screen-floor。"
                       f"已篩出的壞 qubit 已存檔，下次會自動排除，可以直接再跑一次")
