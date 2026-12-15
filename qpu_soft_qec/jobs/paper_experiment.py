"""論文式實驗：校準與 QEC 放進同一個 job、兩種 logical state、一條長鏈拆子鏈。

    uv run python -m qpu_soft_qec.jobs.paper_experiment plan   --distance 21   # 只選鏈、編譯，不送出
    uv run python -m qpu_soft_qec.jobs.paper_experiment submit --distance 21   # 會使用 QPU 時間
    uv run python -m qpu_soft_qec.jobs.paper_experiment fetch  --distance 21

和原本 submit.py 的差別：
- 4 個校準 circuit 與 QEC circuit 同一個 job，IQ 漂移的時間只剩幾秒。
- 同時跑 |0>_L 與 |1>_L。只跑 |0>_L 時 data qubit 不會 T1 decay，失敗數少很多。
- 一條長鏈含有許多 d=3,5,7,... 子鏈，同樣 shots 可得到好幾倍樣本 (論文 App. E)。
"""

import argparse
import json
from pathlib import Path

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime.circuit import MidCircuitMeasure

from qpu_soft_qec.config import BACKEND_NAME

DATA = Path("qpu_soft_qec/data")
CAL_REGS = ("first", "second")


# ---------------------------------------------------------------- circuits
def memory_circuit(distance, rounds, logical):
    """no-reset ZZ repetition memory；logical=1 時 data 全部準備為 |1>。"""
    n = 2 * distance - 1
    data, anc = list(range(0, n, 2)), list(range(1, n, 2))
    syn = [ClassicalRegister(distance - 1, f"syn_{r}") for r in range(rounds)]
    out = ClassicalRegister(distance, "data")
    qc = QuantumCircuit(n, name=f"rep{distance}_T{rounds}_L{logical}")
    qc.add_register(*syn, out)
    if logical:
        qc.x(data)
    qc.barrier()
    for reg in syn:
        for j, a in enumerate(anc):
            qc.cx(data[j], a)
        for j, a in enumerate(anc):
            qc.cx(data[j + 1], a)
        qc.barrier()
        for j, a in enumerate(anc):
            qc.append(MidCircuitMeasure(), [a], [reg[j]])
        qc.barrier()
    qc.measure(data, out)
    return qc


def calibration_circuit(n, one, midcircuit):
    """準備 |0> 或 |1>，連續量兩次。"""
    regs = [ClassicalRegister(n, name) for name in CAL_REGS]
    qc = QuantumCircuit(n, name=f"cal_{'mid' if midcircuit else 'term'}_{int(one)}")
    qc.add_register(*regs)
    if one:
        qc.x(range(n))
    for reg in regs:
        qc.barrier()
        for q in range(n):
            if midcircuit:
                qc.append(MidCircuitMeasure(), [q], [reg[q]])
            else:
                qc.measure(q, reg[q])
    return qc


# ---------------------------------------------------------------- chain
def _error(target, op, qargs):
    props = target[op].get(qargs) if op in target.operation_names else None
    return None if props is None else props.error


def find_chain(backend, distance, max_cz=0.02, max_readout=0.05, tries=40, seed=0):
    """在 coupling map 上找 2d-1 顆 qubit 的 simple path，CZ + readout error 總和最小。"""
    t, rng = backend.target, np.random.default_rng(seed)
    length = 2 * distance - 1
    ro = {q: _error(t, "measure", (q,)) for q in range(backend.num_qubits)}
    good = {q for q, e in ro.items() if e is not None and e < max_readout}
    cost, nb = {}, {q: [] for q in good}
    for a, b in backend.coupling_map.get_edges():
        errs = [e for e in (_error(t, "cz", (a, b)), _error(t, "cz", (b, a))) if e is not None]
        if a in good and b in good and errs and min(errs) < max_cz:
            cost[a, b] = cost[b, a] = min(errs)
            if b not in nb[a]:
                nb[a].append(b)
                nb[b].append(a)
    total = lambda p: sum(cost[a, b] for a, b in zip(p, p[1:])) + sum(ro[q] for q in p)
    best, longest = None, 0
    for _ in range(tries):
        path = [int(rng.choice(sorted(good)))]
        for _ in range(20000):                     # 隨機延伸；卡住就 backbite 翻轉尾端
            if rng.random() < 0.5:
                path.reverse()
            end = path[-1]
            free = [q for q in nb[end] if q not in path]
            if free:                               # Warnsdorff：先走出口最少的
                path.append(min(free, key=lambda q: (sum(x not in path for x in nb[q]), rng.random())))
            elif nb[end]:
                i = path.index(int(rng.choice(nb[end])))
                path[i + 1:] = path[:i:-1]
            if len(path) >= length + 8:
                break
        longest = max(longest, len(path))
        for s in range(len(path) - length + 1):
            w = path[s:s + length]
            if best is None or total(w) < total(best):
                best = w[:]
    if best is None:
        raise RuntimeError(f"找不到 {length} 顆的鏈 (最長 {longest})；降低 --distance 或放寬門檻")
    return [int(q) for q in best]


# ---------------------------------------------------------------- job
def compile_all(backend, chain, rounds):
    d = (len(chain) + 1) // 2
    data, anc = chain[::2], chain[1::2]
    jobs = [(calibration_circuit(d, 0, False), data), (calibration_circuit(d, 1, False), data),
            (calibration_circuit(d - 1, 0, True), anc), (calibration_circuit(d - 1, 1, True), anc),
            (memory_circuit(d, rounds, 0), chain), (memory_circuit(d, rounds, 1), chain)]
    out = []
    for qc, layout in jobs:
        pm = generate_preset_pass_manager(backend=backend, optimization_level=0, initial_layout=layout)
        isa = pm.run(qc)
        ops = isa.count_ops()
        if ops.get("swap", 0) or ops.get("measure_2", 0) != qc.count_ops().get("measure_2", 0):
            raise RuntimeError(f"{qc.name} 編譯後多了 swap 或 measure_2 數量改變：{dict(ops)}")
        cx = qc.count_ops().get("cx", 0)
        if ops.get("cz", 0) != cx:
            raise RuntimeError(f"{qc.name}: cz={ops.get('cz', 0)}，預期 {cx} (鏈上有不相鄰的 qubit)")
        out.append(isa)
    return out


def manifest_path(d, rounds):
    return DATA / f"paper_d{d}_T{rounds}_job.json"


def prepare(args, backend):
    chain = args.chain or find_chain(backend, args.distance)
    if len(chain) != 2 * args.distance - 1:
        raise ValueError(f"--chain 要 {2 * args.distance - 1} 顆，收到 {len(chain)}")
    circuits = compile_all(backend, chain, args.rounds)
    print("backend  :", backend.name)
    print("chain    :", chain)
    copies = -(-args.cal_shots // args.shots)
    print("QEC shots:", args.shots, "x 2 states；校準:", copies, "copies x", args.shots,
          "=", copies * args.shots, "shots x 4 circuits")
    for d in (3, 5, 7, 9, 11, 15, 21):
        if d <= args.distance:
            print(f"  d={d:<2}: {2 * args.shots * (args.distance - d + 1):>8} samples "
                  f"({args.distance - d + 1} 條子鏈)")
    return chain, circuits


def submit(args, backend):
    from qiskit_ibm_runtime import SamplerV2
    if "measure_2" not in backend.target.operation_names:
        raise RuntimeError(f"{backend.name} 不支援 measure_2")
    path = manifest_path(args.distance, args.rounds)
    if path.exists() and not args.force:
        raise RuntimeError(f"{path} 已存在；要重新提交請加 --force")
    chain, circuits = prepare(args, backend)
    sampler = SamplerV2(mode=backend)
    sampler.options.execution.meas_type = "kerneled"
    # 同一個 job 的每個 pub 必須用相同 shots：校準 circuit 重複 copies 次來湊滿 cal_shots
    copies = -(-args.cal_shots // args.shots)
    pubs = [c for c in circuits[:4] for _ in range(copies)] + circuits[4:]
    job = sampler.run([(c, None, args.shots) for c in pubs])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(job_id=job.job_id(), backend=backend.name, chain=chain, rounds=args.rounds,
                                    shots=args.shots, cal_shots=args.cal_shots, cal_copies=copies), indent=1))
    print("submitted:", job.job_id(), "->", path)


def fetch(args, service):
    meta = json.loads(manifest_path(args.distance, args.rounds).read_text())
    job = service.job(meta["job_id"])
    status = getattr(job.status(), "name", str(job.status())).upper()
    print("job", meta["job_id"], status)
    if status == "DONE":
        save(job.result(), meta, f"paper_d{args.distance}_T{args.rounds}")


def save(result, meta, tag):
    chain, rounds, k = meta["chain"], meta["rounds"], meta.get("cal_copies", 1)
    pub = lambda i: 4 * k + (i - 4) if i >= 4 else i * k                   # 邏輯 circuit i -> 第一個 pub
    get = lambda i, name: np.concatenate([np.asarray(getattr(result[pub(i) + c].data, name))
                                          for c in range(1 if i >= 4 else k)])
    DATA.mkdir(parents=True, exist_ok=True)
    for name, i, qubits in (("terminal", 0, chain[::2]), ("mid", 2, chain[1::2])):
        np.savez_compressed(DATA / f"{tag}_{name}.npz", first0=get(i, "first"), second0=get(i, "second"),
                            first1=get(i + 1, "first"), second1=get(i + 1, "second"),
                            physical_qubits=np.array(qubits), job_id=meta["job_id"])
    for logical in (0, 1):
        i = 4 + logical
        np.savez_compressed(DATA / f"{tag}_L{logical}_iq.npz",
                            **{f"syn_{r}": get(i, f"syn_{r}") for r in range(rounds)}, data=get(i, "data"),
                            rounds=rounds, physical_qubits=np.array(chain), logical_state=logical,
                            job_id=meta["job_id"], backend=meta["backend"])
    base = f"qpu_soft_qec/data/{tag}"
    print("saved. 下一步：\nuv run python -m qpu_soft_qec.analysis.decode_fixed --no-old --distances 3 5 7 9 "
          f"--qec {base}_L0_iq.npz {base}_L1_iq.npz --terminal {base}_terminal.npz --mid {base}_mid.npz")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("plan", "submit", "fetch"))
    ap.add_argument("--distance", type=int, default=21, help="整條鏈的 distance (用 2d-1 顆 qubit)")
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--shots", type=int, default=1500, help="每個 logical state")
    ap.add_argument("--cal-shots", type=int, default=8192)
    ap.add_argument("--chain", type=int, nargs="+", help="自訂 physical qubits (data/ancilla 交錯)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.distance < 3 or args.distance % 2 == 0:
        ap.error("--distance 必須是 >= 3 的奇數")

    from qpu_soft_qec.ibm_connection import connect_to_ibm
    service = connect_to_ibm()
    if args.action == "fetch":
        return fetch(args, service)
    backend = service.backend(BACKEND_NAME)
    (prepare if args.action == "plan" else submit)(args, backend)


if __name__ == "__main__":
    main()
