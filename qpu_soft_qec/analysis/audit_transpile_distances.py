"""離線檢查各 distance 的 backend transpilation；不提交 QPU job。"""

from collections import Counter

from qiskit.transpiler import generate_preset_pass_manager

from qpu_soft_qec.circuits.repetition_memory import make_repetition_memory
from qpu_soft_qec.config import BACKEND_NAME, physical_chain_for_distance
from qpu_soft_qec.ibm_connection import connect_to_ibm


ROUNDS_TO_CHECK = 5
DISTANCES = (3, 5, 7)


def main():
    service = connect_to_ibm()
    backend = service.backend(BACKEND_NAME)

    print("Backend:", BACKEND_NAME)
    print("Backend qubits:", backend.num_qubits)

    for distance in DISTANCES:
        physical_chain = physical_chain_for_distance(distance)
        circuit = make_repetition_memory(
            rounds=ROUNDS_TO_CHECK,
            distance=distance,
        )

        print(f"\n===== d={distance} =====")
        print("Requested physical chain:", physical_chain)

        pm = generate_preset_pass_manager(
            backend=backend,
            optimization_level=0,
            initial_layout=physical_chain,
        )
        compiled = pm.run(circuit)

        if compiled.layout is None:
            raise RuntimeError(f"d={distance}: transpiled circuit 沒有 layout 資訊")

        try:
            mapping = compiled.layout.initial_index_layout(filter_ancillas=True)
        except TypeError:
            # 若你安裝的 Qiskit 版本沒有 filter_ancillas 參數，
            # 印出 layout 物件，由輸出確認版本 API。
            mapping = compiled.layout.initial_index_layout()

        ops = compiled.count_ops()
        expected_measure2 = ROUNDS_TO_CHECK * (distance - 1)

        print("Virtual input qubit -> physical index:", list(mapping))
        print("Compiled width:", compiled.num_qubits)
        print("Compiled operations:", ops)
        print(
            "measure_2 count:",
            ops.get("measure_2", 0),
            "(expected:",
            expected_measure2,
            ")",
        )
        print("SWAP count:", ops.get("swap", 0))

        # 摘要列出轉譯後所有雙 qubit 指令涉及的 physical index。
        two_qubit_ops = Counter()
        for instruction in compiled.data:
            qubits = instruction.qubits
            if len(qubits) == 2:
                q0 = compiled.find_bit(qubits[0]).index
                q1 = compiled.find_bit(qubits[1]).index
                two_qubit_ops[
                    (instruction.operation.name, q0, q1)
                ] += 1

        print("Two-qubit instructions (operation, q0, q1) -> count:")
        for key, count in sorted(two_qubit_ops.items()):
            print(" ", key, "->", count)

        if ops.get("measure_2", 0) != expected_measure2:
            raise RuntimeError(
                f"d={distance}: transpile 後 measure_2 數量錯誤：{ops}"
            )


if __name__ == "__main__":
    main()
