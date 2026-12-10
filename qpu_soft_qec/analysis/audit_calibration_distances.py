"""離線建立及轉譯不同 distance 的讀出校準電路；不提交 QPU job。"""

from qiskit.transpiler import generate_preset_pass_manager

from qpu_soft_qec.ibm_connection import connect_to_ibm
from qpu_soft_qec.circuits.repetition_memory import make_repetition_memory
from qpu_soft_qec.config import BACKEND_NAME, physical_chain_for_distance
from qpu_soft_qec.jobs.readout_recalibration import (
    make_midcircuit_calibration,
    make_terminal_calibration,
)


def main():
    service = connect_to_ibm()
    backend = service.backend(BACKEND_NAME)

    for distance in (3, 5, 7):
        chain = physical_chain_for_distance(distance)
        data_qubits = chain[::2]
        ancilla_qubits = chain[1::2]

        terminal_circuits = [
            make_terminal_calibration(False, len(data_qubits)),
            make_terminal_calibration(True, len(data_qubits)),
        ]
        mid_circuits = [
            make_midcircuit_calibration(False, len(ancilla_qubits)),
            make_midcircuit_calibration(True, len(ancilla_qubits)),
        ]

        print(f"\n===== d={distance} calibration circuits =====")
        print("chain:", chain)
        print("data:", data_qubits)
        print("ancilla:", ancilla_qubits)

        for label, circuit, layout, expected_measure2 in [
            ("terminal |0>", terminal_circuits[0], data_qubits, 0),
            ("terminal |1>", terminal_circuits[1], data_qubits, 0),
            (
                "measure_2 |0>",
                mid_circuits[0],
                ancilla_qubits,
                2 * len(ancilla_qubits),
            ),
            (
                "measure_2 |1>",
                mid_circuits[1],
                ancilla_qubits,
                2 * len(ancilla_qubits),
            ),
        ]:
            pm = generate_preset_pass_manager(
                backend=backend,
                optimization_level=0,
                initial_layout=layout,
            )
            compiled = pm.run(circuit)
            ops = compiled.count_ops()

            if ops.get("measure_2", 0) != expected_measure2:
                raise ValueError(
                    f"d={distance} {label}: "
                    f"measure_2={ops.get('measure_2', 0)}, "
                    f"expected={expected_measure2}"
                )

            print(
                f"{label}: input_qubits={circuit.num_qubits}, "
                f"compiled_width={compiled.num_qubits}, "
                f"ops={ops}"
            )

        # 同時確認這個 distance 的 QEC 電路仍可建立。
        qec = make_repetition_memory(rounds=5, distance=distance)
        qec_ops = qec.count_ops()
        expected_qec_measure2 = 5 * (distance - 1)

        if qec_ops.get("measure_2", 0) != expected_qec_measure2:
            raise ValueError(
                f"d={distance} QEC measure_2 數量錯誤：{qec_ops}"
            )

        print(
            f"QEC: qubits={qec.num_qubits}, "
            f"measure_2={qec_ops.get('measure_2', 0)}, "
            f"expected={expected_qec_measure2}"
        )


if __name__ == "__main__":
    main()
