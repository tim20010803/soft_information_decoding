import truststore
truststore.inject_into_ssl()

from qiskit_ibm_runtime import QiskitRuntimeService

token = "KOs5i-9BDvv6Xy0QHIT3ICrIJc74Zx-5pLekfs5FF0f5"
instance = "crn:v1:bluemix:public:quantum-computing:us-east:a/9c2cf594b75f44cf9825dd17db642345:de4de3ef-183e-4155-9b9c-d1491d23b891::"

service = QiskitRuntimeService(
    channel="ibm_quantum_platform",
    token=token,
    instance=instance,
)

from qiskit.transpiler import generate_preset_pass_manager
from qpu_soft_qec.circuits.repetition_memory import make_repetition_memory

backend = service.backend("ibm_chicago")
physical_qubits = [86, 87, 97, 98, 99]

assert "measure_2" in backend.supported_instructions

circuit = make_repetition_memory(rounds=2)
pm = generate_preset_pass_manager(
    backend=backend,
    optimization_level=0,
    initial_layout=physical_qubits,
)
compiled = pm.run(circuit)

print("width:", compiled.num_qubits)
print("initial layout:", compiled.layout.initial_index_layout(filter_ancillas=True))
print("final layout:  ", compiled.layout.final_index_layout(filter_ancillas=True))
print("operations:", compiled.count_ops())
print("registers:", [(r.name, len(r)) for r in compiled.cregs])
