import truststore
truststore.inject_into_ssl()

from getpass import getpass
from qiskit_ibm_runtime import QiskitRuntimeService

token = "KOs5i-9BDvv6Xy0QHIT3ICrIJc74Zx-5pLekfs5FF0f5"
instance = "crn:v1:bluemix:public:quantum-computing:us-east:a/9c2cf594b75f44cf9825dd17db642345:de4de3ef-183e-4155-9b9c-d1491d23b891::"

service = QiskitRuntimeService(
    channel="ibm_quantum_platform",
    token=token,
    instance=instance,
)

# service 已經用 QiskitRuntimeService 成功建立

dynamic_names = {
    b.name
    for b in service.backends(
        simulator=False,
        operational=True,
        dynamic_circuits=True,
    )
}

for name in [
    "ibm_boston",
    "ibm_chicago",
    "ibm_fez",
    "ibm_kingston",
    "ibm_marrakesh",
    "ibm_phoenix",
    "ibm_pittsburgh",
]:
    backend = service.backend(name)
    status = backend.status()
    instructions = set(getattr(backend, "supported_instructions", []))

    print(f"\n{name}")
    print("  operational:", status.operational)
    print("  pending jobs:", status.pending_jobs)
    print("  qubits:", backend.num_qubits)
    print("  processor:", getattr(backend, "processor_type", "unknown"))
    print("  dynamic circuits:", name in dynamic_names)
    print("  measure_2:", "measure_2" in instructions)
