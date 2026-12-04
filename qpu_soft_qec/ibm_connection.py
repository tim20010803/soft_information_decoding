"""IBM Quantum Platform 連線工具。"""

import truststore

# 必須在載入 Qiskit/Requests 相關套件之前執行。
truststore.inject_into_ssl()

from qiskit_ibm_runtime import QiskitRuntimeService  # noqa: E402


def connect_to_ibm() -> QiskitRuntimeService:
    token = "KOs5i-9BDvv6Xy0QHIT3ICrIJc74Zx-5pLekfs5FF0f5"
    instance = "crn:v1:bluemix:public:quantum-computing:us-east:a/9c2cf594b75f44cf9825dd17db642345:de4de3ef-183e-4155-9b9c-d1491d23b891::"

    return QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token=token,
        instance=instance,
    )
