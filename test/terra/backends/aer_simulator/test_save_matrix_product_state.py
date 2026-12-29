# This code is part of Qiskit.
#
# (C) Copyright IBM 2018, 2021.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""
AerSimulator Integration Tests for SaveMatrixProductState instruction
"""

from ddt import ddt
import math
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import Pauli, SparsePauliOp, Statevector, random_unitary
from qiskit.synthesis import SuzukiTrotter
from test.terra.backends.simulator_test_case import SimulatorTestCase, supported_methods


@ddt
class TestSaveMatrixProductStateTests(SimulatorTestCase):
    """SaveMatrixProductState instruction tests."""

    @supported_methods(["automatic", "matrix_product_state"])
    def test_save_matrix_product_state(self, method, device):
        """Test save matrix_product_state instruction"""
        backend = self.backend(method=method, device=device)

        # Target mps structure
        target_qreg = []
        target_qreg.append((np.array([[1, 0]], dtype=complex), np.array([[0, 1]], dtype=complex)))
        target_qreg.append(
            (np.array([[1], [0]], dtype=complex), np.array([[0], [1]], dtype=complex))
        )
        target_qreg.append((np.array([[1]], dtype=complex), np.array([[0]], dtype=complex)))

        target_lambda_reg = []
        target_lambda_reg.append(np.array([1 / math.sqrt(2)], dtype=float))
        target_lambda_reg.append(np.array([1], dtype=float))

        # Matrix product state test circuit
        circ = QuantumCircuit(3)
        circ.h(0)
        circ.cx(0, 1)

        # Add save to circuit
        label = "mps"
        circ.save_matrix_product_state(label=label)

        # Run
        shots = 10
        result = backend.run(transpile(circ, backend, optimization_level=0), shots=shots).result()
        self.assertTrue(result.success)
        simdata = result.data(0)
        self.assertIn(label, simdata)
        value = simdata[label]
        for val, target in zip(value[0], target_qreg):
            self.assertTrue(np.allclose(val, target))
        for val, target in zip(value[1], target_lambda_reg):
            self.assertTrue(np.allclose(val, target))

    @supported_methods(["automatic", "matrix_product_state"])
    def test_save_matrix_product_state_memory_limit(self, method, device):
        """Test save matrix_product_state instruction when max memory check is disabled"""
        backend = self.backend(
            method=method,
            device=device,
            matrix_product_state_max_bond_dimension=10,
            max_memory_mb=-1,  # Disable memory limit check
        )

        L = 100
        hamiltonian = SparsePauliOp.from_sparse_list([], num_qubits=L)
        for x in range(L - 1):
            hamiltonian += SparsePauliOp.from_sparse_list(
                [
                    ("XX", (x, x + 1), 1),
                    ("YY", (x, x + 1), 1),
                ],
                num_qubits=L,
            )
        qc = QuantumCircuit(L)
        qc.append(
            PauliEvolutionGate(hamiltonian, synthesis=SuzukiTrotter(reps=100)), qargs=qc.qubits
        )
        qc = qc.decompose()
        qc.save_matrix_product_state("mps")
        result = backend.run(qc).result().data(0)
        self.assertTrue("mps" in result)

    @supported_methods(["matrix_product_state"], [2, 4])
    def test_pauli_expectation_on_retained_mps(self, method, device, bond_dimension):
        """Local Pauli saves agree with direct contraction after truncation (#2320)."""
        backend = self.backend(
            method=method,
            device=device,
            matrix_product_state_max_bond_dimension=bond_dimension,
        )
        circuit = QuantumCircuit(4)
        for seed, qubits in ((314, [0, 1]), (273, [2, 3]), (162, [1, 2])):
            circuit.unitary(random_unitary(4, seed=seed), qubits)
        # Keep all saves after the truncating gate, even on its spectator qubits.
        circuit.barrier()
        for i in range(4):
            circuit.save_expectation_value(Pauli("Z"), [i], label=f"Z{i}")
        circuit.save_matrix_product_state(label="mps")

        result = backend.run(transpile(circuit, backend, optimization_level=0), shots=1).result()
        self.assertTrue(result.success)
        data = result.data(0)
        gammas, lambdas = data["mps"]
        self.assertEqual(len(lambdas[1]), bond_dimension)

        # Contract the returned tensors without assuming canonical exterior
        # environments. Qiskit indexes computational basis states little-endian.
        amplitudes = np.empty(16, dtype=complex)
        for basis in range(16):
            row = np.ones((1, 1), dtype=complex)
            for i, gamma in enumerate(gammas):
                row = row @ gamma[(basis >> i) & 1]
                if i < len(lambdas):
                    row = row * lambdas[i]
            amplitudes[basis] = row.item()
        retained = Statevector(amplitudes)
        self.assertAlmostEqual(np.linalg.norm(amplitudes), 1.0, places=10)
        for i in range(4):
            expected = retained.expectation_value(Pauli("Z"), qargs=[i]).real
            self.assertAlmostEqual(data[f"Z{i}"], expected, places=10)
