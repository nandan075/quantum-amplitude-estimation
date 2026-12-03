"""
Comprehensive Unit and Integration Test Suite
=============================================
Course Project: Quantum Amplitude Estimation for Probability Estimation

Validates:
  1. State preparation operator A and encoded probability p = sin^2(theta).
  2. Grover operator Q, oracle S_chi, phase behavior, and eigenvalues exp(+/- i * 2*theta).
  3. Inverse QFT, bit-reversal, and exact dyadic phase recovery.
  4. Probability recovery formula and conjugate eigenphase invariance.
  5. Boundary probabilities and extreme values.
  6. Classical Monte Carlo sample counts (Hoeffding bound) and empirical execution.
  7. Exact query accounting (single-run vs total simulator queries).
  8. Seed reproducibility across runs.
"""

import os
import sys
import unittest
import numpy as np

# Ensure code directory is in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator, Statevector
from qiskit_aer import AerSimulator

from classical_monte_carlo import ClassicalMonteCarlo
from quantum_amplitude_estimation import StandardQuantumAmplitudeEstimation


class TestQuantumAmplitudeEstimation(unittest.TestCase):
    """Test suite for QAE circuit mathematics, operators, and accounting."""

    def setUp(self):
        self.p_true = 0.30
        self.qae = StandardQuantumAmplitudeEstimation(p_true=self.p_true, seed=42)
        self.sim = AerSimulator()

    def test_state_preparation_amplitudes(self):
        """Verify state preparation A|0> produces cos(theta)|0> + sin(theta)|1> with sin^2(theta)=p."""
        for p in [0.05, 0.10, 0.30, 0.50, 0.70, 0.90]:
            qae_p = StandardQuantumAmplitudeEstimation(p_true=p)
            circ = qae_p.build_state_preparation_circuit()
            sv = Statevector.from_instruction(circ)
            # Objective qubit |0> amplitude = cos(theta), |1> amplitude = sin(theta)
            prob_0 = np.abs(sv.data[0]) ** 2
            prob_1 = np.abs(sv.data[1]) ** 2
            self.assertAlmostEqual(prob_1, p, places=7, msg=f"Encoded probability failed for p={p}")
            self.assertAlmostEqual(prob_0, 1.0 - p, places=7, msg=f"Complementary prob failed for p={p}")

    def test_grover_operator_matrix_and_eigenvalues(self):
        """Verify Grover operator Q has exact eigenvalues exp(+/- i * 2*theta)."""
        theta = self.qae.theta
        q_circ = self.qae.build_grover_operator()
        q_op = Operator(q_circ)
        q_mat = q_op.data

        # Q must be unitary: Q^dagger * Q = I
        identity = np.eye(2, dtype=complex)
        np.testing.assert_allclose(q_mat.conj().T @ q_mat, identity, atol=1e-10)

        # Expected 2D plane rotation matrix: [[cos(2*theta), -sin(2*theta)], [sin(2*theta), cos(2*theta)]]
        cos_2theta = np.cos(2.0 * theta)
        sin_2theta = np.sin(2.0 * theta)
        expected_mat = np.array([
            [cos_2theta, -sin_2theta],
            [sin_2theta,  cos_2theta]
        ], dtype=complex)
        np.testing.assert_allclose(q_mat, expected_mat, atol=1e-10)

        # Eigenvalues must be exp(+/- i * 2*theta)
        eigvals = np.linalg.eigvals(q_mat)
        expected_eigvals = np.array([np.exp(1j * 2.0 * theta), np.exp(-1j * 2.0 * theta)])
        # Sort by imaginary part for stable comparison
        eigvals_sorted = sorted(eigvals, key=lambda x: np.imag(x))
        expected_sorted = sorted(expected_eigvals, key=lambda x: np.imag(x))
        np.testing.assert_allclose(eigvals_sorted, expected_sorted, atol=1e-10)

    def test_iqft_unitarity(self):
        """Verify that the Inverse Quantum Fourier Transform circuit is strictly unitary."""
        for num_qubits in [2, 3, 4, 5]:
            iqft_circ = StandardQuantumAmplitudeEstimation.build_iqft_circuit(num_qubits)
            op = Operator(iqft_circ)
            mat = op.data
            dim = 2 ** num_qubits
            identity = np.eye(dim, dtype=complex)
            np.testing.assert_allclose(mat.conj().T @ mat, identity, atol=1e-10)

    def test_exact_dyadic_phase_recovery_and_bit_order(self):
        """
        Verify end-to-end QPE with an exact dyadic eigenphase.
        If theta = pi / 8, then p = sin^2(pi/8) = (2 - sqrt(2))/4 ~ 0.1464466.
        For m = 4 evaluation qubits (grid size 16):
          phi = theta / pi = 1/8 = 2/16  ==> y = 2 ('0010')
          Conjugate branch = 1 - 1/8 = 14/16 ==> y = 14 ('1110')
        This tests that bit-reversal in IQFT and measurement registers are correctly aligned.
        """
        p_dyadic = float(np.sin(np.pi / 8.0) ** 2)
        qae_dyadic = StandardQuantumAmplitudeEstimation(p_true=p_dyadic)
        qc = qae_dyadic.build_qae_circuit(eval_qubits=4)

        t_qc = transpile(qc, self.sim, seed_transpiler=42)
        counts = self.sim.run(t_qc, shots=1000, seed_simulator=42).result().get_counts()

        # All measurement outcomes must be ONLY '0010' (y=2) and '1110' (y=14)
        for bitstring, count in counts.items():
            val = int(bitstring, 2)
            self.assertIn(val, [2, 14], f"Unexpected measurement bitstring '{bitstring}' (integer {val})")
            p_est = np.sin(np.pi * val / 16.0) ** 2
            self.assertAlmostEqual(p_est, p_dyadic, places=7)

    def test_conjugate_phase_invariance(self):
        """Verify that sin^2(pi * y / 2^m) == sin^2(pi * (2^m - y) / 2^m) for all integers y."""
        m = 5
        n_grid = 2 ** m
        for y in range(n_grid):
            p1 = np.sin(np.pi * y / n_grid) ** 2
            p2 = np.sin(np.pi * (n_grid - y) / n_grid) ** 2
            self.assertAlmostEqual(p1, p2, places=12)

    def test_evaluation_qubit_selection(self):
        """Verify the calculation of required evaluation register size m for target epsilons."""
        # For eps = 0.10: m = ceil(log2(pi / 0.20)) = 4
        self.assertEqual(StandardQuantumAmplitudeEstimation.calculate_required_evaluation_qubits(0.10), 4)
        # For eps = 0.05: m = ceil(log2(pi / 0.10)) = 5
        self.assertEqual(StandardQuantumAmplitudeEstimation.calculate_required_evaluation_qubits(0.05), 5)
        # For eps = 0.025: m = ceil(log2(pi / 0.05)) = 6
        self.assertEqual(StandardQuantumAmplitudeEstimation.calculate_required_evaluation_qubits(0.025), 6)
        # For eps = 0.01: m = ceil(log2(pi / 0.02)) = 8
        self.assertEqual(StandardQuantumAmplitudeEstimation.calculate_required_evaluation_qubits(0.01), 8)

    def test_query_accounting(self):
        """Verify oracle query counting formula sum_{j=0}^{m-1} 2^j = 2^m - 1."""
        for m in [3, 4, 5, 6, 8]:
            expected_queries = (2 ** m) - 1
            calculated = StandardQuantumAmplitudeEstimation.calculate_oracle_queries(m)
            self.assertEqual(calculated, expected_queries)

    def test_boundary_probabilities(self):
        """Verify QAE behaves appropriately near boundary probabilities."""
        # Probability near 0: p = 0.01
        qae_low = StandardQuantumAmplitudeEstimation(p_true=0.01)
        res_low = qae_low.estimate(eval_qubits=6, shots=512, seed=42)
        self.assertLess(res_low.absolute_error, 0.05)

        # Probability near 1: p = 0.95
        qae_high = StandardQuantumAmplitudeEstimation(p_true=0.95)
        res_high = qae_high.estimate(eval_qubits=6, shots=512, seed=42)
        self.assertLess(res_high.absolute_error, 0.05)


class TestClassicalMonteCarlo(unittest.TestCase):
    """Test suite for Classical Monte Carlo estimation and Hoeffding bounds."""

    def setUp(self):
        self.p_true = 0.30
        self.cmc = ClassicalMonteCarlo(p_true=self.p_true, seed=42)

    def test_hoeffding_sample_count_calculation(self):
        """Verify exact sample counts derived from Hoeffding's inequality at 95% confidence."""
        # N >= ceil(ln(2 / 0.05) / (2 * eps^2))
        expected_samples = {
            0.10: 185,
            0.05: 738,
            0.025: 2952,
            0.01: 18445,
        }
        for eps, expected_n in expected_samples.items():
            n_calc = self.cmc.calculate_required_samples(eps, confidence_level=0.95, bound_type="hoeffding")
            self.assertEqual(n_calc, expected_n, f"Sample count mismatch for eps={eps}")

    def test_monte_carlo_execution_and_accuracy(self):
        """Verify that classical sampling runs and produces estimates close to true p."""
        n_samples = 20000
        res = self.cmc.run_trial(sample_count=n_samples, target_epsilon=0.02, seed=42)
        self.assertEqual(res.sample_count, n_samples)
        self.assertAlmostEqual(res.estimated_probability, self.p_true, delta=0.02)
        self.assertEqual(res.status, "PASSED")

    def test_reproducibility_with_seed(self):
        """Verify that runs with identical seeds produce identical results."""
        res1 = self.cmc.run_trial(sample_count=1000, seed=12345)
        res2 = self.cmc.run_trial(sample_count=1000, seed=12345)
        self.assertEqual(res1.estimated_probability, res2.estimated_probability)
        self.assertEqual(res1.success_count, res2.success_count)


if __name__ == "__main__":
    unittest.main()
