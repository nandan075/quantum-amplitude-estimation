"""
Standard Quantum Amplitude Estimation (QAE) Implementation
===========================================================
Course Project: Quantum Amplitude Estimation for Probability Estimation

Description:
  Implements standard Quantum Amplitude Estimation (Brassard et al., 2002) using
  Quantum Phase Estimation (QPE) and the inverse Quantum Fourier Transform (IQFT).
  The implementation constructs the full state-preparation operator A, the good-state
  marking oracle S_chi, the zero-reflection operator S_0, and the Grover operator Q.
  Demonstrates the theoretical quadratic improvement in query complexity O(1/epsilon).
"""

from dataclasses import dataclass
import time
from typing import Optional, Dict, Any, List, Tuple
import numpy as np

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit_aer import AerSimulator


# CODE: Stores all important metrics produced by one QAE experiment.
# EXPLAIN: A dataclass keeps the result organized so it can be printed or exported to CSV.
@dataclass
class QuantumEstimationResult:
    """Structured container for Quantum Amplitude Estimation results."""
    method: str
    true_probability: float
    target_epsilon: Optional[float]
    estimated_probability: float
    absolute_error: float
    single_run_oracle_queries: int       # 2^m - 1 queries per QPE execution
    total_simulated_oracle_queries: int  # shots * (2^m - 1)
    eval_qubit_count: int               # m
    qubit_count: int                    # m + state_qubits
    circuit_depth: int
    gate_count: int
    shot_count: int
    execution_time_seconds: float
    random_seed: Optional[int]
    top_measurement_bitstring: str
    measured_integer: int
    measured_phase: float
    measured_theta: float
    status: str
    estimator_type: str = "Modal Phase (S=2048 shots)"
    confidence_level: float = 0.999
    failure_probability_delta: float = 0.001

    # CODE: Converts the result object into a dictionary for CSV/data analysis.
    # EXPLAIN: Each key becomes a column name and each value becomes the recorded metric.
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to standard dictionary format for CSV export with honest resource accounting."""
        error_within = (self.absolute_error <= self.target_epsilon) if self.target_epsilon is not None else True
        return {
            "method": self.method,
            "estimator_type": self.estimator_type,
            "true_probability": self.true_probability,
            "target_epsilon": self.target_epsilon,
            "estimated_probability": self.estimated_probability,
            "absolute_error": self.absolute_error,
            "error_within_target": error_within,
            "classical_sample_count": None,
            "oracle_evaluations": self.total_simulated_oracle_queries,
            "confidence_level": self.confidence_level,
            "failure_probability_delta": self.failure_probability_delta,
            "qae_eval_qubits": self.eval_qubit_count,
            "quantum_oracle_query_count": self.single_run_oracle_queries,
            "qae_queries_per_execution": self.single_run_oracle_queries,
            "shot_count": self.shot_count,
            "total_simulated_oracle_queries": self.total_simulated_oracle_queries,
            "qubit_count": self.qubit_count,
            "circuit_depth": self.circuit_depth,
            "execution_time_seconds": self.execution_time_seconds,
            "random_seed": self.random_seed,
            "success_or_accuracy_status": self.status,
        }


class StandardQuantumAmplitudeEstimation:
    """
    Standard Quantum Amplitude Estimation using Quantum Phase Estimation.
    
    Mathematical Foundation:
      Let p in (0, 1) be the unknown probability.
      Define angle theta in (0, pi/2) such that p = sin^2(theta).
      
      State Preparation Operator A:
        A|0> = sqrt(1-p)|bad> + sqrt(p)|good>
             = cos(theta)|bad> + sin(theta)|good>
        On a single target qubit: A = Ry(2*theta).
        
      Oracle S_chi:
        Marks 'good' states with a -1 phase factor:
        S_chi = I - 2|good><good| (implemented as Z gate on target qubit).
        
      Zero Reflection S_0:
        Reflects about the all-zero state |0>:
        S_0 = I - 2|0><0| = -Z for 1 qubit.
        
      Grover Operator Q:
        Q = - A S_0 A^dagger S_chi = A (-S_0) A^dagger S_chi = (2|Psi><Psi| - I) S_chi.
        In the 2D subspace spanned by {|bad>, |good>}, Q acts as an exact rotation
        by 2*theta: Q = Ry(4*theta).
        Its eigenvalues are lambda_pm = exp(+/- i * 2*theta).
        
      Quantum Phase Estimation:
        Using an m-qubit evaluation register initialized in |+>^m, controlled-Q^(2^j)
        operations are applied.
        Applying the inverse Quantum Fourier Transform (IQFT) extracts the eigenphase
        phi in {theta/pi, 1 - theta/pi}.
        Measurement yields an integer y in {0, ..., 2^m - 1} with phase estimate
        phi_tilde = y / 2^m.
        
      Probability Recovery:
        theta_tilde = pi * min(phi_tilde, 1 - phi_tilde).
        p_hat = sin^2(theta_tilde) = sin^2(pi * y / 2^m).
        Notice that sin^2(pi * (1 - phi)) = sin^2(pi - pi*phi) = sin^2(pi*phi),
        so the estimator is completely invariant to eigenphase conjugate branching!
        
      Query Complexity:
        Each application of Q requires 1 oracle query to S_chi.
        For m evaluation qubits, the total queries in a single QPE run is:
          sum_{j=0}^{m-1} 2^j = 2^m - 1 = O(2^m).
        Since target accuracy epsilon requires 2^m ~ O(1/epsilon),
        the quantum query complexity is O(1/epsilon) -- a quadratic speedup over
        classical Monte Carlo's O(1/epsilon^2).
    """

    # CODE: Initializes the probability, corresponding angle, random seed, and simulator.
    # EXPLAIN: Since p = sin²(theta), we calculate theta = arcsin(sqrt(p)); Ry(2 theta)
    # prepares the state with good-state probability p.
    def __init__(self, p_true: float, seed: Optional[int] = None):
        if not (0.0 < p_true < 1.0):
            raise ValueError(f"True probability p must be in (0, 1), got {p_true}")
        self.p_true = float(p_true)
        self.theta = float(np.arcsin(np.sqrt(self.p_true)))
        self.seed = seed
        self.simulator = AerSimulator()

    # CODE: Chooses evaluation-register size m from the requested accuracy epsilon.
    # EXPLAIN: More evaluation qubits give finer phase resolution; the query count grows as 2^m.
    @staticmethod
    def calculate_required_evaluation_qubits(target_epsilon: float) -> int:
        """
        Determine the number of evaluation qubits m needed to achieve additive error <= epsilon.
        
        Since p = sin^2(theta), dp/dtheta = sin(2*theta) <= 1.
        Phase resolution with m qubits is Delta_phi = 1 / 2^m, so Delta_theta = pi / 2^m.
        Discretization error: Delta_p <= pi / 2^m.
        To guarantee Delta_p <= epsilon:
          2^m >= pi / epsilon ==> m >= ceil(log2(pi / epsilon)).
        Using symmetric rounding around grid centers: m >= ceil(log2(pi / (2*epsilon))).
        """
        if target_epsilon <= 0.0 or target_epsilon >= 1.0:
            raise ValueError(f"Epsilon must be in (0, 1), got {target_epsilon}")
        m = int(np.ceil(np.log2(np.pi / (2.0 * target_epsilon))))
        return max(m, 3)

    # CODE: Counts the logical oracle calls in one QPE execution.
    # EXPLAIN: Controlled powers use 1 + 2 + 4 + ... + 2^(m-1) = 2^m - 1 calls.
    @staticmethod
    def calculate_oracle_queries(eval_qubits: int) -> int:
        """
        Count logical oracle queries per single QPE execution:
        sum_{j=0}^{m-1} 2^j = 2^m - 1.
        """
        return (2 ** eval_qubits) - 1

    # CODE: Builds A = Ry(2 theta), preparing the good/bad state amplitudes.
    # EXPLAIN: After this rotation, the probability of measuring |1> (the good state) is p.
    def build_state_preparation_circuit(self) -> QuantumCircuit:
        """Construct the state preparation operator A on 1 objective qubit."""
        circ = QuantumCircuit(1, name="A")
        circ.ry(2.0 * self.theta, 0)
        return circ

    # CODE: Builds S_chi using a Z gate to flip the phase of |1>.
    # EXPLAIN: The oracle marks the good state by changing its sign; it does not measure it.
    def build_oracle_circuit(self) -> QuantumCircuit:
        """Construct the good-state marking oracle S_chi (phase flip on |1>)."""
        circ = QuantumCircuit(1, name="S_chi")
        circ.z(0)
        return circ

    # CODE: Combines the oracle and reflections to construct the Grover operator Q.
    # EXPLAIN: Q rotates the state by 2 theta in the good/bad-state plane.
    def build_grover_operator(self) -> QuantumCircuit:
        """
        Construct the explicit Grover operator Q = - A S_0 A^dagger S_chi.
        For a single objective qubit, -S_0 = 2|0><0| - I = Z.
        Thus Q = A Z A^dagger S_chi.
        """
        a_circ = self.build_state_preparation_circuit()
        s_chi = self.build_oracle_circuit()

        q_circ = QuantumCircuit(1, name="Q")
        # 1. Oracle marking good state: S_chi
        q_circ.append(s_chi.to_gate(), [0])
        # 2. Inverse state preparation: A^dagger
        q_circ.append(a_circ.inverse().to_gate(), [0])
        # 3. Reflection about zero: -S_0 = Z
        q_circ.z(0)
        # 4. State preparation: A
        q_circ.append(a_circ.to_gate(), [0])
        return q_circ

    # CODE: Constructs the inverse Quantum Fourier Transform for the evaluation register.
    # EXPLAIN: IQFT converts the phase information encoded by controlled-Q operations
    # into a measurement distribution that reveals the phase.
    @staticmethod
    def build_iqft_circuit(num_qubits: int) -> QuantumCircuit:
        """
        Construct an explicit Inverse Quantum Fourier Transform (IQFT) circuit.
        Decomposes cleanly into Hadamards, controlled-phase rotations, and SWAP gates.
        """
        circ = QuantumCircuit(num_qubits, name="IQFT")
        # Bit reversal via SWAPs
        for i in range(num_qubits // 2):
            circ.swap(i, num_qubits - 1 - i)
        # Controlled phase gates and Hadamards
        for i in range(num_qubits):
            for k in range(i):
                lam = -np.pi / (2 ** (i - k))
                circ.cp(lam, k, i)
            circ.h(i)
        return circ

    # CODE: Assembles the complete QAE circuit from state preparation through measurement.
    # EXPLAIN: The evaluation register stores phase information; the state qubit is the
    # objective register on which A and Q act.
    def build_qae_circuit(
        self,
        eval_qubits: int,
        use_compact_powers: bool = False
    ) -> QuantumCircuit:
        """
        Assemble the complete Standard QAE circuit.
        
        Args:
            eval_qubits: Number of qubits m in evaluation register.
            use_compact_powers: If True, uses synthesized CRy(4 * 2^j * theta) gates;
                                If False, uses explicit controlled-Q composite gates.
                                Both yield identical unitary operations and measurements.
        """
        qr_eval = QuantumRegister(eval_qubits, name="eval")
        qr_state = QuantumRegister(1, name="state")
        cr = ClassicalRegister(eval_qubits, name="meas")
        qc = QuantumCircuit(qr_eval, qr_state, cr)

        # CODE: Prepare the objective qubit using A.
        # EXPLAIN: This creates amplitudes sqrt(1-p) for bad and sqrt(p) for good.
        # 1. State preparation A on objective qubit
        a_circ = self.build_state_preparation_circuit()
        qc.append(a_circ.to_gate(), qr_state)

        # CODE: Put every evaluation qubit into an equal superposition.
        # EXPLAIN: This allows the register to collect information about the eigenphase.
        # 2. Hadamard transform on evaluation register
        qc.h(qr_eval)

        # CODE: Apply controlled powers Q^(1), Q^(2), Q^(4), ... .
        # EXPLAIN: Each evaluation qubit controls a power of Q; these operations encode
        # the eigenphase into the relative phases of the evaluation register.
        # 3. Controlled powers of Grover operator Q^(2^j)
        if use_compact_powers:
            for j in range(eval_qubits):
                angle = 4.0 * (2 ** j) * self.theta
                qc.cry(angle, qr_eval[j], qr_state[0])
        else:
            q_circ = self.build_grover_operator()
            ctrl_q = q_circ.to_gate(label="Q").control(1)
            for j in range(eval_qubits):
                for _ in range(2 ** j):
                    qc.append(ctrl_q, [qr_eval[j], qr_state[0]])

        # CODE: Apply IQFT only to the evaluation register.
        # EXPLAIN: IQFT turns the encoded phase into a distribution over binary outcomes.
        # 4. Inverse Quantum Fourier Transform on evaluation register
        iqft = self.build_iqft_circuit(eval_qubits)
        qc.append(iqft.to_gate(), qr_eval)

        # CODE: Measure the evaluation register to obtain the phase estimate y.
        # EXPLAIN: The measured bitstring is converted to an integer and then to a probability.
        # 5. Measurement of evaluation register
        qc.measure(qr_eval, cr)
        return qc

    # CODE: Runs the circuit on AerSimulator and converts measurements into an estimate.
    # EXPLAIN: This is the main execution function: build, transpile, simulate, process counts,
    # and calculate the final probability estimate.
    def estimate(
        self,
        eval_qubits: int,
        target_epsilon: Optional[float] = None,
        shots: int = 2048,
        seed: Optional[int] = None,
        use_compact_powers: bool = False
    ) -> QuantumEstimationResult:
        """
        Execute QAE circuit simulation and compute probability estimate.
        
        Args:
            eval_qubits: Register size m.
            target_epsilon: Target accuracy for benchmark tracking.
            shots: Number of measurement repetitions on Aer simulator.
            seed: RNG seed for simulator reproducibility.
            use_compact_powers: Compact vs explicit gate representation.
        """
        sim_seed = seed if seed is not None else self.seed
        
        # CODE: Create the full QAE circuit using the selected number of evaluation qubits.
        # EXPLAIN: m controls phase precision and the number of Grover-oracle queries.
        # Build circuit
        qc = self.build_qae_circuit(eval_qubits, use_compact_powers=use_compact_powers)
        t_start = time.perf_counter()
        
        # CODE: Translate the circuit into operations supported by the simulator.
        # EXPLAIN: Transpilation also lets us inspect circuit depth and gate count.
        # Transpile for simulator
        t_qc = transpile(qc, self.simulator, seed_transpiler=sim_seed)
        circuit_depth = t_qc.depth()
        gate_count = sum(t_qc.count_ops().values())
        
        # CODE: Execute the transpiled circuit for the requested number of shots.
        # EXPLAIN: A shot is one repeated circuit execution and measurement.
        # Run simulation
        job = self.simulator.run(t_qc, shots=shots, seed_simulator=sim_seed)
        result = job.result()
        elapsed_time = time.perf_counter() - t_start
        
        counts = result.get_counts()
        # CODE: Combine conjugate phase outcomes before selecting the most frequent folded phase.
        # EXPLAIN: QAE can return y and 2^m-y; both represent the same probability because
        # sin²(pi*y/2^m) = sin²(pi*(2^m-y)/2^m).
        # Find dominant measurement outcome:
        # Standard QAE produces measurements split between the conjugate eigenphases:
        # y ~ 2^m * (theta/pi) and (2^m - y) ~ 2^m * (1 - theta/pi).
        # Since sin^2(pi * y / 2^m) == sin^2(pi * (2^m - y) / 2^m), both branches yield
        # the identical probability amplitude. We aggregate counts by folded angle y_fold = min(y, 2^m - y).
        n_grid = 2 ** eval_qubits
        folded_counts: Dict[int, int] = {}
        for bitstring, count in counts.items():
            y_int = int(bitstring, 2)
            y_fold = min(y_int, n_grid - y_int)
            folded_counts[y_fold] = folded_counts.get(y_fold, 0) + count

        sorted_folded = sorted(folded_counts.items(), key=lambda item: item[1], reverse=True)
        top_y_fold, _ = sorted_folded[0]

        # Top raw bitstring for record keeping
        sorted_counts = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        top_bitstring, _ = sorted_counts[0]
        measured_int = int(top_bitstring, 2)

        # CODE: Convert the folded integer into phase, angle, and probability.
        # EXPLAIN: phase = y/2^m, theta = pi*phase, and p_hat = sin²(theta).
        # Measured phase phi in [0, 1) and recovered theta in [0, pi/2]
        phase_tilde = top_y_fold / n_grid
        theta_tilde = np.pi * phase_tilde
        p_hat = float(np.sin(np.pi * top_y_fold / n_grid) ** 2)
        abs_error = abs(p_hat - self.p_true)

        # CODE: Record oracle queries for one circuit run and across all shots.
        # EXPLAIN: Per-run queries are 2^m-1; multiplying by shots gives total simulated
        # oracle-query accounting across repeated executions.
        queries_single_run = self.calculate_oracle_queries(eval_qubits)
        queries_total = queries_single_run * shots

        status = "PASSED"
        if target_epsilon is not None and abs_error > target_epsilon:
            status = "EXCEEDED_TARGET_EPSILON"

        conf = 0.999 if shots >= 100 else float(8.0 / (np.pi ** 2))

        return QuantumEstimationResult(
            method="Standard_Quantum_Amplitude_Estimation",
            true_probability=self.p_true,
            target_epsilon=target_epsilon,
            estimated_probability=p_hat,
            absolute_error=abs_error,
            single_run_oracle_queries=queries_single_run,
            total_simulated_oracle_queries=queries_total,
            eval_qubit_count=eval_qubits,
            qubit_count=eval_qubits + 1,
            circuit_depth=circuit_depth,
            gate_count=gate_count,
            shot_count=shots,
            execution_time_seconds=float(elapsed_time),
            random_seed=sim_seed,
            top_measurement_bitstring=top_bitstring,
            measured_integer=measured_int,
            measured_phase=float(phase_tilde),
            measured_theta=float(theta_tilde),
            status=status,
            estimator_type=f"Modal Phase (S={shots} shots)",
            confidence_level=conf,
            failure_probability_delta=1.0 - conf,
        )

    # CODE: Runs the QAE circuit once (one shot) to show the single-run estimator.
    # EXPLAIN: The standard theoretical success probability is at least 8/pi², about 81.1%.
    def estimate_single_shot(
        self,
        eval_qubits: int,
        target_epsilon: Optional[float] = None,
        seed: Optional[int] = None,
        use_compact_powers: bool = False
    ) -> QuantumEstimationResult:
        """
        Execute a single-shot QAE run (shots=1).
        Theoretical oracle queries: 2^m - 1.
        Theoretical success probability: >= 8 / pi^2 ~ 0.811.
        """
        res = self.estimate(
            eval_qubits=eval_qubits,
            target_epsilon=target_epsilon,
            shots=1,
            seed=seed,
            use_compact_powers=use_compact_powers,
        )
        res.method = "Standard_QAE_Single_Shot"
        res.estimator_type = "Single-Shot QAE (S=1)"
        res.confidence_level = float(8.0 / (np.pi ** 2))
        res.failure_probability_delta = float(1.0 - res.confidence_level)
        return res

    # CODE: Repeats single-shot measurements and returns the median estimate.
    # EXPLAIN: Median amplification improves reliability by reducing the effect of an
    # unsuccessful individual run, at the cost of multiplying query usage by K.
    def estimate_median(
        self,
        eval_qubits: int,
        target_epsilon: Optional[float] = None,
        repetitions_K: int = 7,
        seed: Optional[int] = None,
        use_compact_powers: bool = False
    ) -> QuantumEstimationResult:
        """
        Execute median-amplified Standard QAE (Brassard et al. 2002, Section 4).
        Runs K independent single-shot executions and takes the median probability estimate.
        Total queries: K * (2^m - 1).
        Achieves >= 95% confidence (for K=7, binomial majority success >= 97.8%).
        """
        from scipy.stats import binom
        sim_seed = seed if seed is not None else self.seed
        qc = self.build_qae_circuit(eval_qubits, use_compact_powers=use_compact_powers)
        t_start = time.perf_counter()
        t_qc = transpile(qc, self.simulator, seed_transpiler=sim_seed)
        circuit_depth = t_qc.depth()
        gate_count = sum(t_qc.count_ops().values())

        job = self.simulator.run(t_qc, shots=repetitions_K, seed_simulator=sim_seed)
        result = job.result()
        elapsed_time = time.perf_counter() - t_start

        counts = result.get_counts()
        n_grid = 2 ** eval_qubits

        # Collect all individual estimates
        trial_estimates = []
        for bitstring, count in counts.items():
            y = int(bitstring, 2)
            p_y = float(np.sin(np.pi * y / n_grid) ** 2)
            trial_estimates.extend([p_y] * count)

        p_hat = float(np.median(trial_estimates))
        abs_error = abs(p_hat - self.p_true)

        queries_single_run = self.calculate_oracle_queries(eval_qubits)
        queries_total = queries_single_run * repetitions_K

        status = "PASSED"
        if target_epsilon is not None and abs_error > target_epsilon:
            status = "EXCEEDED_TARGET_EPSILON"

        top_bitstring = max(counts.items(), key=lambda x: x[1])[0]
        measured_int = int(top_bitstring, 2)
        phase_tilde = measured_int / n_grid
        theta_tilde = np.pi * min(phase_tilde, 1.0 - phase_tilde)

        conf = float(1.0 - binom.cdf(repetitions_K // 2, repetitions_K, 8.0 / (np.pi ** 2)))

        return QuantumEstimationResult(
            method="Standard_QAE_Median_Amplified",
            true_probability=self.p_true,
            target_epsilon=target_epsilon,
            estimated_probability=p_hat,
            absolute_error=abs_error,
            single_run_oracle_queries=queries_single_run,
            total_simulated_oracle_queries=queries_total,
            eval_qubit_count=eval_qubits,
            qubit_count=eval_qubits + 1,
            circuit_depth=circuit_depth,
            gate_count=gate_count,
            shot_count=repetitions_K,
            execution_time_seconds=float(elapsed_time),
            random_seed=sim_seed,
            top_measurement_bitstring=top_bitstring,
            measured_integer=measured_int,
            measured_phase=float(phase_tilde),
            measured_theta=float(theta_tilde),
            status=status,
            estimator_type=f"Median Amplification (K={repetitions_K} runs)",
            confidence_level=conf,
            failure_probability_delta=1.0 - conf,
        )

    # CODE: Automatically chooses m for epsilon, then calls the main estimate function.
    # EXPLAIN: This is a convenience method so the user specifies accuracy instead of m.
    def estimate_target_epsilon(
        self,
        target_epsilon: float,
        shots: int = 2048,
        seed: Optional[int] = None,
        use_compact_powers: bool = False
    ) -> QuantumEstimationResult:
        """
        Determines the required evaluation register size m and executes QAE.
        """
        m = self.calculate_required_evaluation_qubits(target_epsilon)
        return self.estimate(
            eval_qubits=m,
            target_epsilon=target_epsilon,
            shots=shots,
            seed=seed,
            use_compact_powers=use_compact_powers,
        )

    # CODE: Runs experiments for multiple epsilon values and repetitions.
    # EXPLAIN: Different seeds make runs reproducible while varying the sampled outcomes.
    def run_batch_experiments(
        self,
        target_epsilons: List[float],
        shots: int = 2048,
        repetitions: int = 5,
        base_seed: int = 42,
        use_compact_powers: bool = False
    ) -> List[QuantumEstimationResult]:
        """
        Execute multiple experimental repetitions across multiple target epsilons.
        """
        results = []
        for eps_idx, eps in enumerate(target_epsilons):
            for rep in range(repetitions):
                seed = base_seed + 1000 * eps_idx + rep
                res = self.estimate_target_epsilon(
                    target_epsilon=eps,
                    shots=shots,
                    seed=seed,
                    use_compact_powers=use_compact_powers,
                )
                results.append(res)
        return results


# CODE: This block runs only when this Python file is executed directly.
# EXPLAIN: Command-line arguments let us change p, epsilon, shots, seed, and m without
# editing the source code.
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Standard Quantum Amplitude Estimation")
    parser.add_argument("--true_p", type=float, default=0.30, help="True probability p in (0, 1)")
    parser.add_argument("--eps", type=float, default=0.05, help="Target epsilon error")
    parser.add_argument("--eval_qubits", type=int, default=None, help="Evaluation register size m")
    parser.add_argument("--shots", type=int, default=2048, help="Measurement shots")
    parser.add_argument("--seed", type=int, default=42, help="Simulator seed")
    parser.add_argument("--compact", action="store_true", help="Use compact power decomposition")
    args = parser.parse_args()

    print("=== Standard Quantum Amplitude Estimation Benchmark ===")
    print(f"True Probability p = {args.true_p}")
    print(f"Target Epsilon eps = {args.eps}")

    qae = StandardQuantumAmplitudeEstimation(p_true=args.true_p, seed=args.seed)
    m = args.eval_qubits if args.eval_qubits else qae.calculate_required_evaluation_qubits(args.eps)
    queries = qae.calculate_oracle_queries(m)
    print(f"Selected Evaluation Register: m = {m} qubits (Total Qubits: {m+1})")
    print(f"Oracle queries per single QPE run: 2^{m} - 1 = {queries} (O(1/eps))")

    result = qae.estimate(
        eval_qubits=m,
        target_epsilon=args.eps,
        shots=args.shots,
        seed=args.seed,
        use_compact_powers=args.compact,
    )
    print(f"Top measurement outcome: '{result.top_measurement_bitstring}' (y = {result.measured_integer})")
    print(f"Measured phase phi_tilde: {result.measured_phase:.6f}")
    print(f"Estimated Probability: {result.estimated_probability:.6f}")
    print(f"Absolute Error: {result.absolute_error:.6f}")
    print(f"Circuit Depth: {result.circuit_depth}, Total Gates: {result.gate_count}")
    print(f"Status: {result.status}")
    print(f"Runtime: {result.execution_time_seconds:.4f} seconds")
