
from dataclasses import dataclass
import time
from typing import Optional, Dict, Any, List
import numpy as np


@dataclass
class ClassicalEstimationResult:
    # CODE: Stores all the results of one Monte Carlo experiment.
    method: str
    true_probability: float
    target_epsilon: Optional[float]
    estimated_probability: float
    absolute_error: float
    sample_count: int
    success_count: int
    confidence_level: float
    theoretical_sample_bound: int
    execution_time_seconds: float
    random_seed: Optional[int]
    status: str
    estimator_type: str = "Bernoulli Sample Mean (Hoeffding)"

    def to_dict(self) -> Dict[str, Any]:
        # CODE: Converts the result into a dictionary for CSV export.
        error_within = (
            self.absolute_error <= self.target_epsilon
            if self.target_epsilon is not None else True
        )
        delta = 1.0 - self.confidence_level

        return {
            "method": self.method,
            "estimator_type": self.estimator_type,
            "true_probability": self.true_probability,
            "target_epsilon": self.target_epsilon,
            "estimated_probability": self.estimated_probability,
            "absolute_error": self.absolute_error,
            "error_within_target": error_within,
            "classical_sample_count": self.sample_count,
            "oracle_evaluations": self.sample_count,
            "confidence_level": self.confidence_level,
            "failure_probability_delta": delta,
            "qae_eval_qubits": None,
            "quantum_oracle_query_count": None,
            "qae_queries_per_execution": None,
            "shot_count": None,
            "total_simulated_oracle_queries": None,
            "qubit_count": None,
            "circuit_depth": None,
            "execution_time_seconds": self.execution_time_seconds,
            "random_seed": self.random_seed,
            "success_or_accuracy_status": self.status,
        }


class ClassicalMonteCarlo:

    def __init__(self, p_true: float, seed: Optional[int] = None):

        # EXPLAIN: Validate the true probability. It must be between 0 and 1.
        if not (0.0 < p_true < 1.0):
            raise ValueError(f"True probability p must be in (0, 1), got {p_true}")

        self.p_true = float(p_true)
        self.seed = seed

    @staticmethod
    def calculate_required_samples(
        epsilon: float,
        confidence_level: float = 0.95,
        p_prior: Optional[float] = None,
        bound_type: str = "hoeffding"
    ) -> int:

        # EXPLAIN: Validate epsilon and confidence before calculating samples.
        if epsilon <= 0.0 or epsilon >= 1.0:
            raise ValueError(f"Epsilon must be in (0, 1), got {epsilon}")

        if not (0.0 < confidence_level < 1.0):
            raise ValueError(f"Confidence level must be in (0, 1), got {confidence_level}")

        delta = 1.0 - confidence_level

        if bound_type.lower() == "hoeffding":

            # EXPLAIN: Hoeffding's inequality calculates the required samples
            # for the requested error tolerance and confidence level.
            n_req = int(
                np.ceil(np.log(2.0 / delta) / (2.0 * (epsilon ** 2)))
            )

        elif bound_type.lower() in ("clt", "normal"):

            # EXPLAIN: The CLT bound uses variance to estimate the sample requirement.
            from scipy.stats import norm

            z = norm.ppf(1.0 - delta / 2.0)
            variance_factor = (
                p_prior * (1.0 - p_prior)
                if p_prior is not None else 0.25
            )

            n_req = int(
                np.ceil((z ** 2) * variance_factor / (epsilon ** 2))
            )

        else:
            raise ValueError(
                f"Unknown bound_type '{bound_type}'. Choose 'hoeffding' or 'clt'."
            )

        return max(n_req, 1)

    def run_trial(
        self,
        sample_count: int,
        target_epsilon: Optional[float] = None,
        confidence_level: float = 0.95,
        seed: Optional[int] = None
    ) -> ClassicalEstimationResult:

        if sample_count <= 0:
            raise ValueError(f"Sample count must be positive, got {sample_count}")

        # EXPLAIN: Create a random number generator using the supplied seed.
        # A fixed seed makes the experiment reproducible.
        rng = np.random.default_rng(seed if seed is not None else self.seed)

        start_time = time.perf_counter()

        # EXPLAIN: Generate independent Bernoulli trials.
        # Each trial returns 1 (success) with probability p_true,
        # or 0 (failure) with probability 1 - p_true.
        trials = rng.binomial(n=1, p=self.p_true, size=sample_count)

        # EXPLAIN: Count how many trials resulted in success.
        success_count = int(np.sum(trials))

        elapsed_time = time.perf_counter() - start_time

        # EXPLAIN: Estimate probability using successes divided by total trials.
        p_hat = success_count / sample_count

        # EXPLAIN: Calculate the difference between estimated and true probability.
        abs_error = abs(p_hat - self.p_true)

        # EXPLAIN: Check whether the observed error satisfies epsilon.
        status = "PASSED"
        if target_epsilon is not None and abs_error > target_epsilon:
            status = "EXCEEDED_TARGET_EPSILON"

        # CODE: Calculate the theoretical sample bound for comparison.
        theo_bound = (
            self.calculate_required_samples(target_epsilon, confidence_level)
            if target_epsilon is not None
            else sample_count
        )

        # EXPLAIN: Return all experiment results in one structured object.
        return ClassicalEstimationResult(
            method="Classical_Monte_Carlo",
            true_probability=self.p_true,
            target_epsilon=target_epsilon,
            estimated_probability=float(p_hat),
            absolute_error=float(abs_error),
            sample_count=sample_count,
            success_count=success_count,
            confidence_level=confidence_level,
            theoretical_sample_bound=theo_bound,
            execution_time_seconds=float(elapsed_time),
            random_seed=seed,
            status=status,
        )

    def run_target_epsilon_experiment(
        self,
        target_epsilon: float,
        confidence_level: float = 0.95,
        bound_type: str = "hoeffding",
        seed: Optional[int] = None
    ) -> ClassicalEstimationResult:

        # EXPLAIN: First calculate how many samples are required,
        # then execute exactly that many Bernoulli trials.
        n_samples = self.calculate_required_samples(
            target_epsilon,
            confidence_level=confidence_level,
            p_prior=self.p_true,
            bound_type=bound_type
        )

        return self.run_trial(
            sample_count=n_samples,
            target_epsilon=target_epsilon,
            confidence_level=confidence_level,
            seed=seed,
        )

    def run_batch_experiments(
        self,
        target_epsilons: List[float],
        confidence_level: float = 0.95,
        repetitions: int = 5,
        base_seed: int = 42,
        bound_type: str = "hoeffding",
    ) -> List[ClassicalEstimationResult]:

        results = []

        # EXPLAIN: Run multiple repetitions for every epsilon value.
        for eps_idx, eps in enumerate(target_epsilons):
            for rep in range(repetitions):

                # CODE: Give each repetition a different but reproducible seed.
                seed = base_seed + 1000 * eps_idx + rep

                res = self.run_target_epsilon_experiment(
                    target_epsilon=eps,
                    confidence_level=confidence_level,
                    bound_type=bound_type,
                    seed=seed,
                )

                results.append(res)

        return results


if __name__ == "__main__":

    import argparse

    # CODE: Read experiment parameters from the terminal.
    parser = argparse.ArgumentParser(
        description="Classical Monte Carlo Probability Estimation"
    )

    parser.add_argument("--true_p", type=float, default=0.30)
    parser.add_argument("--eps", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    print("=== Classical Monte Carlo Estimation Benchmark ===")
    print(f"True Probability p = {args.true_p}")
    print(f"Target Epsilon eps = {args.eps}")

    cmc = ClassicalMonteCarlo(
        p_true=args.true_p,
        seed=args.seed
    )

    # EXPLAIN: Calculate the sample count using Hoeffding's inequality
    # with a 95% confidence level.
    n_samples = cmc.calculate_required_samples(
        args.eps,
        confidence_level=0.95,
        bound_type="hoeffding"
    )

    print(
        f"Required samples (Hoeffding 95%): "
        f"N = {n_samples:,} (O(1/eps^2))"
    )

    # EXPLAIN: Execute the trials using the calculated sample count.
    result = cmc.run_trial(
        sample_count=n_samples,
        target_epsilon=args.eps,
        seed=args.seed
    )

    print(f"Estimated p: {result.estimated_probability:.6f}")
    print(f"Absolute Error: {result.absolute_error:.6f}")
    print(f"Status: {result.status}")
    print(f"Runtime: {result.execution_time_seconds:.6f} seconds")
