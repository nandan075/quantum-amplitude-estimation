# Quantum Amplitude Estimation for Probability Estimation

A comparative implementation and benchmark of **Classical Monte Carlo** vs. **Standard Quantum Amplitude Estimation (QAE)** (Brassard et al., 2002) for estimating an unknown Bernoulli parameter $p = 0.30$ across target additive precisions $\varepsilon \in \{0.10, 0.05, 0.025, 0.01\}$.

## Overview & Methods

1. **Classical Monte Carlo Estimation**
   - Evaluates independent Bernoulli trials with sample size $N_c$ determined by Hoeffding's inequality for $95\%$ confidence ($\delta = 0.05$):
     $$N_c = \left\lceil \frac{\ln(2 / \delta)}{2 \varepsilon^2} \right\rceil$$
   - Theoretical sample complexity: $\mathcal{O}(1 / \varepsilon^2)$.

2. **Standard Quantum Amplitude Estimation (QAE)**
   - Constructs a canonical Quantum Phase Estimation (QPE) circuit with $m$ evaluation qubits and $1$ objective qubit:
     - **State preparation operator** $A$: $A|0\rangle = \cos(\theta)|0\rangle + \sin(\theta)|1\rangle$, where $p = \sin^2(\theta)$.
     - **Grover rotation operator** $Q = -A S_0 A^\dagger S_\chi$.
     - **Controlled Grover powers** $Q^{2^j}$ for $j \in \{0, \dots, m - 1\}$.
     - **Exact Inverse Quantum Fourier Transform (IQFT)** with bit-reversal swap network.
   - Executed on the **Qiskit Aer** simulator with $2{,}048$ shots per experiment.
   - Recovers the probability estimate from the modal measured integer $y \in \{0, \dots, 2^m - 1\}$:
     $$\hat{p} = \sin^2\left(\frac{\pi y}{2^m}\right)$$
   - Theoretical oracle-query complexity per circuit execution: $2^m - 1 = \mathcal{O}(1 / \varepsilon)$.

## Experimental Design & Resource Accounting

- **True probability:** $p = 0.30$ ($\theta \approx 0.5796\text{ rad}$)
- **Target precisions:** $\varepsilon \in \{0.10, 0.05, 0.025, 0.01\}$
- **Repetitions:** $5$ independent trials per setting (seeds `42 + rep_index`)
- **Dataset:** $2\text{ methods} \times 4\text{ precisions} \times 5\text{ trials} = 40\text{ runs}$

| Target $\varepsilon$ | Classical Samples ($N_c$) | QAE Eval Qubits ($m$) | QAE Queries / Execution ($2^m - 1$) | Single-Run Query Reduction | QAE Total Queries ($2{,}048$ shots) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0.100` | 185 | 4 | 15 | 12.3x | 30,720 |
| `0.050` | 738 | 5 | 31 | 23.8x | 63,488 |
| `0.025` | 2,952 | 6 | 63 | 46.9x | 129,024 |
| `0.010` | 18,445 | 8 | 255 | 72.3x | 522,240 |

> **Note on Theoretical vs. Simulator Accounting:**
> In a single theoretical circuit execution, QAE achieves a **72.3x** query reduction over Classical Monte Carlo at $\varepsilon = 0.01$ ($255$ queries vs. $18{,}445$ samples). Across $2{,}048$ simulator shots, the total simulated query count is $522{,}240$. Executing $2{,}048$ shots does not guarantee that the modal estimator meets every target $\varepsilon$ under non-dyadic phases, and classical CPU simulator runtime does not represent quantum hardware wall-clock speedup.

## Repository Structure

```text
.
├── README.md
├── .gitignore
├── description.pdf                   # Complete mathematical & experimental report (with circuit diagrams)
├── code/
│   ├── classical_monte_carlo.py      # Classical Monte Carlo probability estimation
│   ├── quantum_amplitude_estimation.py # Standard QAE circuit and modal estimator
│   ├── run_experiments.py            # Automated experiment pipeline (40 runs, plots, PDFs)
│   ├── generate_circuit_diagrams.py  # Qiskit circuit diagram generator
│   ├── utils.py                      # Plotting and ReportLab PDF generation utilities
│   ├── requirements.txt              # Python dependencies
│   └── test_all.py                   # Unit & integration test suite (11 tests)
└── results/
    ├── results.csv                   # Raw experimental records (40 rows)
    ├── experiment_summary.txt        # Text summary table and scaling analysis
    ├── results_summary.pdf           # Visual results summary PDF
    ├── complexity_comparison.png     # Theoretical scaling: O(1/eps^2) vs O(1/eps)
    ├── estimation_error.png          # Observed estimation error across target epsilons
    ├── query_comparison.png          # Query resource comparison
    ├── circuit_state_prep.png        # State Preparation Operator A
    ├── circuit_grover_operator.png   # Grover Operator Q
    ├── circuit_iqft.png              # Inverse Quantum Fourier Transform (4 qubits)
    └── circuit_full_qae.png          # Complete QAE circuit (m = 4)
```

## Getting Started

### Prerequisites

- Python 3.10+
- Packages listed in [`code/requirements.txt`](code/requirements.txt): `qiskit>=1.0.0`, `qiskit-aer`, `numpy`, `pandas`, `matplotlib`, `reportlab`, `scipy` (plus `pytest` for running the test suite)

### Installation & Usage

```bash
# 1. Install dependencies
python -m pip install -r code/requirements.txt

# 2. Run the unit and integration test suite
python -m pytest code/test_all.py -v

# 3. Run the full experiment pipeline and regenerate plots/reports
python code/run_experiments.py
```

## Reports & Visuals

- Full mathematical & experimental report: [`description.pdf`](description.pdf)
- Executive results summary: [`results/results_summary.pdf`](results/results_summary.pdf)
