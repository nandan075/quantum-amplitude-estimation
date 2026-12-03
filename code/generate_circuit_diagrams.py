"""
Generate Quantum Circuit Diagrams for description.pdf
=====================================================
Produces publication-quality circuit diagram images for:
  1. State Preparation Operator A (Ry gate)
  2. Grover Operator Q (S_chi, A^dagger, Z, A)
  3. Full QAE/QPE Circuit (m=4 eval qubits example)
  4. Inverse QFT Circuit (4 qubits)
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from quantum_amplitude_estimation import StandardQuantumAmplitudeEstimation


def generate_state_preparation_diagram(output_path: str):
    """Generate State Preparation A circuit diagram."""
    p_true = 0.30
    theta = float(np.arcsin(np.sqrt(p_true)))
    qc = QuantumCircuit(1, name="A")
    qc.ry(2.0 * theta, 0)
    
    fig = qc.draw(
        output="mpl",
        style={
            "backgroundcolor": "#FFFFFF",
            "textcolor": "#1A365D",
            "gatefacecolor": "#EBF8FF",
            "gatetextcolor": "#1A365D",
            "barrierfacecolor": "#CBD5E0",
        },
        plot_barriers=False,
        fold=-1,
    )
    fig.suptitle("State Preparation Operator A = Ry(2θ)", fontsize=12, fontweight="bold", color="#1A365D", y=1.02)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> Generated: {output_path}")


def generate_grover_operator_diagram(output_path: str):
    """Generate Grover Operator Q circuit diagram."""
    p_true = 0.30
    qae = StandardQuantumAmplitudeEstimation(p_true=p_true)
    q_circ = qae.build_grover_operator()
    
    # Decompose to show internals
    decomposed = q_circ.decompose()
    
    fig = decomposed.draw(
        output="mpl",
        style={
            "backgroundcolor": "#FFFFFF",
            "textcolor": "#1A365D",
            "gatefacecolor": "#EBF8FF",
            "gatetextcolor": "#1A365D",
        },
        plot_barriers=False,
        fold=-1,
    )
    fig.suptitle("Grover Operator Q = A · Z · A† · Sχ", fontsize=12, fontweight="bold", color="#1A365D", y=1.02)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> Generated: {output_path}")


def generate_iqft_diagram(output_path: str):
    """Generate IQFT circuit diagram for 4 qubits."""
    iqft = StandardQuantumAmplitudeEstimation.build_iqft_circuit(4)
    
    fig = iqft.draw(
        output="mpl",
        style={
            "backgroundcolor": "#FFFFFF",
            "textcolor": "#1A365D",
            "gatefacecolor": "#EBF8FF",
            "gatetextcolor": "#1A365D",
        },
        plot_barriers=False,
        fold=-1,
    )
    fig.suptitle("Inverse Quantum Fourier Transform (IQFT) — 4 Qubits", fontsize=12, fontweight="bold", color="#1A365D", y=1.02)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> Generated: {output_path}")


def generate_full_qae_diagram(output_path: str):
    """Generate the complete QAE circuit for m=4 evaluation qubits using compact representation."""
    p_true = 0.30
    theta = float(np.arcsin(np.sqrt(p_true)))
    
    # Build a high-level annotated circuit manually for clarity
    m = 4
    qr_eval = QuantumRegister(m, name="eval")
    qr_state = QuantumRegister(1, name="obj")
    cr = ClassicalRegister(m, name="meas")
    qc = QuantumCircuit(qr_eval, qr_state, cr)
    
    # State prep
    qc.ry(2.0 * theta, qr_state[0])
    qc.barrier()
    
    # Hadamard on eval register
    qc.h(qr_eval)
    qc.barrier()
    
    # Controlled-Q powers (using compact CRy representation)
    for j in range(m):
        angle = 4.0 * (2 ** j) * theta
        qc.cry(angle, qr_eval[j], qr_state[0])
    qc.barrier()
    
    # IQFT block (as a gate)
    iqft = StandardQuantumAmplitudeEstimation.build_iqft_circuit(m)
    qc.append(iqft.to_gate(), qr_eval)
    qc.barrier()
    
    # Measurement
    qc.measure(qr_eval, cr)
    
    fig = qc.draw(
        output="mpl",
        style={
            "backgroundcolor": "#FFFFFF",
            "textcolor": "#1A365D",
            "gatefacecolor": "#EBF8FF",
            "gatetextcolor": "#1A365D",
        },
        plot_barriers=True,
        fold=-1,
    )
    fig.suptitle(
        "Complete Standard QAE Circuit (m=4 eval qubits, 1 objective qubit)",
        fontsize=11, fontweight="bold", color="#1A365D", y=1.02,
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> Generated: {output_path}")


if __name__ == "__main__":
    results_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    print("Generating quantum circuit diagrams...")
    generate_state_preparation_diagram(os.path.join(results_dir, "circuit_state_prep.png"))
    generate_grover_operator_diagram(os.path.join(results_dir, "circuit_grover_operator.png"))
    generate_iqft_diagram(os.path.join(results_dir, "circuit_iqft.png"))
    generate_full_qae_diagram(os.path.join(results_dir, "circuit_full_qae.png"))
    print("All circuit diagrams generated successfully!")
