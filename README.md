# 2D Laplace Equation: Linear Solvers and Jacobi Eigenvalues

MATLAB implementation for solving the 2D 5-point discrete Laplace system $Au = b$ ($b = (1,\dots,1)^T$, $n \in \{50, 60, 70, 80, 90, 100\}$) and computing its full eigenvalue spectrum via cyclic Jacobi's method.

## Directory Structure

```text
Matlab_code/
├── main.m                    # End-to-end verification, benchmarks, and figure export
├── build_laplace_2d.m        # Sparse Kronecker-sum matrix assembly A = I⊗T + T⊗I
├── solve_cholesky.m          # Natural-ordering sparse Cholesky (A = L*L')
├── solve_jacobi.m            # Vectorized Jacobi iterative solver
├── solve_gauss_seidel.m      # Sparse forward-sweep Gauss-Seidel solver
├── solve_cg.m                # Conjugate Gradient (CG) solver
├── solve_pcg.m               # Preconditioned CG (IC(0) and Diagonal)
├── jacobi_eig.m              # Cyclic Givens Jacobi symmetric eigensolver
├── laplace_eigs_kronecker.m  # 1D Kronecker-sum eigenvalue reduction
├── results/                  # Exported CSV summaries and MAT archive
└── figures/                  # Vector PDF figures embedded in the report
```

## Quick Start

From MATLAB, change directory to `Matlab_code/` and run:

```matlab
main
```
