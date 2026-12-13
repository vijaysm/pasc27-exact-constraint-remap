"""Device aware source consistent projections for training and inference on GPU.

    y = z + D_T^-1 A^T G^-1 (x - A z),   G = A D_T^-1 A^T   (Proposition 3.4; with A = A2 this is P2)

A is any sparse aggregation (m source cells x n target cells): the piecewise constant A of the paper, or the
second order A2 of hoproj.py. The solve with G is wrapped in an autograd Function; G is symmetric, so the
backward pass is the same solve. Solvers:
  'lu'    scipy splu on the CPU (the original code path; data are moved to the CPU and back),
  'chol'  dense Cholesky factor of G on the device (exact; memory 8 m^2 bytes, fine up to m of about 40000),
  'cg'    Jacobi preconditioned conjugate gradients with sparse G on the device (for level 3, m = 98304 or 131072).
'auto' picks lu on CPU, chol on GPU when m <= 40000, else cg.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from xa_helpers import to_torch


class _Solve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, P):
        ctx.P = P
        return P.solve(r)

    @staticmethod
    def backward(ctx, g):
        return ctx.P.solve(g), None


class SparseProjector:
    def __init__(self, A, dT, device="cpu", solver="auto", cg_tol=1e-13, cg_maxiter=5000):
        A = sp.csr_matrix(A)
        self.m, self.n = A.shape
        dev = torch.device(device)
        if solver == "auto":
            solver = "lu" if dev.type == "cpu" else ("chol" if self.m <= 40000 else "cg")
        self.solver, self.dev, self.cg_tol, self.cg_maxiter = solver, dev, cg_tol, cg_maxiter
        Di = sp.diags(1.0 / np.asarray(dT, float).ravel())
        G = (A @ Di @ A.T).tocsr()
        self.A = to_torch(A).to(dev)
        self.AtD = to_torch((Di @ A.T).tocsr()).to(dev)
        self.last_iters = 0
        if solver == "lu":
            self.lu = spla.splu(G.tocsc())
        elif solver == "chol":
            self.L = torch.linalg.cholesky(torch.tensor(G.toarray(), dtype=torch.float64, device=dev))
        elif solver == "cg":
            self.G = to_torch(G).to(dev)
            self.dinv = torch.tensor(1.0 / G.diagonal(), dtype=torch.float64, device=dev)[:, None]
        else:
            raise ValueError(solver)

    # ---------------------------------------------------------------- G^-1 R for R [m, k]
    def solve(self, R):
        R = R.detach()
        if self.solver == "lu":
            return torch.from_numpy(self.lu.solve(R.cpu().numpy())).to(R.device)
        if self.solver == "chol":
            return torch.cholesky_solve(R, self.L)
        return self._pcg(R)

    def _pcg(self, B):
        X = torch.zeros_like(B); Rr = B.clone(); Z = self.dinv * Rr; P = Z.clone()
        rz = (Rr * Z).sum(0); bn = B.norm(dim=0).clamp_min(1e-300)
        for it in range(self.cg_maxiter):
            AP = torch.sparse.mm(self.G, P)
            alpha = rz / (P * AP).sum(0).clamp_min(1e-300)
            X += alpha * P; Rr -= alpha * AP
            if bool((Rr.norm(dim=0) <= self.cg_tol * bn).all()):
                break
            Z = self.dinv * Rr; rz_new = (Rr * Z).sum(0)
            P = Z + (rz_new / rz.clamp_min(1e-300)) * P; rz = rz_new
        else:
            raise RuntimeError(f"PCG did not converge in {self.cg_maxiter} iterations")
        self.last_iters = it + 1
        return X

    # ---------------------------------------------------------------- batched application
    def apply(self, Z, X):
        """Z [B, C, n], X [B, C, m] (float64, on the device). Differentiable in Z."""
        B, C = Z.shape[:2]
        Zf = Z.permute(2, 0, 1).reshape(self.n, B * C)
        R = X.permute(2, 0, 1).reshape(self.m, B * C) - torch.sparse.mm(self.A, Zf)
        Y = Zf + torch.sparse.mm(self.AtD, _Solve.apply(R, self))
        return Y.reshape(self.n, B, C).permute(1, 2, 0)

    def aggregate(self, Y):
        """A y for Y [B, C, n] -> [B, C, m] (consistency checks)."""
        B, C = Y.shape[:2]
        return torch.sparse.mm(self.A, Y.permute(2, 0, 1).reshape(self.n, B * C)).reshape(self.m, B, C).permute(1, 2, 0)
