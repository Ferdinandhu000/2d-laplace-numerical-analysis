function [lambda_A, info] = laplace_eigs_kronecker(n, tol, max_sweeps)
%LAPLACE_EIGS_KRONECKER Compute 2D Laplace eigenvalues via Kronecker Jacobi.
%
%   [lambda_A, info] = laplace_eigs_kronecker(n, tol, max_sweeps) exploits
%   A = kron(I_n, T_n) + kron(T_n, I_n): computes eigenvalues mu_1,...,mu_n
%   of the 1D tridiagonal matrix T_n via jacobi_eig, then forms all pairwise
%   sums lambda_{j,k} = mu_j + mu_k.

    if nargin < 2 || isempty(tol)
        tol = 1e-12;
    end
    if nargin < 3 || isempty(max_sweeps)
        max_sweeps = 100;
    end

    t0 = tic;
    n = double(n);
    e = ones(n, 1);
    T_n = full(spdiags([-e, 2 * e, -e], [-1, 0, 1], n, n));
    [mu, tn_info] = jacobi_eig(T_n, tol, max_sweeps);
    lambda_A = sort(reshape(mu + mu.', [], 1), 'ascend');
    total_time = toc(t0);

    info = struct( ...
        'time', total_time, ...
        'cond2', lambda_A(end) / lambda_A(1), ...
        'tn_info', tn_info, ...
        'mu', mu, ...
        'sweeps', tn_info.sweeps, ...
        'rotations', tn_info.rotations, ...
        'converged', tn_info.converged);
end
