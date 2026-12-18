function res = solve_jacobi(A, b, opts)
%SOLVE_JACOBI Solve A*u = b using the vectorized Jacobi iterative method.
%
%   res = solve_jacobi(A, b, opts) performs Jacobi updates
%       u^{(k+1)} = u^{(k)} + D^{-1} (b - A u^{(k)})
%   until ||b - A*u||_2 / ||b||_2 <= tol or iter == maxit.

    if nargin < 2
        error('solve_jacobi:NotEnoughInputs', 'Requires A and b.');
    end
    if nargin < 3 || isempty(opts)
        opts = struct();
    end

    N = size(A, 1);
    b = double(b(:));
    tol = get_opt(opts, 'tol', 1e-8);
    maxit = get_opt(opts, 'maxit', 200000);
    u = get_opt(opts, 'x0', zeros(N, 1));
    u = double(u(:));

    d = full(diag(A));
    if any(d == 0)
        error('solve_jacobi:ZeroDiagonal', 'Zero diagonal entry encountered.');
    end
    inv_d = 1 ./ d;

    denom = norm(b);
    if denom == 0
        denom = 1.0;
    end

    t_solve = tic;
    r = b - A * u;
    relres = norm(r) / denom;
    res_hist = zeros(maxit + 1, 1);
    res_hist(1) = relres;
    iter = 0;

    while relres > tol && iter < maxit
        u = u + r .* inv_d;
        iter = iter + 1;
        r = b - A * u;
        relres = norm(r) / denom;
        res_hist(iter + 1) = relres;
    end
    solve_time = toc(t_solve);

    res_hist = res_hist(1:iter + 1);
    relres = norm(b - A * u) / denom;
    res_hist(end) = relres;

    res = struct( ...
        'u', u, ...
        'iter', iter, ...
        'relres', relres, ...
        'res_hist', res_hist, ...
        'setup_time', 0, ...
        'solve_time', solve_time, ...
        'time', solve_time, ...
        'converged', relres <= tol, ...
        'nnz_factor', 0, ...
        'method', 'Jacobi');
end

function val = get_opt(opts, name, default_val)
    if isfield(opts, name) && ~isempty(opts.(name))
        val = opts.(name);
    else
        val = default_val;
    end
end
