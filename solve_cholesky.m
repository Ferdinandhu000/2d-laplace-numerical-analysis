function res = solve_cholesky(A, b)
%SOLVE_CHOLESKY Solve SPD system A*u = b via natural-ordering Cholesky A = L*L'.
%
%   res = solve_cholesky(A, b) computes the sparse lower-triangular Cholesky
%   factor L satisfying L*L' = A, then solves L*y = b and L'*u = y.

    if nargin < 2
        error('solve_cholesky:NotEnoughInputs', 'Requires A and b.');
    end
    N = size(A, 1);
    b = double(b(:));
    if ~isa(A, 'double')
        A = double(A);
    end

    if ~issymmetric(A)
        res = struct('u', NaN(N, 1), 'iter', 0, 'relres', NaN, 'res_hist', NaN, ...
            'setup_time', 0, 'solve_time', 0, 'time', 0, 'converged', false, ...
            'nnz_factor', 0, 'L', sparse(N, N), 'method', 'Cholesky');
        return;
    end

    t_setup = tic;
    [L, flag] = chol(A, 'lower');
    setup_time = toc(t_setup);

    if flag ~= 0
        res = struct('u', NaN(N, 1), 'iter', 0, 'relres', NaN, 'res_hist', NaN, ...
            'setup_time', setup_time, 'solve_time', 0, 'time', setup_time, ...
            'converged', false, 'nnz_factor', 0, 'L', sparse(N, N), ...
            'method', 'Cholesky');
        return;
    end

    t_solve = tic;
    y = L \ b;
    u = L' \ y;
    solve_time = toc(t_solve);

    denom = norm(b);
    if denom == 0
        denom = 1.0;
    end
    relres = norm(b - A * u) / denom;

    res = struct( ...
        'u', u, ...
        'iter', 0, ...
        'relres', relres, ...
        'res_hist', relres, ...
        'setup_time', setup_time, ...
        'solve_time', solve_time, ...
        'time', setup_time + solve_time, ...
        'converged', true, ...
        'nnz_factor', nnz(L), ...
        'L', L, ...
        'method', 'Cholesky');
end
