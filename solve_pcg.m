function res = solve_pcg(A, b, opts)
%SOLVE_PCG Solve SPD system A*u = b via Preconditioned Conjugate Gradient.
%
%   res = solve_pcg(A, b, opts) supports two standard symmetric preconditioners:
%       opts.precond = 'ic0'  (default) - Zero-fill Incomplete Cholesky IC(0)
%       opts.precond = 'diag'           - Diagonal (Jacobi) preconditioner M = D

    if nargin < 2
        error('solve_pcg:NotEnoughInputs', 'Requires A and b.');
    end
    if nargin < 3 || isempty(opts)
        opts = struct();
    end

    N = size(A, 1);
    b = double(b(:));
    tol = get_opt(opts, 'tol', 1e-8);
    maxit = get_opt(opts, 'maxit', 2000);
    u = get_opt(opts, 'x0', zeros(N, 1));
    u = double(u(:));
    precond = lower(char(get_opt(opts, 'precond', 'ic0')));

    switch precond
        case 'ic0'
            method = 'PCG (IC0)';
        case 'diag'
            method = 'PCG (Diag)';
        otherwise
            error('solve_pcg:InvalidPreconditioner', ...
                'opts.precond must be ''ic0'' or ''diag''.');
    end

    denom = norm(b);
    if denom == 0
        denom = 1.0;
    end

    r = b - A * u;
    rel0 = norm(r) / denom;
    if rel0 <= tol || maxit == 0
        res = struct('u', u, 'iter', 0, 'relres', rel0, 'res_hist', rel0, ...
            'setup_time', 0, 'solve_time', 0, 'time', 0, ...
            'converged', rel0 <= tol, 'nnz_factor', 0, 'method', method);
        return;
    end

    % Build preconditioner
    t_setup = tic;
    if strcmp(precond, 'ic0')
        L = ichol(sparse(A), struct('type', 'nofill'));
        Lt = L';
        apply_M_inv = @(v) Lt \ (L \ v);
        nnz_factor = nnz(L);
    else
        d = full(diag(A));
        apply_M_inv = @(v) v ./ d;
        nnz_factor = numel(d);
    end
    setup_time = toc(t_setup);

    % PCG iteration loop
    t_solve = tic;
    res_hist = zeros(maxit + 1, 1);
    res_hist(1) = rel0;
    iter = 0;
    restarts = 0;

    z = apply_M_inv(r);
    p = z;
    rho = r' * z;

    if rho > 0 && isfinite(rho)
        for k = 1:maxit
            w = A * p;
            pw = p' * w;
            if pw <= 0 || ~isfinite(pw)
                break;
            end
            alpha = rho / pw;
            u = u + alpha * p;
            r = r - alpha * w;
            iter = k;
            rel_k = norm(r) / denom;
            res_hist(k + 1) = rel_k;

            if rel_k <= tol
                r_true = b - A * u;
                rel_true = norm(r_true) / denom;
                if rel_true <= tol || restarts >= 3 || k == maxit
                    res_hist(k + 1) = rel_true;
                    break;
                else
                    restarts = restarts + 1;
                    r = r_true;
                    z = apply_M_inv(r);
                    rho = r' * z;
                    if rho <= 0 || ~isfinite(rho)
                        break;
                    end
                    p = z;
                    continue;
                end
            end

            z = apply_M_inv(r);
            rho_new = r' * z;
            if rho_new <= 0 || ~isfinite(rho_new)
                break;
            end
            beta = rho_new / rho;
            p = z + beta * p;
            rho = rho_new;
        end
    end

    res_hist = res_hist(1:iter + 1);
    relres = norm(b - A * u) / denom;
    res_hist(end) = relres;
    solve_time = toc(t_solve);

    res = struct( ...
        'u', u, ...
        'iter', iter, ...
        'relres', relres, ...
        'res_hist', res_hist, ...
        'setup_time', setup_time, ...
        'solve_time', solve_time, ...
        'time', setup_time + solve_time, ...
        'converged', relres <= tol, ...
        'nnz_factor', nnz_factor, ...
        'method', method);
end

function val = get_opt(opts, name, default_val)
    if isfield(opts, name) && ~isempty(opts.(name))
        val = opts.(name);
    else
        val = default_val;
    end
end
