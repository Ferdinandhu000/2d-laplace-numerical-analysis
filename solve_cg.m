function res = solve_cg(A, b, opts)
%SOLVE_CG Solve SPD system A*u = b using the Conjugate Gradient method.
%
%   res = solve_cg(A, b, opts) runs CG with unified relative residual
%   stopping ||b - A*u||_2 / ||b||_2 <= tol and final true-residual check.

    if nargin < 2
        error('solve_cg:NotEnoughInputs', 'Requires A and b.');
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

    t_solve = tic;
    denom = norm(b);
    if denom == 0
        denom = 1.0;
    end

    r = b - A * u;
    rho = r' * r;
    rel0 = sqrt(rho) / denom;
    res_hist = zeros(maxit + 1, 1);
    res_hist(1) = rel0;
    iter = 0;

    if rel0 > tol && maxit > 0
        p = r;
        restarts = 0;
        for k = 1:maxit
            w = A * p;
            pw = p' * w;
            if pw <= 0 || ~isfinite(pw) || rho <= 0 || ~isfinite(rho)
                break;
            end
            alpha = rho / pw;
            u = u + alpha * p;
            r = r - alpha * w;
            rho_new = r' * r;
            iter = k;
            rel_k = sqrt(rho_new) / denom;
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
                    rho = r' * r;
                    p = r;
                    continue;
                end
            end

            beta = rho_new / rho;
            p = r + beta * p;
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
        'setup_time', 0, ...
        'solve_time', solve_time, ...
        'time', solve_time, ...
        'converged', relres <= tol, ...
        'nnz_factor', 0, ...
        'method', 'CG');
end

function val = get_opt(opts, name, default_val)
    if isfield(opts, name) && ~isempty(opts.(name))
        val = opts.(name);
    else
        val = default_val;
    end
end
