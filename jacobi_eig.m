function [lambda, info] = jacobi_eig(S, tol, max_sweeps)
%JACOBI_EIG Eigenvalues of a real symmetric matrix via cyclic Jacobi method.
%
%   [lambda, info] = jacobi_eig(S, tol, max_sweeps) applies orthogonal
%   Givens similarity rotations J^T * S * J to drive the off-diagonal
%   Frobenius norm E(S) = sqrt(2 * sum(tril(S, -1).^2, 'all')) below tol.

    if nargin < 1
        error('jacobi_eig:NotEnoughInputs', 'Requires symmetric matrix S.');
    end
    if nargin < 2 || isempty(tol)
        tol = 1e-12;
    end
    if nargin < 3 || isempty(max_sweeps)
        max_sweeps = 100;
    end

    t0 = tic;
    S = full(double(S));
    n = size(S, 1);

    if norm(S - S.', 'fro') > 1e-10 * max(1, norm(S, 'fro'))
        error('jacobi_eig:NotSymmetric', 'Matrix S must be symmetric.');
    end
    S = 0.5 * (S + S.');

    off_norm = sqrt(2 * sum(tril(S, -1).^2, 'all'));
    off_norm_hist = off_norm;
    sweeps = 0;
    rotations = 0;
    converged = (n <= 1) || (off_norm <= tol);

    while ~converged && sweeps < max_sweeps
        sweeps = sweeps + 1;
        rot_in_sweep = 0;

        for p = 1:(n - 1)
            for q = (p + 1):n
                apq = S(p, q);
                app = S(p, p);
                aqq = S(q, q);

                if apq == 0 || abs(apq) <= eps * (abs(app) + abs(aqq))
                    continue;
                end

                tau = (aqq - app) / (2 * apq);
                if abs(tau) > 1e150
                    t = 0.5 / tau;
                elseif tau >= 0
                    t = 1 / (tau + sqrt(1 + tau^2));
                else
                    t = -1 / (-tau + sqrt(1 + tau^2));
                end
                c = 1 / sqrt(1 + t^2);
                s = t * c;

                row_p = S(p, :);
                row_q = S(q, :);
                new_p = c * row_p - s * row_q;
                new_q = s * row_p + c * row_q;
                S(p, :) = new_p;
                S(q, :) = new_q;
                S(:, p) = new_p.';
                S(:, q) = new_q.';

                S(p, p) = app - t * apq;
                S(q, q) = aqq + t * apq;
                S(p, q) = 0;
                S(q, p) = 0;

                rot_in_sweep = rot_in_sweep + 1;
            end
        end

        rotations = rotations + rot_in_sweep;
        off_norm = sqrt(2 * sum(tril(S, -1).^2, 'all'));
        off_norm_hist(end + 1, 1) = off_norm; %#ok<AGROW>

        if off_norm <= tol || rot_in_sweep == 0
            converged = (off_norm <= tol);
            if rot_in_sweep == 0
                break;
            end
        end
    end

    lambda = sort(diag(S), 'ascend');
    info = struct( ...
        'sweeps', sweeps, ...
        'rotations', rotations, ...
        'off_norm', off_norm, ...
        'off_norm_hist', off_norm_hist(:), ...
        'time', toc(t0), ...
        'converged', converged);
end
