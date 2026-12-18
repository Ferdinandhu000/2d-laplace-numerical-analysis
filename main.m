function main()
%MAIN Run all 2D Laplace benchmarks, verify results, and generate figures.
%
%   Executes:
%     1. Basic verification checks (symmetry, solver agreement, 1D vs 2D Jacobi)
%     2. Linear solver benchmarks for n = 50, 60, 70, 80, 90, 100
%     3. Preconditioner comparison at n = 100 (CG, PCG-Diag, PCG-IC0)
%     4. Kronecker-Jacobi eigenvalue benchmarks for n = 50..100
%     5. CSV/MAT export to results/ and vector PDF plots to figures/

    proj_dir = fileparts(mfilename('fullpath'));
    results_dir = fullfile(proj_dir, 'results');
    figures_dir = fullfile(proj_dir, 'figures');
    if ~exist(results_dir, 'dir'), mkdir(results_dir); end
    if ~exist(figures_dir, 'dir'), mkdir(figures_dir); end

    n_values = [50, 60, 70, 80, 90, 100];
    tol_lin  = 1e-8;
    tol_eig  = 1e-12;

    fprintf('==========================================================\n');
    fprintf('  2D Laplace Equation: Solvers & Jacobi Eigenvalues\n');
    fprintf('==========================================================\n\n');

    %% 1. Quick verification on small grids
    fprintf('[1/4] Verification checks...\n');
    [A_chk, b_chk] = build_laplace_2d(10);
    assert(issymmetric(A_chk), 'Matrix A must be symmetric.');
    r_ch = solve_cholesky(A_chk, b_chk);
    r_cg = solve_cg(A_chk, b_chk, struct('tol', 1e-12));
    r_ic = solve_pcg(A_chk, b_chk, struct('tol', 1e-12, 'precond', 'ic0'));
    assert(norm(r_cg.u - r_ch.u) / norm(r_ch.u) < 1e-10, 'CG mismatch.');
    assert(norm(r_ic.u - r_ch.u) / norm(r_ch.u) < 1e-10, 'PCG mismatch.');

    % Warm-up eigenvalue routines before timing small-n comparison
    [~, ~, Tw] = build_laplace_2d(8);
    jacobi_eig(full(Tw), tol_eig, 100);
    laplace_eigs_kronecker(8, tol_eig, 100);
    eig(full(Tw));

    % Compare direct 2D Jacobi vs Kronecker-Jacobi on small n (median of 5)
    small_n = [4, 6, 8, 10, 12];
    direct_2d = struct('n', {}, 'time_2d_s', {}, 'time_kron_s', {}, ...
        'time_eig_Tn_s', {}, 'max_diff', {});
    for idx = 1:numel(small_n)
        ns = small_n(idx);
        [As, ~, Ts] = build_laplace_2d(ns);
        t2d = zeros(5, 1); tkr = zeros(5, 1); ttn = zeros(5, 1);
        for rep = 1:5
            [lam_2d, info_2d] = jacobi_eig(full(As), tol_eig, 200);
            [lam_kr, info_kr] = laplace_eigs_kronecker(ns, tol_eig, 200);
            t0 = tic; eig(full(Ts)); ttn(rep) = toc(t0);
            t2d(rep) = info_2d.time;
            tkr(rep) = info_kr.time;
        end
        direct_2d(idx).n = ns;
        direct_2d(idx).time_2d_s = median(t2d);
        direct_2d(idx).time_kron_s = median(tkr);
        direct_2d(idx).time_eig_Tn_s = median(ttn);
        direct_2d(idx).max_diff = max(abs(lam_2d - lam_kr));
    end
    fprintf('  Small-grid checks passed (max |2D - Kron| = %.2e).\n\n', ...
        max([direct_2d.max_diff]));

    %% 2. Linear solver benchmarks (5 core methods across n = 50..100)
    fprintf('[2/4] Running linear solver benchmarks (tol = %.0e)...\n', tol_lin);

    % Warm-up call to eliminate MATLAB JIT overhead
    [Aw, bw] = build_laplace_2d(20);
    solve_cholesky(Aw, bw);
    solve_jacobi(Aw, bw, struct('tol', tol_lin, 'maxit', 5000));
    solve_gauss_seidel(Aw, bw, struct('tol', tol_lin, 'maxit', 5000));
    solve_cg(Aw, bw, struct('tol', tol_lin, 'maxit', 500));
    solve_pcg(Aw, bw, struct('tol', tol_lin, 'maxit', 500, 'precond', 'ic0'));
    solve_pcg(Aw, bw, struct('tol', tol_lin, 'maxit', 500, 'precond', 'diag'));

    method_names = {'Cholesky', 'Jacobi', 'Gauss-Seidel', 'CG', 'PCG (IC0)'};
    n_grid = numel(n_values);
    n_meth = numel(method_names);
    runs = repmat(struct('n', 0, 'N', 0, 'method', '', 'iter', 0, ...
        'setup_time_s', 0, 'solve_time_s', 0, 'total_time_s', 0, ...
        'relres', 0, 'err_vs_chol', 0, 'nnz_A', 0, 'nnz_factor', 0, ...
        'converged', false), n_grid, n_meth);

    n100_data = struct();
    for gi = 1:n_grid
        n = n_values(gi);
        N = n^2;
        [A, b] = build_laplace_2d(n);
        opts_stat = struct('tol', tol_lin, 'maxit', 200000);
        opts_kry  = struct('tol', tol_lin, 'maxit', 5000);

        r1 = time_median(@() solve_cholesky(A, b), 5);
        u_ref = r1.u;
        r2 = solve_jacobi(A, b, opts_stat);
        r3 = solve_gauss_seidel(A, b, opts_stat);
        r4 = time_median(@() solve_cg(A, b, opts_kry), 5);
        r5 = time_median(@() solve_pcg(A, b, struct('tol', tol_lin, 'maxit', 5000, 'precond', 'ic0')), 5);

        all_r = {r1, r2, r3, r4, r5};
        for mi = 1:n_meth
            rm = all_r{mi};
            runs(gi, mi).n = n;
            runs(gi, mi).N = N;
            runs(gi, mi).method = method_names{mi};
            runs(gi, mi).iter = rm.iter;
            runs(gi, mi).setup_time_s = rm.setup_time;
            runs(gi, mi).solve_time_s = rm.solve_time;
            runs(gi, mi).total_time_s = rm.time;
            runs(gi, mi).relres = rm.relres;
            runs(gi, mi).err_vs_chol = norm(rm.u - u_ref) / norm(u_ref);
            runs(gi, mi).nnz_A = nnz(A);
            runs(gi, mi).nnz_factor = rm.nnz_factor;
            runs(gi, mi).converged = rm.converged;
        end

        fprintf('  n=%3d | Chol: %6.2f ms | Jac: %7.2f ms (%5d) | GS: %7.2f ms (%5d) | CG: %5.2f ms (%3d) | IC0: %5.2f ms (%2d)\n', ...
            n, r1.time*1e3, r2.time*1e3, r2.iter, r3.time*1e3, r3.iter, ...
            r4.time*1e3, r4.iter, r5.time*1e3, r5.iter);

        if n == 100
            r_diag = time_median(@() solve_pcg(A, b, struct('tol', tol_lin, 'maxit', 5000, 'precond', 'diag')), 5);
            % Cross-check custom CG and PCG against MATLAB built-in pcg
            [u_bi_cg, ~, ~, it_bi_cg] = pcg(A, b, tol_lin, 5000);
            L_ic0 = ichol(A, struct('type', 'nofill'));
            [u_bi_ic, ~, ~, it_bi_ic] = pcg(A, b, tol_lin, 5000, L_ic0, L_ic0');
            fprintf('  Built-in pcg cross-check (n=100): CG iter diff=%d (rel diff=%.2e), IC0 iter diff=%d (rel diff=%.2e)\n', ...
                abs(r4.iter - it_bi_cg), norm(r4.u - u_bi_cg)/norm(u_bi_cg), ...
                abs(r5.iter - it_bi_ic), norm(r5.u - u_bi_ic)/norm(u_bi_ic));

            n100_data.n = n;
            n100_data.A = A;
            n100_data.L_chol = r1.L;
            n100_data.U_chol = reshape(r1.u, n, n);
            n100_data.hist_jacobi = r2.res_hist;
            n100_data.hist_gs     = r3.res_hist;
            n100_data.hist_cg     = r4.res_hist;
            n100_data.hist_diag   = r_diag.res_hist;
            n100_data.hist_ic0    = r5.res_hist;
            n100_data.precond_cmp = [
                struct('name', 'CG (Unpreconditioned)', 'iter', r4.iter, ...
                    'setup_ms', r4.setup_time*1e3, 'solve_ms', r4.solve_time*1e3, ...
                    'total_ms', r4.time*1e3, 'err', norm(r4.u - u_ref)/norm(u_ref));
                struct('name', 'PCG (Diagonal)', 'iter', r_diag.iter, ...
                    'setup_ms', r_diag.setup_time*1e3, 'solve_ms', r_diag.solve_time*1e3, ...
                    'total_ms', r_diag.time*1e3, 'err', norm(r_diag.u - u_ref)/norm(u_ref));
                struct('name', 'PCG (IC(0))', 'iter', r5.iter, ...
                    'setup_ms', r5.setup_time*1e3, 'solve_ms', r5.solve_time*1e3, ...
                    'total_ms', r5.time*1e3, 'err', norm(r5.u - u_ref)/norm(u_ref))
            ];
        end
    end
    fprintf('\n');

    %% 3. Eigenvalue benchmarks (Kronecker-Jacobi across n = 50..100)
    fprintf('[3/4] Running Kronecker-Jacobi eigenvalue benchmarks (tol = %.0e)...\n', tol_eig);
    laplace_eigs_kronecker(15, tol_eig, 100); % warm-up

    eig_runs = repmat(struct('n', 0, 'N', 0, 'sweeps', 0, 'rotations', 0, ...
        'time_kron_s', 0, 'time_eig_Tn_s', 0, 'time_eig_fullA_s', 0, ...
        'max_err', 0, 'rms_err', 0, 'max_err_vs_eig', 0, ...
        'lam_min', 0, 'lam_max', 0, 'cond2', 0, 'off_norm_hist', []), n_grid, 1);

    for gi = 1:n_grid
        n = n_values(gi);
        [A, ~, T_n] = build_laplace_2d(n);

        t_kr_reps = zeros(5, 1);
        t_tn_reps = zeros(5, 1);
        for rep = 1:5
            [lam_kr, info_kr] = laplace_eigs_kronecker(n, tol_eig, 100);
            t_kr_reps(rep) = info_kr.time;
            t0 = tic; eig(full(T_n)); t_tn_reps(rep) = toc(t0);
        end
        info_kr.time = median(t_kr_reps);
        t_tn = median(t_tn_reps);
        lam_ex = analytical_eigs(n);

        t_fa = tic; lam_fa = sort(eig(full(A)), 'ascend'); t_fa = toc(t_fa);

        eig_runs(gi).n = n;
        eig_runs(gi).N = n^2;
        eig_runs(gi).sweeps = info_kr.sweeps;
        eig_runs(gi).rotations = info_kr.rotations;
        eig_runs(gi).time_kron_s = info_kr.time;
        eig_runs(gi).time_eig_Tn_s = t_tn;
        eig_runs(gi).time_eig_fullA_s = t_fa;
        eig_runs(gi).max_err = max(abs(lam_kr - lam_ex));
        eig_runs(gi).rms_err = sqrt(mean((lam_kr - lam_ex).^2));
        eig_runs(gi).max_err_vs_eig = max(abs(lam_kr - lam_fa));
        eig_runs(gi).lam_min = lam_kr(1);
        eig_runs(gi).lam_max = lam_kr(end);
        eig_runs(gi).cond2 = info_kr.cond2;
        eig_runs(gi).off_norm_hist = info_kr.tn_info.off_norm_hist;

        if n == 100
            n100_data.lam_kron  = lam_kr;
            n100_data.lam_exact = lam_ex;
        end

        fprintf('  n=%3d | sweeps=%2d | Kron: %5.2f ms | eig(A): %7.2f ms | max_err=%.2e | kappa2=%.2f\n', ...
            n, info_kr.sweeps, info_kr.time*1e3, t_fa*1e3, ...
            eig_runs(gi).max_err, eig_runs(gi).cond2);
    end
    fprintf('\n');

    %% 4. Save results and generate all 5 clean vector PDF figures
    fprintf('[4/4] Saving results and generating figures...\n');
    export_csvs(results_dir, runs, n100_data.precond_cmp, eig_runs);
    save(fullfile(results_dir, 'experiment_results.mat'), ...
        'n_values', 'runs', 'n100_data', 'eig_runs', 'direct_2d');

    pal = get_palette();
    fs  = struct('title', 9.5, 'label', 9.0, 'tick', 8.0, 'legend', 7.5, 'annot', 7.5);

    make_fig1(n100_data, pal, fs, fullfile(figures_dir, 'fig1_solution_and_sparsity.pdf'));
    make_fig2(n_values, runs, pal, fs, fullfile(figures_dir, 'fig2_runtime_scaling.pdf'));
    make_fig3(runs, n100_data, pal, fs, fullfile(figures_dir, 'fig3_convergence_n100.pdf'));
    make_fig4(n_values, runs, n100_data, pal, fs, fullfile(figures_dir, 'fig4_preconditioning_and_iterations.pdf'));
    make_fig5(eig_runs, direct_2d, n100_data, pal, fs, fullfile(figures_dir, 'fig5_eigenvalues_and_jacobi.pdf'));

    fprintf('\nDone! Results saved to %s and figures saved to %s.\n', ...
        results_dir, figures_dir);
end

%% ========================================================================
%  Median Timing Helper & Analytical 2D Laplace Eigenvalues
% =========================================================================
function res = time_median(fn, n_rep)
    setup_t = zeros(n_rep, 1);
    solve_t = zeros(n_rep, 1);
    total_t = zeros(n_rep, 1);
    for k = 1:n_rep
        res = fn();
        setup_t(k) = res.setup_time;
        solve_t(k) = res.solve_time;
        total_t(k) = res.time;
    end
    res.setup_time = median(setup_t);
    res.solve_time = median(solve_t);
    res.time       = median(total_t);
end

function lam = analytical_eigs(n)
    j = (1:n).';
    mu = 4 * sin(j * pi / (2 * (n + 1))).^2;
    lam = sort(reshape(mu + mu.', [], 1), 'ascend');
end

%% ========================================================================
%  Export CSV Summary Tables
% =========================================================================
function export_csvs(results_dir, runs, precond_cmp, eig_runs)
    flat = runs(:);
    T_sol = table([flat.n]', [flat.N]', {flat.method}', [flat.iter]', ...
        [flat.setup_time_s]'*1e3, [flat.solve_time_s]'*1e3, [flat.total_time_s]'*1e3, ...
        [flat.relres]', [flat.err_vs_chol]', [flat.nnz_factor]', ...
        'VariableNames', {'n','N','method','iter','setup_ms','solve_ms', ...
        'total_ms','relres','err_vs_chol','nnz_factor'});
    writetable(T_sol, fullfile(results_dir, 'summary_solvers.csv'));

    T_pre = table({precond_cmp.name}', [precond_cmp.iter]', ...
        [precond_cmp.setup_ms]', [precond_cmp.solve_ms]', ...
        [precond_cmp.total_ms]', [precond_cmp.err]', ...
        'VariableNames', {'configuration','iter','setup_ms','solve_ms','total_ms','err_vs_chol'});
    writetable(T_pre, fullfile(results_dir, 'summary_precond_n100.csv'));

    T_eig = table([eig_runs.n]', [eig_runs.N]', [eig_runs.sweeps]', ...
        [eig_runs.time_kron_s]'*1e3, [eig_runs.time_eig_fullA_s]'*1e3, ...
        [eig_runs.max_err]', [eig_runs.rms_err]', [eig_runs.max_err_vs_eig]', ...
        [eig_runs.cond2]', ...
        'VariableNames', {'n','N','sweeps','time_kron_ms','time_eig_fullA_ms', ...
        'max_err','rms_err','max_err_vs_eig','cond2'});
    writetable(T_eig, fullfile(results_dir, 'summary_eigs.csv'));
end

%% ========================================================================
%  Palette and Styling Helpers
% =========================================================================
function pal = get_palette()
    pal.blue     = [0.00, 0.45, 0.70];
    pal.orange   = [0.84, 0.37, 0.00];
    pal.green    = [0.00, 0.62, 0.45];
    pal.purple   = [0.80, 0.47, 0.65];
    pal.amber    = [0.90, 0.62, 0.00];
    pal.skyblue  = [0.34, 0.71, 0.91];
    pal.gray     = [0.42, 0.42, 0.42];
    pal.charcoal = [0.15, 0.15, 0.15];
end

function style_axes(ax, fs)
    set(ax, 'FontName', 'Arial', 'FontSize', fs.tick, ...
        'Box', 'on', 'LineWidth', 0.75, ...
        'TickDir', 'in', 'XGrid', 'on', 'YGrid', 'on', ...
        'GridAlpha', 0.22, 'MinorGridAlpha', 0.10);
end

function style_legend(lg, fs)
    set(lg, 'FontName', 'Arial', 'FontSize', fs.legend, ...
        'Box', 'on', 'EdgeColor', [0.75 0.75 0.75], 'Color', [1 1 1], ...
        'ItemTokenSize', [14, 10]);
end

function s = add_commas(x)
    s = regexprep(sprintf('%d', round(x)), '(\d)(?=(\d{3})+$)', '$1,');
end

%% ========================================================================
%  Figure 1 (1x2): Solution u(x,y) & Sparsity of A vs Cholesky Factor L
% =========================================================================
function make_fig1(nf, pal, fs, out_path)
    fig = figure('Visible', 'off', 'Units', 'inches', ...
        'Position', [0, 0, 6.4, 2.75], 'Color', 'w');
    tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

    % (a) Solution u(x,y) at n = 100
    ax1 = nexttile(tl, 1);
    xg = linspace(0, 1, nf.n + 2);
    [Xb, Yb] = meshgrid(xg, xg);
    Ub = zeros(nf.n + 2, nf.n + 2);
    Ub(2:end-1, 2:end-1) = nf.U_chol;

    contourf(ax1, Xb, Yb, Ub, 16, 'LineStyle', 'none');
    hold(ax1, 'on');
    contour(ax1, Xb, Yb, Ub, 8, 'k-', 'LineWidth', 0.5);
    plot(ax1, 0.5, 0.5, 'wo', 'MarkerSize', 4.0, 'MarkerFaceColor', 'k');
    text(ax1, 0.5, 0.34, sprintf('u_{max} = %.2f', max(Ub(:))), ...
        'HorizontalAlignment', 'center', 'FontName', 'Arial', ...
        'FontSize', fs.annot, 'FontWeight', 'bold', 'Color', 'k', ...
        'BackgroundColor', [1 1 1 0.85], 'Margin', 2);
    colormap(ax1, parula(256));
    cb = colorbar(ax1);
    cb.Label.String = 'u(x,y)';
    cb.Label.FontName = 'Arial';
    cb.Label.FontSize = fs.label;
    cb.FontSize = fs.tick;
    axis(ax1, 'square');
    xlim(ax1, [0, 1]); ylim(ax1, [0, 1]);
    xticks(ax1, [0, 0.5, 1]); yticks(ax1, [0, 0.5, 1]);
    xlabel(ax1, 'x', 'FontName', 'Arial', 'FontSize', fs.label);
    ylabel(ax1, 'y', 'FontName', 'Arial', 'FontSize', fs.label);
    title(ax1, '(a) Discrete Solution u(x,y) (n = 100)', ...
        'FontName', 'Arial', 'FontSize', fs.title, 'FontWeight', 'bold');
    style_axes(ax1, fs);

    % (b) Top-left 1:250 zoom of A vs lower-triangular Cholesky factor L
    ax2 = nexttile(tl, 2);
    [rL, cL] = find(nf.L_chol(1:250, 1:250));
    [rA, cA] = find(nf.A(1:250, 1:250));

    plot(ax2, cL, rL, '.', 'Color', pal.orange, 'MarkerSize', 2.0, ...
        'DisplayName', 'Cholesky L fill-in');
    hold(ax2, 'on');
    plot(ax2, cA, rA, '.', 'Color', pal.blue, 'MarkerSize', 3.0, ...
        'DisplayName', 'Matrix A entries');
    set(ax2, 'YDir', 'reverse');
    axis(ax2, 'square');
    xlim(ax2, [1, 250]); ylim(ax2, [1, 250]);
    xticks(ax2, [1, 100, 200]); yticks(ax2, [1, 100, 200]);
    text(ax2, 12, 224, sprintf('Band n = 100\nnnz(L) = %s', add_commas(nnz(nf.L_chol))), ...
        'FontName', 'Arial', 'FontSize', fs.annot, 'Color', pal.orange, ...
        'FontWeight', 'bold', 'HorizontalAlignment', 'left');
    xlabel(ax2, 'Column index j', 'FontName', 'Arial', 'FontSize', fs.label);
    ylabel(ax2, 'Row index i', 'FontName', 'Arial', 'FontSize', fs.label);
    title(ax2, '(b) Sparsity of A vs. Cholesky L (1:250)', ...
        'FontName', 'Arial', 'FontSize', fs.title, 'FontWeight', 'bold');
    lg2 = legend(ax2, 'Location', 'northeast');
    style_legend(lg2, fs);
    style_axes(ax2, fs);

    exportgraphics(fig, out_path, 'ContentType', 'vector');
    close(fig);
    fprintf('  Exported %s\n', out_path);
end

%% ========================================================================
%  Figure 2 (1x2): Runtime vs Grid Size n & Setup vs Solve Breakdown
% =========================================================================
function make_fig2(n_vals, runs, pal, fs, out_path)
    fig = figure('Visible', 'off', 'Units', 'inches', ...
        'Position', [0, 0, 6.4, 2.75], 'Color', 'w');
    tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

    % (a) Runtime vs n for the 5 core solvers (no power-law fit lines)
    ax1 = nexttile(tl, 1);
    % Order: 3=GS, 2=Jacobi, 1=Chol, 5=PCG(IC0), 4=CG
    ord = [3, 2, 1, 5, 4];
    lbl = {'Gauss-Seidel', 'Jacobi', 'Cholesky', 'PCG (IC0)', 'CG'};
    col = {pal.purple, pal.amber, pal.orange, pal.green, pal.blue};
    mk  = {'--d', '-o', '-s', '-^', '-o'};

    for k = 1:numel(ord)
        t_ms = [runs(:, ord(k)).total_time_s]' * 1000;
        semilogy(ax1, n_vals, t_ms, mk{k}, 'Color', col{k}, ...
            'LineWidth', 1.25, 'MarkerSize', 3.6, 'DisplayName', lbl{k});
        hold(ax1, 'on');
    end
    xlim(ax1, [47, 103]);
    ylim(ax1, [0.6, 8e3]);
    xticks(ax1, n_vals);
    yticks(ax1, [1e0, 1e1, 1e2, 1e3]);
    xlabel(ax1, 'Grid size n', 'FontName', 'Arial', 'FontSize', fs.label);
    ylabel(ax1, 'Total runtime (ms)', 'FontName', 'Arial', 'FontSize', fs.label);
    title(ax1, '(a) Execution Time vs. Grid Size n', ...
        'FontName', 'Arial', 'FontSize', fs.title, 'FontWeight', 'bold');
    lg1 = legend(ax1, 'Location', 'northwest', 'NumColumns', 2);
    style_legend(lg1, fs);
    style_axes(ax1, fs);

    % (b) Setup vs Solve breakdown at n = 100 for the 5 core solvers
    ax2 = nexttile(tl, 2);
    r100 = runs(end, :);
    % Bottom to top: GS, Jacobi, Cholesky, PCG (IC0), CG
    b_ord = [3, 2, 1, 5, 4];
    b_lbl = {'Gauss-Seidel', 'Jacobi', 'Cholesky', 'PCG (IC0)', 'CG'};
    setup_ms = zeros(5, 1);
    solve_ms = zeros(5, 1);
    tot_ms   = zeros(5, 1);
    for k = 1:5
        setup_ms(k) = r100(b_ord(k)).setup_time_s * 1e3;
        solve_ms(k) = r100(b_ord(k)).solve_time_s * 1e3;
        tot_ms(k)   = r100(b_ord(k)).total_time_s * 1e3;
    end

    y_pos = 1:5;
    bar_h = 0.34;
    barh(ax2, y_pos - bar_h/2, max(solve_ms, 0.1), bar_h, ...
        'FaceColor', pal.blue, 'EdgeColor', pal.charcoal, 'LineWidth', 0.5, ...
        'DisplayName', 'Solve');
    hold(ax2, 'on');
    barh(ax2, y_pos + bar_h/2, max(setup_ms, 0.1), bar_h, ...
        'FaceColor', pal.orange, 'EdgeColor', pal.charcoal, 'LineWidth', 0.5, ...
        'DisplayName', 'Setup');
    set(ax2, 'XScale', 'log');
    xlim(ax2, [0.1, 4e4]);
    ylim(ax2, [0.4, 5.75]);
    xticks(ax2, [1e-1, 1e0, 1e1, 1e2, 1e3, 1e4]);
    yticks(ax2, y_pos);
    yticklabels(ax2, b_lbl);

    for k = 1:5
        x_end = max([solve_ms(k), setup_ms(k), 0.1]);
        if k == 3
            pct = 100 * setup_ms(k) / tot_ms(k);
            str = sprintf(' %.1f ms (%.0f%% setup)', tot_ms(k), pct);
        elseif tot_ms(k) >= 100
            str = sprintf(' %.0f ms', tot_ms(k));
        else
            str = sprintf(' %.2f ms', tot_ms(k));
        end
        text(ax2, x_end * 1.18, y_pos(k), str, 'FontName', 'Arial', ...
            'FontSize', fs.annot, 'Color', pal.charcoal, ...
            'VerticalAlignment', 'middle');
    end

    xlabel(ax2, 'Time at n = 100 (ms)', 'FontName', 'Arial', 'FontSize', fs.label);
    title(ax2, '(b) Setup vs. Solve Breakdown (n = 100)', ...
        'FontName', 'Arial', 'FontSize', fs.title, 'FontWeight', 'bold');
    lg2 = legend(ax2, 'Location', 'northeast', 'Orientation', 'horizontal');
    style_legend(lg2, fs);
    style_axes(ax2, fs);

    exportgraphics(fig, out_path, 'ContentType', 'vector');
    close(fig);
    fprintf('  Exported %s\n', out_path);
end

%% ========================================================================
%  Figure 3 (1x2): Residual Convergence at n = 100
% =========================================================================
function make_fig3(runs, nf, pal, fs, out_path)
    fig = figure('Visible', 'off', 'Units', 'inches', ...
        'Position', [0, 0, 6.4, 2.75], 'Color', 'w');
    tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

    r100 = runs(end, :);

    % (a) Stationary methods
    ax1 = nexttile(tl, 1);
    hj = nf.hist_jacobi(:); kj = (0:numel(hj)-1)';
    hg = nf.hist_gs(:);     kg = (0:numel(hg)-1)';
    ij = unique([1:150:numel(hj), numel(hj)]);
    ig = unique([1:80:numel(hg), numel(hg)]);

    semilogy(ax1, kj(ij), hj(ij), '-', 'Color', pal.amber, 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Jacobi (%s)', add_commas(r100(2).iter)));
    hold(ax1, 'on');
    semilogy(ax1, kg(ig), hg(ig), '-', 'Color', pal.purple, 'LineWidth', 1.5, ...
        'DisplayName', sprintf('Gauss-Seidel (%s)', add_commas(r100(3).iter)));

    rho_j = cos(pi / 101);
    kr_j = linspace(0, r100(2).iter, 200);
    kr_g = linspace(0, r100(3).iter, 200);
    cj = hj(end) / (rho_j^r100(2).iter);
    cg = hg(end) / (rho_j^(2 * r100(3).iter));
    semilogy(ax1, kr_j, cj * (rho_j .^ kr_j), '--', 'Color', pal.gray, ...
        'LineWidth', 1.0, 'DisplayName', '\rho(M_J)^k');
    semilogy(ax1, kr_g, cg * (rho_j .^ (2 * kr_g)), ':', 'Color', pal.charcoal, ...
        'LineWidth', 1.1, 'DisplayName', '\rho(M_J)^{2k}');
    yline(ax1, 1e-8, ':', 'Color', [0.5 0.5 0.5], 'LineWidth', 0.8, ...
        'HandleVisibility', 'off');

    xlim(ax1, [0, 40000]); ylim(ax1, [2e-9, 5]);
    yticks(ax1, [1e-8, 1e-6, 1e-4, 1e-2, 1e0]);
    xlabel(ax1, 'Iteration k', 'FontName', 'Arial', 'FontSize', fs.label);
    ylabel(ax1, 'Relative residual ||r_k||_2 / ||b||_2', 'FontName', 'Arial', 'FontSize', fs.label);
    title(ax1, '(a) Stationary Methods (n = 100)', ...
        'FontName', 'Arial', 'FontSize', fs.title, 'FontWeight', 'bold');
    lg1 = legend(ax1, 'Location', 'northeast');
    style_legend(lg1, fs);
    style_axes(ax1, fs);

    % (b) Krylov methods (CG, PCG-Diag, PCG-IC0 only)
    ax2 = nexttile(tl, 2);
    hc = nf.hist_cg(:);   kc = (0:numel(hc)-1)';
    hd = nf.hist_diag(:); kd = (0:numel(hd)-1)';
    hi = nf.hist_ic0(:);  ki = (0:numel(hi)-1)';

    semilogy(ax2, kc, hc, '-', 'Color', pal.blue, 'LineWidth', 1.6, ...
        'DisplayName', sprintf('CG (%d)', numel(hc)-1));
    hold(ax2, 'on');
    semilogy(ax2, kd, hd, ':', 'Color', pal.charcoal, 'LineWidth', 1.6, ...
        'DisplayName', sprintf('PCG (Diag) (%d)', numel(hd)-1));
    semilogy(ax2, ki, hi, '-', 'Color', pal.green, 'LineWidth', 1.6, ...
        'DisplayName', sprintf('PCG (IC0) (%d)', numel(hi)-1));

    yline(ax2, 1e-8, ':', 'Color', [0.5 0.5 0.5], 'LineWidth', 0.8, ...
        'HandleVisibility', 'off');

    xlim(ax2, [0, 205]); ylim(ax2, [2e-9, 2e1]);
    yticks(ax2, [1e-8, 1e-6, 1e-4, 1e-2, 1e0]);
    xlabel(ax2, 'Iteration k', 'FontName', 'Arial', 'FontSize', fs.label);
    ylabel(ax2, 'Relative residual ||r_k||_2 / ||b||_2', 'FontName', 'Arial', 'FontSize', fs.label);
    title(ax2, '(b) Krylov Methods (n = 100)', ...
        'FontName', 'Arial', 'FontSize', fs.title, 'FontWeight', 'bold');
    lg2 = legend(ax2, 'Location', 'northeast');
    style_legend(lg2, fs);
    style_axes(ax2, fs);

    exportgraphics(fig, out_path, 'ContentType', 'vector');
    close(fig);
    fprintf('  Exported %s\n', out_path);
end

%% ========================================================================
%  Figure 4 (1x2): Iteration Scaling & Preconditioning Comparison (n = 100)
% =========================================================================
function make_fig4(n_vals, runs, nf, pal, fs, out_path)
    fig = figure('Visible', 'off', 'Units', 'inches', ...
        'Position', [0, 0, 6.4, 2.75], 'Color', 'w');
    tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

    % (a) Iteration counts vs n for the 4 iterative solvers (no power-law fit)
    ax1 = nexttile(tl, 1);
    ord = [2, 3, 4, 5];
    lbl = {'Jacobi', 'Gauss-Seidel', 'CG', 'PCG (IC0)'};
    col = {pal.amber, pal.purple, pal.blue, pal.green};
    mk  = {'-o', '--d', '-o', '-^'};

    for k = 1:4
        its = [runs(:, ord(k)).iter]';
        semilogy(ax1, n_vals, its, mk{k}, 'Color', col{k}, ...
            'LineWidth', 1.25, 'MarkerSize', 3.6, 'DisplayName', lbl{k});
        hold(ax1, 'on');
    end
    xlim(ax1, [47, 103]); ylim(ax1, [25, 1.2e5]);
    xticks(ax1, n_vals);
    yticks(ax1, [1e2, 1e3, 1e4, 1e5]);
    xlabel(ax1, 'Grid size n', 'FontName', 'Arial', 'FontSize', fs.label);
    ylabel(ax1, 'Iterations to tol = 10^{-8}', 'FontName', 'Arial', 'FontSize', fs.label);
    title(ax1, '(a) Iteration Count vs. Grid Size n', ...
        'FontName', 'Arial', 'FontSize', fs.title, 'FontWeight', 'bold');
    lg1 = legend(ax1, 'Location', 'west', 'NumColumns', 2);
    style_legend(lg1, fs);
    style_axes(ax1, fs);

    % (b) Preconditioning comparison at n = 100: Iterations vs Runtime
    ax2 = nexttile(tl, 2);
    pc = nf.precond_cmp;
    x_cat = 1:3;
    iters = [pc.iter];
    times = [pc.total_ms];

    yyaxis(ax2, 'left');
    b1 = bar(ax2, x_cat - 0.18, iters, 0.34, 'FaceColor', pal.blue, ...
        'EdgeColor', pal.charcoal, 'LineWidth', 0.5, 'DisplayName', 'Iterations');
    ylabel(ax2, 'Iterations', 'FontName', 'Arial', 'FontSize', fs.label);
    ylim(ax2, [0, 250]);
    ax2.YColor = pal.blue;
    for k = 1:3
        text(ax2, x_cat(k) - 0.18, iters(k) + 6, sprintf('%d', iters(k)), ...
            'HorizontalAlignment', 'center', 'FontName', 'Arial', ...
            'FontSize', fs.annot, 'Color', pal.blue, 'FontWeight', 'bold');
    end

    yyaxis(ax2, 'right');
    b2 = bar(ax2, x_cat + 0.18, times, 0.34, 'FaceColor', pal.orange, ...
        'EdgeColor', pal.charcoal, 'LineWidth', 0.5, 'DisplayName', 'Total time (ms)');
    ylabel(ax2, 'Total time (ms)', 'FontName', 'Arial', 'FontSize', fs.label);
    ylim(ax2, [0, max(times) * 1.42]);
    ax2.YColor = pal.orange;
    for k = 1:3
        text(ax2, x_cat(k) + 0.18, times(k) + max(times)*0.035, ...
            sprintf('%.1f', times(k)), 'HorizontalAlignment', 'center', ...
            'FontName', 'Arial', 'FontSize', fs.annot, 'Color', pal.orange, ...
            'FontWeight', 'bold');
    end

    xticks(ax2, x_cat);
    xticklabels(ax2, {'CG', 'PCG (Diag)', 'PCG (IC0)'});
    xlim(ax2, [0.4, 3.6]);
    title(ax2, '(b) Preconditioning Trade-Off (n = 100)', ...
        'FontName', 'Arial', 'FontSize', fs.title, 'FontWeight', 'bold');
    lg2 = legend(ax2, [b1, b2], {'Iterations', 'Total time (ms)'}, ...
        'Location', 'northeast');
    style_legend(lg2, fs);
    set(ax2, 'FontName', 'Arial', 'FontSize', fs.tick, 'Box', 'on', ...
        'LineWidth', 0.75, 'XGrid', 'off', 'YGrid', 'on', 'GridAlpha', 0.20);

    exportgraphics(fig, out_path, 'ContentType', 'vector');
    close(fig);
    fprintf('  Exported %s\n', out_path);
end

%% ========================================================================
%  Figure 5 (2x2): Eigenvalue Spectrum, Jacobi Decay, Complexity & Cond
% =========================================================================
function make_fig5(eig_runs, direct_2d, nf, pal, fs, out_path)
    fig = figure('Visible', 'off', 'Units', 'inches', ...
        'Position', [0, 0, 6.4, 4.35], 'Color', 'w');
    tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

    % (a) Sorted 2D spectrum at n = 100
    ax1 = nexttile(tl, 1);
    idx = (1:numel(nf.lam_kron))';
    plot(ax1, idx, nf.lam_kron, '-', 'Color', pal.orange, 'LineWidth', 1.6, ...
        'DisplayName', 'Kronecker Jacobi');
    hold(ax1, 'on');
    plot(ax1, idx, nf.lam_exact, '--', 'Color', pal.blue, 'LineWidth', 1.2, ...
        'DisplayName', 'Analytical \lambda_{j,k}');
    max_err = max(abs(nf.lam_kron - nf.lam_exact));
    text(ax1, 9600, 1.5, sprintf('max |err| = %.2e\n\\lambda_{min} = %.2e\n\\lambda_{max} = %.3f', ...
        max_err, nf.lam_kron(1), nf.lam_kron(end)), ...
        'FontName', 'Arial', 'FontSize', fs.annot, 'Color', pal.charcoal, ...
        'HorizontalAlignment', 'right', 'BackgroundColor', [1 1 1 0.85], 'Margin', 2);
    xlim(ax1, [1, 10000]); ylim(ax1, [0, 8.3]);
    xticks(ax1, [1, 5000, 10000]); yticks(ax1, 0:2:8);
    xlabel(ax1, 'Eigenvalue index m', 'FontName', 'Arial', 'FontSize', fs.label);
    ylabel(ax1, 'Eigenvalue \lambda_m', 'FontName', 'Arial', 'FontSize', fs.label);
    title(ax1, '(a) 2D Spectrum (n = 100)', ...
        'FontName', 'Arial', 'FontSize', fs.title, 'FontWeight', 'bold');
    lg1 = legend(ax1, 'Location', 'northwest');
    style_legend(lg1, fs);
    style_axes(ax1, fs);

    % (b) Off-diagonal norm decay across cyclic Jacobi sweeps
    ax2 = nexttile(tl, 2);
    n_all = [eig_runs.n];
    sel_n = [50, 60, 80, 100];
    sel_col = {pal.amber, pal.skyblue, pal.green, pal.orange};
    sel_mk  = {'-o', '-s', '-^', '-d'};
    for k = 1:numel(sel_n)
        ii = find(n_all == sel_n(k), 1);
        h = eig_runs(ii).off_norm_hist(:);
        h(h == 0) = 1e-16;
        sw = (0:numel(h)-1)';
        semilogy(ax2, sw, h, sel_mk{k}, 'Color', sel_col{k}, ...
            'LineWidth', 1.2, 'MarkerSize', 3.4, 'DisplayName', sprintf('n = %d', sel_n(k)));
        hold(ax2, 'on');
    end
    yline(ax2, 1e-12, ':', 'Color', pal.gray, 'LineWidth', 1.0, ...
        'DisplayName', 'tol = 10^{-12}');
    xlim(ax2, [0, 10.5]); ylim(ax2, [1e-16, 2e1]);
    yticks(ax2, [1e-15, 1e-10, 1e-5, 1e0]);
    xlabel(ax2, 'Cyclic Jacobi sweep s', 'FontName', 'Arial', 'FontSize', fs.label);
    ylabel(ax2, 'Off-diag norm E(T_n^{(s)})', 'FontName', 'Arial', 'FontSize', fs.label);
    title(ax2, '(b) Quadratic Jacobi Decay', ...
        'FontName', 'Arial', 'FontSize', fs.title, 'FontWeight', 'bold');
    lg2 = legend(ax2, 'Location', 'southwest');
    style_legend(lg2, fs);
    style_axes(ax2, fs);

    % (c) Direct 2D Jacobi & eig(full(A)) vs Kronecker Jacobi runtime
    ax3 = nexttile(tl, 3);
    n_sm = [direct_2d.n]';
    t_2d = [direct_2d.time_2d_s]';
    t_kr_all = [[direct_2d.time_kron_s]'; [eig_runs.time_kron_s]'];
    t_tn_all = [[direct_2d.time_eig_Tn_s]'; [eig_runs.time_eig_Tn_s]'];
    n_lg = [eig_runs.n]';
    t_fa = [eig_runs.time_eig_fullA_s]';
    n_all_kr = [n_sm; n_lg];

    loglog(ax3, n_sm, t_2d, '-d', 'Color', pal.purple, ...
        'LineWidth', 1.2, 'MarkerSize', 3.5, 'DisplayName', '2D Jacobi');
    hold(ax3, 'on');
    loglog(ax3, n_lg, t_fa, '-s', 'Color', pal.charcoal, ...
        'LineWidth', 1.2, 'MarkerSize', 3.5, 'DisplayName', 'eig(full(A))');
    loglog(ax3, n_all_kr, t_kr_all, '-o', 'Color', pal.orange, ...
        'LineWidth', 1.2, 'MarkerSize', 3.4, 'DisplayName', 'Kron Jacobi');
    loglog(ax3, n_all_kr, t_tn_all, '--^', 'Color', pal.blue, ...
        'LineWidth', 1.15, 'MarkerSize', 3.3, 'DisplayName', 'eig(T_n)');

    speedup100 = t_fa(end) / eig_runs(end).time_kron_s;
    text(ax3, 28, 0.12, sprintf('%.0fx faster\nthan eig(A)', speedup100), ...
        'FontName', 'Arial', 'FontSize', fs.annot, 'Color', pal.charcoal, ...
        'HorizontalAlignment', 'center', 'BackgroundColor', [1 1 1 0.85], 'Margin', 1.5);
    xlim(ax3, [3.5, 125]); ylim(ax3, [5e-6, 1.5e2]);
    xticks(ax3, [4, 10, 50, 100]);
    xlabel(ax3, 'Grid size n', 'FontName', 'Arial', 'FontSize', fs.label);
    ylabel(ax3, 'Wall-clock time (s)', 'FontName', 'Arial', 'FontSize', fs.label);
    title(ax3, '(c) Eigensolver Runtime Comparison', ...
        'FontName', 'Arial', 'FontSize', fs.title, 'FontWeight', 'bold');
    lg3 = legend(ax3, 'Location', 'northwest');
    style_legend(lg3, fs);
    style_axes(ax3, fs);

    % (d) Condition number vs analytical formula
    ax4 = nexttile(tl, 4);
    k2_est = [eig_runs.cond2]';
    k2_th  = 4 * (n_lg + 1).^2 / (pi^2) - 1;

    plot(ax4, n_lg, k2_est, '-o', 'Color', pal.orange, ...
        'LineWidth', 1.25, 'MarkerSize', 3.8, 'DisplayName', '\kappa_2(A) Jacobi');
    hold(ax4, 'on');
    plot(ax4, n_lg, k2_th, '--', 'Color', pal.blue, ...
        'LineWidth', 1.25, 'DisplayName', '4(n+1)^2/\pi^2 - 1');
    text(ax4, 82, 1650, sprintf('\\kappa_2(100) = %.1f', k2_est(end)), ...
        'FontName', 'Arial', 'FontSize', fs.annot, 'Color', pal.orange, ...
        'FontWeight', 'bold', 'HorizontalAlignment', 'center');
    xlim(ax4, [47, 103]); ylim(ax4, [800, 4500]);
    xticks(ax4, n_lg);
    xlabel(ax4, 'Grid size n', 'FontName', 'Arial', 'FontSize', fs.label);
    ylabel(ax4, 'Condition number \kappa_2(A)', 'FontName', 'Arial', 'FontSize', fs.label);
    title(ax4, '(d) Condition Number Growth', ...
        'FontName', 'Arial', 'FontSize', fs.title, 'FontWeight', 'bold');
    lg4 = legend(ax4, 'Location', 'northwest');
    style_legend(lg4, fs);
    style_axes(ax4, fs);

    exportgraphics(fig, out_path, 'ContentType', 'vector');
    close(fig);
    fprintf('  Exported %s\n', out_path);
end
