function [A, b, T] = build_laplace_2d(n)
%BUILD_LAPLACE_2D Construct the 2D 5-point Dirichlet Laplace matrix via kron.
%
%   [A, b, T] = build_laplace_2d(n) builds the sparse n^2-by-n^2 SPD matrix
%       A = kron(speye(n), T) + kron(T, speye(n)),
%   where T = tridiag(-1, 2, -1) is the n-by-n 1D discrete Laplacian under
%   natural row-by-row ordering, and b = ones(n^2, 1).

    if nargin < 1 || ~isscalar(n) || ~isnumeric(n) || ~isreal(n) || ...
            ~isfinite(n) || n < 1 || n ~= floor(n)
        error('build_laplace_2d:InvalidN', 'n must be a positive integer.');
    end

    n = double(n);
    e = ones(n, 1);
    T = spdiags([-e, 2 * e, -e], [-1, 0, 1], n, n);
    I_n = speye(n);
    A = kron(I_n, T) + kron(T, I_n);
    b = ones(n^2, 1);
end
