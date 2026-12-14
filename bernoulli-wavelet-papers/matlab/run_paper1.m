function S = run_paper1(precision)
%RUN_PAPER1  Reproduce the numerical tables of Paper 1 (MATLAB R2022b).
%
%   S = run_paper1('double')  convergence/conditioning/timing tables
%                             (Tables E1, E1b, E2a/b, E2c, E3a/b, E3c, E4a/b).
%   S = run_paper1('vpa40')   extended-precision verification of the
%                             collapsed rows (Table HP). Requires the
%                             Symbolic Math Toolbox. Slow: the two largest
%                             systems (N=640, N=768) take on the order of
%                             hours of vpa arithmetic; run overnight.
%
%   Results are printed and saved to paper1_results.mat.
%
%   Model problem:
%     u(x) = f(x) + lam/Gamma(a) int_0^x (x-t)^(a-1) k1(x,t) u(t) dt
%                  + mu int_0^1 k2(x,t) u(t) dt,
%   kernels/data as in the paper's numerical section.

if nargin < 1, precision = 'double'; end
useVPA = strcmpi(precision, 'vpa40');
if useVPA && ~exist('sym','file')
    error('vpa40 mode requires the Symbolic Math Toolbox.');
end
if useVPA, digits(40); end
Z = @(x) x; if useVPA, Z = @(x) vpa(x); end

k1 = @(x,t) exp(Z(0.5).*x.*t).*cos(x+t)./(Z(2)+x+t);
k2 = @(x,t) 1./(Z(3)+x.*x+t.*t) + Z(0.5).*sin(x.*t);
lam = Z(1); mu = Z(-0.5);
uSmooth = @(x) exp(x).*cos(Z(2).*x) + x.^3;

if useVPA
    % --- extended-precision verification: only the collapsed rows ---
    S = struct();
    S.HP_E1_M5  = hp_run(Z(0.5), uSmooth,       5, [6 7], [],  k1,k2,lam,mu, 'HP: E1 smooth M=5');
    S.HP_E4b_M6 = hp_run(Z(0.5), @(x) sqrt(x)+x.^2, 6, [6 7], 12, k1,k2,lam,mu, 'HP: E4b graded g=12 M=6');
else
    S = struct();
    S.E1  = table_run(Z(0.5), uSmooth, [2 3 4 5], 1:7, [], k1,k2,lam,mu, 'E1 smooth a=0.5');
    S.E1b = table_run(Z(0.3), uSmooth, [4], 1:6, [],       k1,k2,lam,mu, 'E1b smooth a=0.3');
    for al = [0.5 0.3 0.7]
        ua = @(x) x.^Z(al) + x.^2;
        S.(['E2a' num2str(al*10)]) = table_run(Z(al), ua, [2 4 6], 1:7, [], k1,k2,lam,mu, ...
            sprintf('E2 uniform a=%.1f', al));
    end
    gam = [6 10 9]; als = [0.5 0.3 0.7];
    for i = 1:3
        ua = @(x) x.^Z(als(i)) + x.^2;
        S.(['E3g' num2str(gam(i)) 'a' num2str(als(i)*10)]) = table_run(Z(als(i)), ua, [2 4 6], 1:7, gam(i), ...
            k1,k2,lam,mu, sprintf('E3 graded g=%d a=%.1f', gam(i), als(i)));
    end
    ua = @(x) sqrt(x) + x.^2;
    S.E4a = table_run(Z(0.5), ua, [2 4 6], 1:7, 5,  k1,k2,lam,mu, 'E4 graded g=5 a=0.5');
    S.E4b = table_run(Z(0.5), ua, [2 4 6], 1:7, 12, k1,k2,lam,mu, 'E4 graded g=12 a=0.5');
    S.timing = timing_run(k1, lam, mu);
    fprintf('Timing M=6 K=7 N=768 graded g=12: f %.2fs, assemble+solve %.2fs, L2=%.4e\n', ...
        S.timing.fSec, S.timing.solveSec, S.timing.l2);
end
save('paper1_results.mat', 'S');
disp('Saved paper1_results.mat');
end
% ==================================================================== %
function out = table_run(alpha, uStar, Ms, Ks, gamma, k1,k2,lam,mu, label)
    fprintf('\n=== %s ===\n', label);
    out = struct('M',{},'K',{},'N',{},'l2',{},'linf',{},'rate',{},'cond',{});
    f = @(x) applyT(uStar, x, alpha, lam, mu, k1, k2, 2048, 12, 24);
    for M = Ms
        gs = bernoulli_gs(M);
        prev = [];
        for K = Ks
            B = Basis(K, M, gs, gamma);
            [A, rhs] = collocate(B, alpha, lam, mu, k1, k2, f, 24, 24, 'gj');
            c = A\rhs;
            [l2, linf] = compute_errors(B, c, uStar);
            if isempty(prev)
                rate = NaN;
            else
                rate = log2(prev/l2); if abs(rate) > 90, rate = NaN; end
            end
            kappa = cond(A, inf);
            out(end+1) = struct('M',M,'K',K,'N',B.n,'l2',l2,'linf',linf, ...
                                'rate',rate,'cond',kappa); %#ok<AGROW>
            fprintf(' M=%d K=%d N=%4d  L2=%.4e  rate=%6.3f  Linf=%.4e  cond=%.3e\n', ...
                    M, K, B.n, l2, rate, linf, kappa);
            prev = l2;
        end
    end
end
% ==================================================================== %
function out = hp_run(alpha, uStar, M, Ks, gamma, k1,k2,lam,mu, label)
% extended-precision (40 digits) recomputation of given levels
    fprintf('\n=== %s (vpa, %d digits) ===\n', label, digits());
    out = struct('K',{},'N',{},'l2',{},'linf',{},'rate',{},'cond',{});
    f = @(x) applyT_hp(uStar, x, alpha, lam, mu, k1, k2, 512, 16, 24);
    gs = bernoulli_gs_sym(M);
    prev = [];
    for K = Ks
        B = Basis_sym(K, M, gs, gamma);
        [A, rhs] = collocate_sym(B, alpha, lam, mu, k1, k2, f, 24, 24);
        c = A\rhs;
        [l2, linf] = compute_errors_sym(B, c, uStar);
        if isempty(prev)
            rate = sym(NaN);
        else
            rate = log(prev/l2)/log(sym(2));
        end
        kap = norm(A, inf)*norm(inv(A), inf);
        out(end+1) = struct('K',K,'N',B.n,'l2',double(l2),'linf',double(linf), ...
                            'rate',double(rate),'cond',double(kap)); %#ok<AGROW>
        fprintf(' M=%d K=%d N=%4d  L2=%s  rate=%s  cond=%.3e\n', M, K, B.n, ...
                char(vpa(l2,10)), char(vpa(rate,6)), double(kap));
        prev = l2;
    end
end
% ==================================================================== %
function vol = applyT(uStar, x, alpha, lam, mu, k1, k2, panels, nGL, nGJ)
    g  = gauss_legendre(nGL, false);
    gj = gauss_jacobi(alpha, nGJ, false);
    h = 1/panels;
    nel = min(panels-1, floor(double(x)/h));
    rem = x - nel*h;
    if rem < 0.3*h && nel > 0, nel = nel - 1; rem = rem + h; end
    vol = 0;
    for p = 0:nel-1
        if p == 0
            vol = vol + firstPanelVol(x, h, alpha, k1, uStar, g, nGL);
        else
            a = p*h;
            for i = 1:nGL
                t = a + g.x(i)*h; w = g.w(i)*h;
                vol = vol + w*(x-t)^(alpha-1)*k1(x,t)*uStar(t);
            end
        end
    end
    if rem > 1e-14
        for i = 1:nGJ
            s = rem*gj.x(i); w = rem^alpha*gj.w(i);
            t = x - s;
            vol = vol + w*k1(x,t)*uStar(t);
        end
    end
    vol = vol/gamma(double(alpha));
    fred = 0;
    for p = 0:panels-1
        if p == 0
            fred = fred + firstPanelFred(x, h, k2, uStar, g, nGL);
        else
            a = p*h;
            for i = 1:nGL
                t = a + g.x(i)*h; w = g.w(i)*h;
                fred = fred + w*k2(x,t)*uStar(t);
            end
        end
    end
    vol = uStar(x) - lam*vol - mu*fred;
end

function acc = firstPanelVol(x, h, alpha, k1, uStar, g, nGL)
% geometric refinement of the first panel [0,h]: plain GL on graded
% subpanels resolves the t^falpha-type behaviour of singular
% manufactured solutions, which plain composite GL integrates only
% algebraically (O(P^{-3/2}) data error that stalls the discretization)
    msub = 8; acc = 0;
    edges = zeros(1, msub+1);
    edges(1) = 0;
    for q = 2:msub+1
        edges(q) = h*2^(-(msub - q + 1));
    end
    edges(msub+1) = h;
    for q = 1:msub
        a = edges(q); L = edges(q+1) - edges(q);
        for i = 1:nGL
            t = a + g.x(i)*L; w = g.w(i)*L;
            acc = acc + w*(x-t)^(alpha-1)*k1(x,t)*uStar(t);
        end
    end
end

function acc = firstPanelFred(x, h, k2, uStar, g, nGL)
    msub = 8; acc = 0;
    edges = zeros(1, msub+1);
    edges(1) = 0;
    for q = 2:msub+1
        edges(q) = h*2^(-(msub - q + 1));
    end
    edges(msub+1) = h;
    for q = 1:msub
        a = edges(q); L = edges(q+1) - edges(q);
        for i = 1:nGL
            t = a + g.x(i)*L; w = g.w(i)*L;
            acc = acc + w*k2(x,t)*uStar(t);
        end
    end
end

function vol = applyT_hp(uStar, x, alpha, lam, mu, k1, k2, panels, nGL, nGJ)
% vpa version of applyT (x is a vpa scalar)
    g  = gauss_legendre(nGL, true);
    gj = gauss_jacobi(alpha, nGJ, true);
    h = vpa(1/panels);
    nel = min(panels-1, floor(double(x/h)));
    rem = x - nel*h;
    if rem < vpa(0.3)*h && nel > 0, nel = nel - 1; rem = rem + h; end
    vol = vpa(0);
    for p = 0:nel-1
        if p == 0
            vol = vol + firstPanelVol_hp(x, h, alpha, k1, uStar, g, nGL);
        else
            a = p*h;
            for i = 1:nGL
                t = a + g.x(i)*h; w = g.w(i)*h;
                vol = vol + w*(x-t)^(alpha-1)*k1(x,t)*uStar(t);
            end
        end
    end
    if rem > vpa(1e-14)
        for i = 1:nGJ
            s = rem*gj.x(i); w = rem^alpha*gj.w(i);
            t = x - s;
            vol = vol + w*k1(x,t)*uStar(t);
        end
    end
    vol = vol/gamma(vpa(alpha));
    fred = vpa(0);
    for p = 0:panels-1
        if p == 0
            fred = fred + firstPanelFred_hp(x, h, k2, uStar, g, nGL);
        else
            a = p*h;
            for i = 1:nGL
                t = a + g.x(i)*h; w = g.w(i)*h;
                fred = fred + w*k2(x,t)*uStar(t);
            end
        end
    end
    vol = uStar(x) - lam*vol - mu*fred;
end

function acc = firstPanelVol_hp(x, h, alpha, k1, uStar, g, nGL)
    msub = 8; acc = vpa(0);
    edges = vpa(zeros(1, msub+1));
    edges(1) = vpa(0);
    for q = 2:msub+1
        edges(q) = h*2^(-(msub - q + 1));
    end
    edges(msub+1) = h;
    for q = 1:msub
        a = edges(q); L = edges(q+1) - edges(q);
        for i = 1:nGL
            t = a + g.x(i)*L; w = g.w(i)*L;
            acc = acc + w*(x-t)^(alpha-1)*k1(x,t)*uStar(t);
        end
    end
end

function acc = firstPanelFred_hp(x, h, k2, uStar, g, nGL)
    msub = 8; acc = vpa(0);
    edges = vpa(zeros(1, msub+1));
    edges(1) = vpa(0);
    for q = 2:msub+1
        edges(q) = h*2^(-(msub - q + 1));
    end
    edges(msub+1) = h;
    for q = 1:msub
        a = edges(q); L = edges(q+1) - edges(q);
        for i = 1:nGL
            t = a + g.x(i)*L; w = g.w(i)*L;
            acc = acc + w*k2(x,t)*uStar(t);
        end
    end
end
% ==================================================================== %
function g = gauss_legendre(n, useSym)
% Golub-Welsch nodes/weights for the orthonormal shifted Legendre polynomials
    if useSym
        a = sym(n,1); a(:) = sym(1)/2;
        k = (1:n-1)';
        b = [sym(0); arrayfun(@(kk) sym(kk)/(2*sqrt(sym(4)*kk^2-1)), k)];
        J = diag(a) + diag(b(2:end),1) + diag(b(2:end),-1);
        [V,D] = eig(vpa(J));
        x = diag(D); w = vpa(sym(1))*V(1,:).^2;
    else
        k = (1:n-1)';
        b = k./(2*sqrt(4*k.^2-1));
        J = diag(0.5*ones(n,1)) + diag(b,1) + diag(b,-1);
        [V,D] = eig(J);
        [x, idx] = sort(diag(D)); V = V(:,idx);
        w = V(1,:)'.^2;
    end
    g.x = x; g.w = w;
end

function gj = gauss_jacobi(alpha, n, useSym)
% Gauss-Jacobi, weight s^(alpha-1) on [0,1], Stieltjes + Golub-Welsch
    kk = 0:2*n+2;
    mu = 1./(kk + double(alpha));
    if useSym, mu = vpa(mu); end
    norm2 = zeros(n+1,1); coeffs = cell(n+1,1); aa = zeros(n,1);
    norm2(1) = mu(1); coeffs{1} = mu(1)*0 + 1;
    a0 = mu(2)/mu(1);
    aa(1) = a0; coeffs{2} = [-a0, 0*a0 + 1];
    norm2(2) = mu(3) - 2*a0*mu(2) + a0^2*mu(1);
    for m = 2:n
        cn = coeffs{m}; s = mu(1)*0;
        for i = 1:numel(cn)
            for j = 1:numel(cn)
                s = s + cn(i)*cn(j)*mu(i+j+1);
            end
        end
        an = s/norm2(m); aa(m) = an;
        bn = norm2(m)/norm2(m-1);
        np1 = zeros(1, m+1); np1 = np1 + mu(1)*0;
        for i = 1:numel(cn)
            np1(i+1) = np1(i+1) + cn(i);
            np1(i)   = np1(i)   - an*cn(i);
        end
        cm = coeffs{m-1};
        for i = 1:numel(cm)
            np1(i) = np1(i) - bn*cm(i);
        end
        n2 = mu(1)*0;
        for i = 1:m+1
            for j = 1:m+1
                n2 = n2 + np1(i)*np1(j)*mu(i+j-1);
            end
        end
        norm2(m+1) = n2; coeffs{m+1} = np1;
    end
    if useSym
        b = [vpa(0); vpa(arrayfun(@(m2) sqrt(norm2(m2+1)/norm2(m2)), (1:n-1)'))];
        J = diag(vpa(aa)) + diag(b(2:end),1) + diag(b(2:end),-1);
        [V,D] = eig(vpa(J));
        x = diag(D); w = vpa(mu(1))*V(1,:).^2;
    else
        b = [0; sqrt(norm2(2:n)./norm2(1:n-1))];
        J = diag(aa) + diag(b(2:end),1) + diag(b(2:end),-1);
        [V,D] = eig(J);
        [x, idx] = sort(diag(D)); V = V(:,idx);
        w = mu(1)*V(1,:)'.^2;
    end
    gj.x = x; gj.w = w;
end
% ==================================================================== %
function B = Basis(K, M, gs, gamma)
    B.K = K; B.M = M; B.nel = 2^K; B.n = M*B.nel; B.gamma = gamma; B.sym = false;
    if isempty(gamma)
        B.edges = (0:B.nel)/B.nel; B.theta = [];
    else
        B.edges = ((0:B.nel)/B.nel).^gamma; B.theta = @(x) x.^(1/gamma);
    end
    B.vecs = gs.vecs; B.sqrtNorm = gs.sqrtNorm;
end

function B = Basis_sym(K, M, gs, gamma)
    B = Basis(K, M, gs, gamma);
    B.sym = true;
    B.edges = vpa(B.edges);
    B.theta = @(x) x.^(vpa(1)/gamma);
end

function vals = evalAll(B, x)
    vals = zeros(1, B.n); if B.sym, vals = vpa(vals); end
    if isempty(B.theta), t = x; else, t = B.theta(x); end
    j = min(B.nel-1, max(0, floor(B.nel*t)));
    s = B.nel*t - j;
    amp = sqrt(B.nel); if B.sym, amp = vpa(amp); end
    for m = 0:B.M-1
        v = polyval(fliplr(B.vecs{m+1}), s);
        vals(j*B.M + m + 1) = amp * v / B.sqrtNorm(m+1);
    end
end
% ==================================================================== %
function [A, rhs] = collocate(B, alpha, lam, mu, k1, k2, f, nGL, nGJ, diag_mode)
    n = B.n; nel = B.nel;
    if B.sym, gA = gamma(vpa(alpha)); else, gA = gamma(double(alpha)); end
    g  = gauss_legendre(nGL, B.sym);
    gj = gauss_jacobi(alpha, nGJ, B.sym);
    gc = gauss_legendre(B.M, false);
    if B.sym
        A = sym(zeros(n)); rhs = sym(zeros(n,1));
    else
        A = zeros(n); rhs = zeros(n,1);
    end
    pts = zeros(n,1); l = 0;
    for e = 0:nel-1
        a = B.edges(e+1); b = B.edges(e+2); hb = b - a;
        for i = 1:B.M
            l = l + 1; pts(l) = a + gc.x(i)*hb; rhs(l) = f(pts(l));
        end
    end
    Vq = cell(nel,1);
    for j = 0:nel-1
        a = B.edges(j+1); b = B.edges(j+2); hb = b - a;
        V = zeros(nGL, n); if B.sym, V = vpa(V); end
        for i = 1:nGL
            V(i,:) = evalAll(B, a + g.x(i)*hb);
        end
        Vq{j+1} = V;
    end
    for l = 1:n
        x = pts(l);
        if isempty(B.theta), tx = x; else, tx = B.theta(x); end
        e = min(nel-1, max(0, floor(nel*tx)));
        for j = 0:e
            a = B.edges(j+1); b = B.edges(j+2);
            V = Vq{j+1};
            if j < e
                for i = 1:nGL
                    t = a + g.x(i)*(b-a);
                    c = -(lam/gA)*g.w(i)*(b-a)*(x-t)^(alpha-1)*k1(x,t);
                    A(l,:) = A(l,:) + c.*V(i,:);
                end
            else
                d1 = x - a;
                if strcmpi(diag_mode, 'gj')
                    if double(d1) > 1e-14
                        for i = 1:nGJ
                            t = x - d1*gj.x(i);
                            c = -(lam/gA)*d1^alpha*gj.w(i)*k1(x,t);
                            A(l,:) = A(l,:) + c.*evalAll(B, t);
                        end
                    end
                else
                    gloc = gauss_legendre(max(8, nGL), false);
                    for i = 1:numel(gloc.x)
                        t = a + d1*gloc.x(i);
                        c = -(lam/gA)*d1*gloc.w(i)*(x-t)^(alpha-1)*k1(x,t);
                        A(l,:) = A(l,:) + c.*evalAll(B, t);
                    end
                end
            end
        end
        if double(mu) ~= 0
            for j = 0:nel-1
                a = B.edges(j+1); b = B.edges(j+2);
                V = Vq{j+1};
                for i = 1:nGL
                    t = a + g.x(i)*(b-a);
                    c = -mu*g.w(i)*(b-a)*k2(x,t);
                    A(l,:) = A(l,:) + c.*V(i,:);
                end
            end
        end
        A(l,:) = A(l,:) + evalAll(B, x);
    end
end
% ==================================================================== %
function [l2, linf] = compute_errors(B, c, uExact)
    g = gauss_legendre(24, false);
    l2 = 0; linf = 0;
    for e = 0:B.nel-1
        a = B.edges(e+1); b = B.edges(e+2); hb = b - a;
        for i = 1:24
            x = a + g.x(i)*hb;
            d = double(c.'*evalAll(B, x).' - uExact(x));
            l2 = l2 + g.w(i)*hb*d^2;
        end
        for i = 0:39
            x = a + hb*i/39;
            linf = max(linf, abs(double(c.'*evalAll(B, x).' - uExact(x))));
        end
    end
    l2 = sqrt(l2);
end

function [l2, linf] = compute_errors_sym(B, c, uExact)
    g = gauss_legendre(24, true);
    l2 = vpa(0); linf = vpa(0);
    for e = 0:B.nel-1
        a = B.edges(e+1); b = B.edges(e+2); hb = b - a;
        for i = 1:24
            x = a + g.x(i)*hb;
            d = c.'*evalAll(B, x).' - uExact(x);
            l2 = l2 + g.w(i)*hb*d^2;
        end
        for i = 0:39
            x = a + hb*i/39;
            linf = max(linf, abs(c.'*evalAll(B, x).' - uExact(x)));
        end
    end
    l2 = sqrt(l2);
end
% ==================================================================== %
function out = timing_run(k1, lam, mu)
    alpha = 0.5; M = 6; K = 7; gamma = 12;
    uStar = @(x) sqrt(x) + x.^2;
    gs = bernoulli_gs(M);
    B = Basis(K, M, gs, gamma);
    f = @(x) applyT(uStar, x, alpha, lam, mu, k1, @(x,t) 1./(3+x.^2+t.^2)+0.5*sin(x.*t), 2048, 12, 24);
    t0 = tic;
    gc = gauss_legendre(M, false);
    l = 0;
    for e = 0:B.nel-1
        a = B.edges(e+1); b = B.edges(e+2); hb = b - a;
        for i = 1:M, l = l + 1; f(a + gc.x(i)*hb); end
    end
    t1 = toc(t0);
    t2 = tic;
    [A, rhs] = collocate(B, alpha, lam, mu, k1, @(x,t) 1./(3+x.^2+t.^2)+0.5*sin(x.*t), f, 24, 24, 'gj');
    c = A\rhs; %#ok<NASGU>
    t3 = toc(t2);
    out = struct('fSec', t1, 'solveSec', t3, 'N', B.n);
end
% ==================================================================== %
function gs = bernoulli_gs(M)
% exact-rational Gram-Schmidt (via sym), returned in double coefficients
    Bn = bernoulli_numbers_sym(M);
    vecs = cell(1,M); norm2 = sym(zeros(1,M));
    for m = 0:M-1
        v = bern_poly_sym(m, Bn);
        for j = 0:m-1
            c = poly_inner_sym(v, vecs{j+1})/norm2(j+1);
            v = poly_sub_scale(v, vecs{j+1}, c);
        end
        vecs{m+1} = v; norm2(m+1) = poly_inner_sym(v, v);
    end
    vecsD = cell(1,M);
    for m = 0:M-1, vecsD{m+1} = double(vecs{m+1}); end
    gs = struct('vecs',{vecsD},'norm2',double(norm2),'sqrtNorm',{sqrt(double(norm2))});
end

function gs = bernoulli_gs_sym(M)
% exact-rational Gram-Schmidt kept in sym/vpa
    Bn = bernoulli_numbers_sym(M);
    vecs = cell(1,M); norm2 = sym(zeros(1,M));
    for m = 0:M-1
        v = bern_poly_sym(m, Bn);
        for j = 0:m-1
            c = poly_inner_sym(v, vecs{j+1})/norm2(j+1);
            v = poly_sub_scale(v, vecs{j+1}, c);
        end
        vecs{m+1} = v; norm2(m+1) = poly_inner_sym(v, v);
    end
    gs = struct('vecs',{vecs},'norm2',norm2,'sqrtNorm',{arrayfun(@(d) sqrt(vpa(d)), norm2)});
end

function Bn = bernoulli_numbers_sym(mmax)
    Bn = sym(zeros(1, mmax+1));
    Bn(1) = sym(1); if mmax >= 1, Bn(2) = sym(-1)/2; end
    for m = 2:mmax
        s = sym(0);
        for k = 0:m-1
            s = s + nchoosek(sym(m+1), sym(k))*Bn(k+1);
        end
        Bn(m+1) = -s/(m+1);
    end
end

function c = bern_poly_sym(m, Bn)
    c = sym(zeros(1, m+1));
    for k = 0:m
        c(k+1) = nchoosek(sym(m), sym(k))*Bn(m-k+1);
    end
end

function s = poly_inner_sym(p, q)
    s = sym(0);
    for i = 1:numel(p)
        for j = 1:numel(q)
            s = s + p(i)*q(j)/sym(i+j-1);
        end
    end
end

function v = poly_sub_scale(v, u, c)
    L = max(numel(v), numel(u));
    vp = sym(zeros(1,L)); vp(1:numel(v)) = v; v = vp;
    up = sym(zeros(1,L)); up(1:numel(u)) = u;
    v = v - c*u;
end
