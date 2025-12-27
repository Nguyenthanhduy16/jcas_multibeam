%% ================================================================
%  PSO Variants for Joint Communication and Sensing (JCAS)
%  Includes: Baseline PSO, LDIW-PSO, Constriction Factor PSO
%  + IEEE-style plotting:
%     - One combined figure (1×3) for Fitness / Sum-rate / Sensing loss
%     - Clear axes/ticks/labels and thinner lines (paper-like)
% ================================================================

clear; clc; close all;

%% =========================
%  System Parameters
% =========================
M = 4;          % Number of antennas at BS
K = 3;          % Number of users
Pmax = 10;      % Maximum transmit power (Watts)
sigma2 = 0.1;   % Noise power

% QoS requirements (SINR thresholds in linear scale)
gamma_k = 2 * ones(K, 1);  % ~3 dB for all users

% Sensing parameters
L = 36;         % Number of angles for beampattern
theta = linspace(-pi/2, pi/2, L);  % Angle grid (rad)
P_des = ones(L, 1);                % Desired beampattern (uniform)

% JCAS trade-off parameter
alpha = 0.7;    % communication-vs-sensing
c_s = 1;        % scaling for sensing loss

%% Generate Channel Vectors (Random Rayleigh fading)
rng(42);  % For reproducibility
h = (randn(M, K) + 1i*randn(M, K)) / sqrt(2);

%% =========================
%  PSO Parameters (Common)
% =========================
n_particles = 30;
max_iter = 100;
c1 = 1.5;
c2 = 1.5;
lambda = 10;

% Dimension of search space (real-coded)
D = 2 * M * K;

%% =========================
%  Variant-specific parameters
% =========================
omega_baseline = 0.7;

omega_max = 0.9;  % LDIW
omega_min = 0.4;

phi = c1 + c2;    % Constriction
chi = 2 / abs(2 - phi - sqrt(phi^2 - 4*phi));

%% =========================
%  Run All Three Variants
% =========================
fprintf('==========================================================\n');
fprintf('Running PSO Variants for JCAS Optimization\n');
fprintf('M=%d antennas, K=%d users, Pmax=%.2f W\n', M, K, Pmax);
fprintf('Alpha=%.2f (communication vs sensing trade-off)\n', alpha);
fprintf('==========================================================\n\n');

results = struct();

% Baseline
fprintf('1) Running Baseline PSO (omega=%.2f)...\n', omega_baseline);
[fit_b, sr_b, sl_b, W_b] = run_baseline_pso(n_particles, max_iter, D, M, K, ...
    omega_baseline, c1, c2, h, sigma2, gamma_k, lambda, Pmax, theta, P_des, alpha, c_s);
results.baseline.fitness = fit_b;
results.baseline.sumrate = sr_b;
results.baseline.sensing = sl_b;
results.baseline.W = W_b;
fprintf('   Done.\n\n');

% LDIW
fprintf('2) Running LDIW-PSO (omega: %.2f -> %.2f)...\n', omega_max, omega_min);
[fit_l, sr_l, sl_l, W_l] = run_ldiw_pso(n_particles, max_iter, D, M, K, ...
    omega_max, omega_min, c1, c2, h, sigma2, gamma_k, lambda, Pmax, theta, P_des, alpha, c_s);
results.ldiw.fitness = fit_l;
results.ldiw.sumrate = sr_l;
results.ldiw.sensing = sl_l;
results.ldiw.W = W_l;
fprintf('   Done.\n\n');

% Constriction
fprintf('3) Running Constriction Factor PSO (chi=%.4f)...\n', chi);
[fit_c, sr_c, sl_c, W_c] = run_constriction_pso(n_particles, max_iter, D, M, K, ...
    chi, c1, c2, h, sigma2, gamma_k, lambda, Pmax, theta, P_des, alpha, c_s);
results.cf.fitness = fit_c;
results.cf.sumrate = sr_c;
results.cf.sensing = sl_c;
results.cf.W = W_c;
fprintf('   Done.\n\n');

%% =========================
%  Display Final Summary
% =========================
fprintf('==========================================================\n');
fprintf('FINAL RESULTS (end of iteration)\n');
fprintf('==========================================================\n');

names = {'Baseline PSO','LDIW-PSO','Constriction Factor PSO'};
keys  = {'baseline','ldiw','cf'};

for i = 1:numel(keys)
    key = keys{i};
    fprintf('\n%s:\n', names{i});
    fprintf('  Final Fitness:      %.6f\n', results.(key).fitness(end));
    fprintf('  Final Sum-Rate:     %.4f bps/Hz\n', results.(key).sumrate(end));
    fprintf('  Final Sensing Loss: %.4f\n', results.(key).sensing(end));

    [SINR_opt, ~] = compute_sinr_rate(results.(key).W, h, sigma2, K);
    fprintf('  SINR (dB):          ');
    fprintf('%.2f ', 10*log10(SINR_opt));
    fprintf('\n');
end
fprintf('\n==========================================================\n');

%% ================================================================
%  IEEE-style plotting: one figure 1×3 (Fitness / Sum-rate / Sensing)
% ================================================================

apply_ieee_style();

colors = [0 0.4470 0.7410;        % Baseline (blue)
          0.8500 0.3250 0.0980;   % LDIW (orange)
          0.4660 0.6740 0.1880];  % Constriction (green)

lw = 1.2;       % thinner lines like papers
mk = {'o','s','^'};
ms = 4;
markEvery = 10; % show markers sparsely to reduce clutter

iters = 1:max_iter;

fig = figure('Position',[120,120,1200,340],'Color','w');
tiledlayout(1,3,'Padding','compact','TileSpacing','compact');

% ---------- (a) Fitness ----------
nexttile; hold on;
plot(iters, results.baseline.fitness, '-', 'Color', colors(1,:), 'LineWidth', lw, ...
    'Marker', mk{1}, 'MarkerSize', ms, 'MarkerIndices', 1:markEvery:max_iter);
plot(iters, results.ldiw.fitness, '-', 'Color', colors(2,:), 'LineWidth', lw, ...
    'Marker', mk{2}, 'MarkerSize', ms, 'MarkerIndices', 1:markEvery:max_iter);
plot(iters, results.cf.fitness, '-', 'Color', colors(3,:), 'LineWidth', lw, ...
    'Marker', mk{3}, 'MarkerSize', ms, 'MarkerIndices', 1:markEvery:max_iter);

grid on;
xlabel('Iteration');
ylabel('Fitness value');
title('(a) Fitness');
format_axes_common(max_iter);

% ---------- (b) Sum-rate ----------
nexttile; hold on;
plot(iters, results.baseline.sumrate, '-', 'Color', colors(1,:), 'LineWidth', lw, ...
    'Marker', mk{1}, 'MarkerSize', ms, 'MarkerIndices', 1:markEvery:max_iter);
plot(iters, results.ldiw.sumrate, '-', 'Color', colors(2,:), 'LineWidth', lw, ...
    'Marker', mk{2}, 'MarkerSize', ms, 'MarkerIndices', 1:markEvery:max_iter);
plot(iters, results.cf.sumrate, '-', 'Color', colors(3,:), 'LineWidth', lw, ...
    'Marker', mk{3}, 'MarkerSize', ms, 'MarkerIndices', 1:markEvery:max_iter);

grid on;
xlabel('Iteration');
ylabel('Sum-rate (bps/Hz)');
title('(b) Sum-rate');
format_axes_common(max_iter);

% ---------- (c) Sensing loss ----------
nexttile; hold on;
plot(iters, results.baseline.sensing, '-', 'Color', colors(1,:), 'LineWidth', lw, ...
    'Marker', mk{1}, 'MarkerSize', ms, 'MarkerIndices', 1:markEvery:max_iter);
plot(iters, results.ldiw.sensing, '-', 'Color', colors(2,:), 'LineWidth', lw, ...
    'Marker', mk{2}, 'MarkerSize', ms, 'MarkerIndices', 1:markEvery:max_iter);
plot(iters, results.cf.sensing, '-', 'Color', colors(3,:), 'LineWidth', lw, ...
    'Marker', mk{3}, 'MarkerSize', ms, 'MarkerIndices', 1:markEvery:max_iter);

grid on;
xlabel('Iteration');
ylabel('Sensing loss $\mathcal{L}_{\mathrm{sense}}$');
title('(c) Sensing loss');
format_axes_common(max_iter);

% One legend for all subplots (top, across figure)
lgd = legend({'Baseline PSO','LDIW-PSO','Constriction Factor PSO'}, ...
             'Orientation','horizontal');
lgd.Layout.Tile = 'north';
set_legend_white(lgd);

% Optional: export figure (PDF vector + PNG high-res)
% set(fig,'Renderer','painters');
% exportgraphics(fig,'Fig_1x3_Convergence.pdf','ContentType','vector');
% exportgraphics(fig,'Fig_1x3_Convergence.png','Resolution',400);

%% ================================================================
%  (Optional) Beampattern comparison figure (kept separate)
% ================================================================
fig2 = figure('Position',[160,520,720,420],'Color','w'); hold on;
plot(theta*180/pi, P_des, 'k--', 'LineWidth', 1.2);

[~, P_b] = compute_sensing_loss(results.baseline.W, theta, P_des, M);
[~, P_l] = compute_sensing_loss(results.ldiw.W,     theta, P_des, M);
[~, P_c] = compute_sensing_loss(results.cf.W,       theta, P_des, M);

plot(theta*180/pi, P_b, '-', 'Color', colors(1,:), 'LineWidth', 1.2);
plot(theta*180/pi, P_l, '-', 'Color', colors(2,:), 'LineWidth', 1.2);
plot(theta*180/pi, P_c, '-', 'Color', colors(3,:), 'LineWidth', 1.2);

grid on;
xlabel('Angle $\theta$ (degrees)');
ylabel('Beampattern $P(\theta)$');
title('Beampattern comparison');
xlim([-90 90]);
ax = gca; ax.FontSize = 11; ax.LineWidth = 0.9; ax.TickDir='out'; ax.GridAlpha=0.15;

lgd2 = legend({'Desired','Baseline','LDIW','Constriction'}, 'Location','best');
set_legend_white(lgd2);

% exportgraphics(fig2,'Fig_Beampattern.pdf','ContentType','vector');

%% ================================================================
%  PSO Variant Functions
% ================================================================

function [fitness_hist, sumrate_hist, sensing_hist, W_best] = ...
    run_baseline_pso(n_particles, max_iter, D, M, K, omega, c1, c2, ...
                     h, sigma2, gamma_k, lambda, Pmax, theta, P_des, alpha, c_s)

    x = rand(n_particles, D) * 2 - 1;
    v = zeros(n_particles, D);

    pbest = x;
    pbest_fitness = -inf(n_particles, 1);
    gbest = zeros(1, D);
    gbest_fitness = -inf;

    fitness_hist = zeros(max_iter, 1);
    sumrate_hist = zeros(max_iter, 1);
    sensing_hist = zeros(max_iter, 1);

    for iter = 1:max_iter
        for i = 1:n_particles
            W = decode_particle(x(i, :), M, K);
            W = repair_power_constraint(W, Pmax);

            [SINR, R_k] = compute_sinr_rate(W, h, sigma2, K);
            [L_sense, ~] = compute_sensing_loss(W, theta, P_des, M);
            P_penalty = compute_penalty(SINR, gamma_k, lambda, K);

            fitness = alpha * sum(R_k) - (1 - alpha) * c_s * L_sense - P_penalty;

            if fitness > pbest_fitness(i)
                pbest_fitness(i) = fitness;
                pbest(i, :) = x(i, :);
            end
            if fitness > gbest_fitness
                gbest_fitness = fitness;
                gbest = x(i, :);
            end
        end

        for i = 1:n_particles
            r1 = rand(1, D);
            r2 = rand(1, D);
            v(i, :) = omega * v(i, :) + ...
                      c1 * r1 .* (pbest(i, :) - x(i, :)) + ...
                      c2 * r2 .* (gbest - x(i, :));
            x(i, :) = x(i, :) + v(i, :);
        end

        W_best = decode_particle(gbest, M, K);
        W_best = repair_power_constraint(W_best, Pmax);
        [~, R_k_best] = compute_sinr_rate(W_best, h, sigma2, K);
        [L_sense_best, ~] = compute_sensing_loss(W_best, theta, P_des, M);

        fitness_hist(iter) = gbest_fitness;
        sumrate_hist(iter) = sum(R_k_best);
        sensing_hist(iter) = L_sense_best;
    end
end

function [fitness_hist, sumrate_hist, sensing_hist, W_best] = ...
    run_ldiw_pso(n_particles, max_iter, D, M, K, omega_max, omega_min, c1, c2, ...
                 h, sigma2, gamma_k, lambda, Pmax, theta, P_des, alpha, c_s)

    x = rand(n_particles, D) * 2 - 1;
    v = zeros(n_particles, D);

    pbest = x;
    pbest_fitness = -inf(n_particles, 1);
    gbest = zeros(1, D);
    gbest_fitness = -inf;

    fitness_hist = zeros(max_iter, 1);
    sumrate_hist = zeros(max_iter, 1);
    sensing_hist = zeros(max_iter, 1);

    for iter = 1:max_iter
        omega = omega_max - (iter - 1) / (max_iter - 1) * (omega_max - omega_min);

        for i = 1:n_particles
            W = decode_particle(x(i, :), M, K);
            W = repair_power_constraint(W, Pmax);

            [SINR, R_k] = compute_sinr_rate(W, h, sigma2, K);
            [L_sense, ~] = compute_sensing_loss(W, theta, P_des, M);
            P_penalty = compute_penalty(SINR, gamma_k, lambda, K);

            fitness = alpha * sum(R_k) - (1 - alpha) * c_s * L_sense - P_penalty;

            if fitness > pbest_fitness(i)
                pbest_fitness(i) = fitness;
                pbest(i, :) = x(i, :);
            end
            if fitness > gbest_fitness
                gbest_fitness = fitness;
                gbest = x(i, :);
            end
        end

        for i = 1:n_particles
            r1 = rand(1, D);
            r2 = rand(1, D);
            v(i, :) = omega * v(i, :) + ...
                      c1 * r1 .* (pbest(i, :) - x(i, :)) + ...
                      c2 * r2 .* (gbest - x(i, :));
            x(i, :) = x(i, :) + v(i, :);
        end

        W_best = decode_particle(gbest, M, K);
        W_best = repair_power_constraint(W_best, Pmax);
        [~, R_k_best] = compute_sinr_rate(W_best, h, sigma2, K);
        [L_sense_best, ~] = compute_sensing_loss(W_best, theta, P_des, M);

        fitness_hist(iter) = gbest_fitness;
        sumrate_hist(iter) = sum(R_k_best);
        sensing_hist(iter) = L_sense_best;
    end
end

function [fitness_hist, sumrate_hist, sensing_hist, W_best] = ...
    run_constriction_pso(n_particles, max_iter, D, M, K, chi, c1, c2, ...
                         h, sigma2, gamma_k, lambda, Pmax, theta, P_des, alpha, c_s)

    x = rand(n_particles, D) * 2 - 1;
    v = zeros(n_particles, D);

    pbest = x;
    pbest_fitness = -inf(n_particles, 1);
    gbest = zeros(1, D);
    gbest_fitness = -inf;

    fitness_hist = zeros(max_iter, 1);
    sumrate_hist = zeros(max_iter, 1);
    sensing_hist = zeros(max_iter, 1);

    for iter = 1:max_iter
        for i = 1:n_particles
            W = decode_particle(x(i, :), M, K);
            W = repair_power_constraint(W, Pmax);

            [SINR, R_k] = compute_sinr_rate(W, h, sigma2, K);
            [L_sense, ~] = compute_sensing_loss(W, theta, P_des, M);
            P_penalty = compute_penalty(SINR, gamma_k, lambda, K);

            fitness = alpha * sum(R_k) - (1 - alpha) * c_s * L_sense - P_penalty;

            if fitness > pbest_fitness(i)
                pbest_fitness(i) = fitness;
                pbest(i, :) = x(i, :);
            end
            if fitness > gbest_fitness
                gbest_fitness = fitness;
                gbest = x(i, :);
            end
        end

        for i = 1:n_particles
            r1 = rand(1, D);
            r2 = rand(1, D);
            v(i, :) = chi * (v(i, :) + ...
                             c1 * r1 .* (pbest(i, :) - x(i, :)) + ...
                             c2 * r2 .* (gbest - x(i, :)));
            x(i, :) = x(i, :) + v(i, :);
        end

        W_best = decode_particle(gbest, M, K);
        W_best = repair_power_constraint(W_best, Pmax);
        [~, R_k_best] = compute_sinr_rate(W_best, h, sigma2, K);
        [L_sense_best, ~] = compute_sensing_loss(W_best, theta, P_des, M);

        fitness_hist(iter) = gbest_fitness;
        sumrate_hist(iter) = sum(R_k_best);
        sensing_hist(iter) = L_sense_best;
    end
end

%% ================================================================
%  Helper Functions
% ================================================================
function W = decode_particle(x, M, K)
    D_half = M * K;
    W_real = reshape(x(1:D_half), M, K);
    W_imag = reshape(x(D_half+1:end), M, K);
    W = W_real + 1i * W_imag;
end

function W = repair_power_constraint(W, Pmax)
    % Total power = ||W||_F^2
    P_current = norm(W, 'fro')^2;
    if P_current > Pmax
        W = W * sqrt(Pmax / P_current);
    end
end

function [SINR, R_k] = compute_sinr_rate(W, h, sigma2, K)
    SINR = zeros(K, 1);
    R_k = zeros(K, 1);

    for k = 1:K
        signal_power = abs(h(:, k)' * W(:, k))^2;

        interference = 0;
        for j = 1:K
            if j ~= k
                interference = interference + abs(h(:, k)' * W(:, j))^2;
            end
        end

        SINR(k) = signal_power / (interference + sigma2);
        R_k(k) = log2(1 + SINR(k));
    end
end

function [L_sense, P_theta] = compute_sensing_loss(W, theta, P_des, M)
    Rx = W * W';  % transmit covariance
    L = length(theta);
    P_theta = zeros(L, 1);

    for l = 1:L
        a = exp(1i * pi * (0:M-1)' * sin(theta(l))); % ULA steering vector
        P_theta(l) = real(a' * Rx * a);
    end

    L_sense = sum((P_theta - P_des).^2);
end

function P_penalty = compute_penalty(SINR, gamma_k, lambda, K)
    v_k = max(0, gamma_k - SINR);
    P_penalty = lambda * sum(v_k.^2);
end

%% ================================================================
%  Plot Formatting Helpers
% ================================================================
function apply_ieee_style()
    set(groot,'defaultFigureColor','w');
    set(groot,'defaultAxesColor','w');
    set(groot,'defaultAxesFontName','Times New Roman');
    set(groot,'defaultTextFontName','Times New Roman');

    set(groot,'defaultAxesFontSize',11);
    set(groot,'defaultTextFontSize',11);
    set(groot,'defaultAxesLabelFontSizeMultiplier',1.15);
    set(groot,'defaultAxesTitleFontSizeMultiplier',1.15);

    set(groot,'defaultAxesXColor','k');
    set(groot,'defaultAxesYColor','k');
    set(groot,'defaultAxesLineWidth',0.9);
    set(groot,'defaultLineLineWidth',1.2);

    set(groot,'defaultAxesGridAlpha',0.15);
    set(groot,'defaultAxesMinorGridAlpha',0.10);

    set(groot,'defaultAxesTickDir','out');
    set(groot,'defaultAxesTickLength',[0.015 0.015]);

    set(groot,'defaultAxesTickLabelInterpreter','latex');
    set(groot,'defaultTextInterpreter','latex');
    set(groot,'defaultLegendInterpreter','latex');
end

function format_axes_common(max_iter)
    ax = gca;
    ax.FontSize = 11;
    ax.LineWidth = 0.9;
    ax.TickDir = 'out';
    ax.TickLength = [0.015 0.015];
    ax.GridAlpha = 0.15;

    ax.XLim = [1 max_iter];
    ax.XTick = 0:20:max_iter;
end

function set_legend_white(lgd)
    lgd.Box = 'on';
    lgd.Color = 'w';
    lgd.TextColor = 'k';
    lgd.EdgeColor = [0.3 0.3 0.3];
end
