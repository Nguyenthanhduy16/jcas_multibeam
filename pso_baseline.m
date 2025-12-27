%% ================================================================
%  PSO Algorithm for Joint Communication and Sensing (JCAS)
%  + Full Evaluation Suite (Monte Carlo, Feasibility, Boxplot, CDF,
%    Mean±Std convergence, Trade-off alpha sweep, Runtime stats)
%
%  HOW TO RUN:
%   1) Save this file as:  pso_jcas_full_eval.m
%   2) Run in MATLAB:      pso_jcas_full_eval
%
%  Notes:
%   - Uses ULA steering vector a(theta) = exp(j*pi*n*sin(theta))
%   - Fitness = alpha*SumRate - (1-alpha)*c_s*SensingLoss - Penalty(QoS)
% ================================================================

clear; clc; close all;

%% ===== White theme for paper (global defaults) =====
set(groot, 'defaultFigureColor', 'w');
set(groot, 'defaultAxesColor', 'w');
set(groot, 'defaultAxesXColor', 'k');
set(groot, 'defaultAxesYColor', 'k');
set(groot, 'defaultAxesZColor', 'k');
set(groot, 'defaultTextColor', 'k');
set(groot, 'defaultLegendTextColor', 'k');
set(groot, 'defaultAxesGridColor', [0.7 0.7 0.7]);
set(groot, 'defaultAxesMinorGridColor', [0.85 0.85 0.85]);

%% =========================
%  System Parameters
% =========================
M = 4;          % Number of antennas at BS
K = 3;          % Number of users
Pmax = 10;      % Maximum transmit power (Watts)
sigma2 = 0.1;   % Noise power

% QoS requirements (SINR thresholds in linear scale)
gamma_k = 2 * ones(K, 1);  % e.g., ~3 dB for all users

% Sensing parameters
L = 36;                         % Number of angles for beampattern
theta = linspace(-pi/2, pi/2, L);  % Angle grid [rad]
P_des = ones(L, 1);             % Desired beampattern (example: uniform)

% JCAS trade-off parameter
alpha = 0.7;     % favors communication
c_s = 1;         % scaling for sensing loss

%% =========================
%  PSO Parameters
% =========================
n_particles = 30;   % Swarm size
max_iter = 100;     % Iterations
omega = 0.7;        % Inertia weight (baseline constant)
c1 = 1.5;           % Cognitive coefficient
c2 = 1.5;           % Social coefficient
lambda = 10;        % Penalty coefficient for QoS constraint

%% =========================
%  Evaluation Settings
% =========================
N_runs = 50;         % Monte Carlo runs (paper: 30-200)
base_seed = 42;

do_single_run_plots = true;     % to reproduce 4-panel figure for 1 run
do_mc_plots = true;             % mean±std + boxplot + CDF
do_alpha_sweep = true;          % trade-off curve

%% ================================================================
%  (Optional) Single Run Demo Plots (like your 4 subplots)
% ================================================================
if do_single_run_plots
    out1 = run_pso_once(M,K,Pmax,sigma2,gamma_k,theta,P_des,alpha,c_s, ...
                        n_particles,max_iter,omega,c1,c2,lambda,base_seed);

    figure('Position', [100, 100, 1200, 800]);

    % Subplot 1: Fitness convergence
    subplot(2, 2, 1);
    plot(1:max_iter, out1.fitness_history, 'b-', 'LineWidth', 2);
    grid on; xlabel('Iteration'); ylabel('Fitness Value');
    title('PSO Fitness Convergence');

    % Subplot 2: Sum-rate evolution
    subplot(2, 2, 2);
    plot(1:max_iter, out1.sum_rate_history, 'r-', 'LineWidth', 2);
    grid on; xlabel('Iteration'); ylabel('Sum-Rate (bps/Hz)');
    title('Communication Performance');

    % Subplot 3: Sensing loss evolution
    subplot(2, 2, 3);
    plot(1:max_iter, out1.sensing_loss_history, 'g-', 'LineWidth', 2);
    grid on; xlabel('Iteration'); ylabel('Sensing Loss');
    title('Sensing Performance');

    % Subplot 4: Actual vs Desired Beampattern
    subplot(2, 2, 4);
    plot(out1.theta*180/pi, P_des, 'b--', 'LineWidth', 2); hold on;
    plot(out1.theta*180/pi, out1.P_actual, 'r-', 'LineWidth', 2);
    grid on; xlabel('Angle (degrees)'); ylabel('Beampattern Power');
    title('Beampattern Comparison');
    legend('Desired', 'Actual', 'Location', 'best');

    fprintf('\n========== Single Run Results ==========\n');
    fprintf('Sum-Rate: %.4f bps/Hz\n', out1.sum_rate);
    fprintf('Min-Rate: %.4f bps/Hz\n', out1.min_rate);
    fprintf('Sensing Loss: %.4f\n', out1.sensing_loss);
    fprintf('Beampattern MSE: %.4e\n', out1.bmse);
    fprintf('QoS violation: %.4e\n', out1.qos_violation);
    fprintf('Feasible (all SINR>=gamma): %d\n', out1.feasible);
    fprintf('Runtime: %.4f s\n', out1.runtime);
end

%% ================================================================
%  Monte Carlo Evaluation (Robustness + Feasibility Ratio)
% ================================================================
SR   = zeros(N_runs,1);
MR   = zeros(N_runs,1);
SL   = zeros(N_runs,1);
BMSE = zeros(N_runs,1);
SLL  = zeros(N_runs,1);
QOSV = zeros(N_runs,1);
RT   = zeros(N_runs,1);
FEAS = false(N_runs,1);

fit_hist_all = zeros(max_iter, N_runs);
sr_hist_all  = zeros(max_iter, N_runs);
sl_hist_all  = zeros(max_iter, N_runs);

for r = 1:N_runs
    out = run_pso_once(M,K,Pmax,sigma2,gamma_k,theta,P_des,alpha,c_s, ...
                       n_particles,max_iter,omega,c1,c2,lambda,base_seed + r);

    SR(r)   = out.sum_rate;
    MR(r)   = out.min_rate;
    SL(r)   = out.sensing_loss;
    BMSE(r) = out.bmse;
    SLL(r)  = out.sll;
    QOSV(r) = out.qos_violation;
    RT(r)   = out.runtime;
    FEAS(r) = out.feasible;

    fit_hist_all(:,r) = out.fitness_history;
    sr_hist_all(:,r)  = out.sum_rate_history;
    sl_hist_all(:,r)  = out.sensing_loss_history;
end

feas_ratio = mean(FEAS);

fprintf('\n===== Monte Carlo Results (%d runs) =====\n', N_runs);
fprintf('Feasibility ratio = %.2f%%\n', 100*feas_ratio);
fprintf('Sum-rate:    mean=%.4f, std=%.4f\n', mean(SR), std(SR));
fprintf('Min-rate:    mean=%.4f, std=%.4f\n', mean(MR), std(MR));
fprintf('SensingLoss: mean=%.4f, std=%.4f\n', mean(SL), std(SL));
fprintf('BMSE:        mean=%.4e, std=%.4e\n', mean(BMSE), std(BMSE));
fprintf('QoS viol.:   mean=%.4e, std=%.4e\n', mean(QOSV), std(QOSV));
fprintf('Runtime:     mean=%.4f s, std=%.4f s\n', mean(RT), std(RT));

% Table I style summary
T = table(mean(SR), std(SR), mean(MR), std(MR), mean(SL), std(SL), ...
          mean(BMSE), std(BMSE), feas_ratio, mean(RT), std(RT), ...
          'VariableNames', {'SR_mean','SR_std','MR_mean','MR_std','SL_mean','SL_std', ...
                            'BMSE_mean','BMSE_std','FeasRatio','RT_mean','RT_std'});
disp(T);

%% ================================================================
%  MC Plots: Mean±Std convergence + Boxplot + CDF
% ================================================================
if do_mc_plots
    fit_mean = mean(fit_hist_all,2); fit_std = std(fit_hist_all,0,2);
    sr_mean  = mean(sr_hist_all,2);  sr_std  = std(sr_hist_all,0,2);
    sl_mean  = mean(sl_hist_all,2);  sl_std  = std(sl_hist_all,0,2);

    figure('Position',[100 100 1150 360]);

    subplot(1,3,1);
    plot(1:max_iter, fit_mean, 'LineWidth', 1.8); hold on;
    plot(1:max_iter, fit_mean+fit_std, '--', 'LineWidth', 1.2);
    plot(1:max_iter, fit_mean-fit_std, '--', 'LineWidth', 1.2);
    grid on; xlabel('Iteration'); ylabel('Fitness');
    title('Convergence (mean \pm std)');

    subplot(1,3,2);
    plot(1:max_iter, sr_mean, 'LineWidth', 1.8); hold on;
    plot(1:max_iter, sr_mean+sr_std, '--', 'LineWidth', 1.2);
    plot(1:max_iter, sr_mean-sr_std, '--', 'LineWidth', 1.2);
    grid on; xlabel('Iteration'); ylabel('Sum-rate (bps/Hz)');
    title('Sum-rate (mean \pm std)');

    subplot(1,3,3);
    plot(1:max_iter, sl_mean, 'LineWidth', 1.8); hold on;
    plot(1:max_iter, sl_mean+sl_std, '--', 'LineWidth', 1.2);
    plot(1:max_iter, sl_mean-sl_std, '--', 'LineWidth', 1.2);
    grid on; xlabel('Iteration'); ylabel('Sensing loss');
    title('Sensing loss (mean \pm std)');

    figure('Position',[100 100 950 360]);

    subplot(1,2,1);
    boxplot(SR);
    grid on; ylabel('Sum-rate (bps/Hz)');
    title('Boxplot of Sum-rate');

    subplot(1,2,2);
    [fs, xs] = ecdf(SR);
    plot(xs, fs, 'LineWidth', 1.8);
    grid on; xlabel('Sum-rate (bps/Hz)'); ylabel('CDF');
    title('CDF of Sum-rate');
end

%% ================================================================
%  Trade-off Curve: alpha sweep (Pareto-like)
% ================================================================
if do_alpha_sweep
    alphas = 0.0:0.1:1.0;
    SR_a = zeros(numel(alphas),1);
    SL_a = zeros(numel(alphas),1);
    FR_a = zeros(numel(alphas),1);

    % You can reduce runs here to speed up (but paper prefers >=30)
    N_runs_alpha = max(20, round(N_runs/2));

    for ia = 1:numel(alphas)
        a = alphas(ia);

        SR_tmp = zeros(N_runs_alpha,1);
        SL_tmp = zeros(N_runs_alpha,1);
        FE_tmp = false(N_runs_alpha,1);

        for r = 1:N_runs_alpha
            out = run_pso_once(M,K,Pmax,sigma2,gamma_k,theta,P_des,a,c_s, ...
                               n_particles,max_iter,omega,c1,c2,lambda,1000 + ia*100 + r);
            SR_tmp(r) = out.sum_rate;
            SL_tmp(r) = out.sensing_loss;
            FE_tmp(r) = out.feasible;
        end

        SR_a(ia) = mean(SR_tmp);
        SL_a(ia) = mean(SL_tmp);
        FR_a(ia) = mean(FE_tmp);
    end

    figure('Position',[100 100 520 420]);
    plot(SL_a, SR_a, '-o', 'LineWidth', 1.8);
    grid on;
    xlabel('Sensing loss'); ylabel('Sum-rate (bps/Hz)');
    title('Trade-off curve (alpha sweep)');

    figure('Position',[650 100 520 420]);
    plot(alphas, FR_a, '-o', 'LineWidth', 1.8);
    grid on;
    xlabel('\alpha'); ylabel('Feasibility ratio');
    title('Feasibility vs \alpha');
end

%% ================================================================
%  END OF SCRIPT
%  Helper functions are below (MATLAB allows local functions in scripts)
% ================================================================


%% ================================================================
%  One-run PSO function
% ================================================================
function out = run_pso_once(M,K,Pmax,sigma2,gamma_k,theta,P_des,alpha,c_s, ...
                            n_particles,max_iter,omega,c1,c2,lambda,seed)

    rng(seed);

    % Channel (Rayleigh)
    h = (randn(M, K) + 1i*randn(M, K)) / sqrt(2);

    % Dimension (real-coded)
    D = 2*M*K;

    % Init swarm
    x = rand(n_particles, D) * 2 - 1;
    v = zeros(n_particles, D);

    pbest = x;
    pbest_fitness = -inf(n_particles, 1);
    gbest = zeros(1, D);
    gbest_fitness = -inf;

    % History
    fitness_history = zeros(max_iter, 1);
    sum_rate_history = zeros(max_iter, 1);
    sensing_loss_history = zeros(max_iter, 1);
    qos_violation_history = zeros(max_iter, 1);

    tStart = tic;

    for iter = 1:max_iter

        for i = 1:n_particles
            % Decode -> W
            W = decode_particle(x(i, :), M, K);

            % Power repair
            W = repair_power_constraint(W, Pmax);

            % Comm metrics
            [SINR, R_k] = compute_sinr_rate(W, h, sigma2, K);
            sum_rate = sum(R_k);

            % Sensing metrics
            [L_sense, ~] = compute_sensing_loss(W, theta, P_des, M);

            % QoS penalty
            P_penalty = compute_penalty(SINR, gamma_k, lambda);

            % Fitness
            fitness = alpha * sum_rate - (1 - alpha) * c_s * L_sense - P_penalty;

            % pbest
            if fitness > pbest_fitness(i)
                pbest_fitness(i) = fitness;
                pbest(i, :) = x(i, :);
            end

            % gbest
            if fitness > gbest_fitness
                gbest_fitness = fitness;
                gbest = x(i, :);
            end
        end

        % Velocity + position update
        for i = 1:n_particles
            r1 = rand(1, D);
            r2 = rand(1, D);

            v(i, :) = omega * v(i, :) + ...
                      c1 * r1 .* (pbest(i, :) - x(i, :)) + ...
                      c2 * r2 .* (gbest - x(i, :));

            x(i, :) = x(i, :) + v(i, :);
        end

        % Track best
        W_best = decode_particle(gbest, M, K);
        W_best = repair_power_constraint(W_best, Pmax);
        [SINR_best, R_k_best] = compute_sinr_rate(W_best, h, sigma2, K);
        [L_sense_best, ~] = compute_sensing_loss(W_best, theta, P_des, M);

        qos_violation = sum(max(0, gamma_k - SINR_best));

        fitness_history(iter) = gbest_fitness;
        sum_rate_history(iter) = sum(R_k_best);
        sensing_loss_history(iter) = L_sense_best;
        qos_violation_history(iter) = qos_violation;
    end

    runtime = toc(tStart);

    % Final decode
    W_opt = decode_particle(gbest, M, K);
    W_opt = repair_power_constraint(W_opt, Pmax);
    [SINR_opt, R_k_opt] = compute_sinr_rate(W_opt, h, sigma2, K);
    [L_sense_opt, P_actual] = compute_sensing_loss(W_opt, theta, P_des, M);

    % Feasibility
    feasible = all(SINR_opt >= gamma_k);

    % Beampattern metrics
    bmse = mean((P_actual - P_des).^2);  % normalized by L (mean)
    % SLL (simple version): max sidelobe excluding a presumed mainlobe at 0 deg
    theta_deg = theta*180/pi;
    theta0 = 0;       % deg
    main_bw = 10;     % +/- deg
    mask_main = abs(theta_deg - theta0) <= main_bw;
    mask_side = ~mask_main;
    if any(mask_side)
        sll = max(P_actual(mask_side));
    else
        sll = max(P_actual);
    end

    out = struct();
    out.sum_rate = sum(R_k_opt);
    out.min_rate = min(R_k_opt);
    out.sensing_loss = L_sense_opt;
    out.bmse = bmse;
    out.sll = sll;
    out.qos_violation = sum(max(0, gamma_k - SINR_opt));
    out.feasible = feasible;
    out.runtime = runtime;

    out.fitness_history = fitness_history;
    out.sum_rate_history = sum_rate_history;
    out.sensing_loss_history = sensing_loss_history;
    out.qos_violation_history = qos_violation_history;

    out.P_actual = P_actual;
    out.theta = theta;
end

%% ================================================================
%  Helper: Decode particle to complex W
% ================================================================
function W = decode_particle(x, M, K)
    D_half = M * K;
    W_real = reshape(x(1:D_half), M, K);
    W_imag = reshape(x(D_half+1:end), M, K);
    W = W_real + 1i * W_imag;
end

%% ================================================================
%  Helper: Repair power constraint (scaling)
% ================================================================
function W = repair_power_constraint(W, Pmax)
    % Total power = ||W||_F^2  (same as sum over all entries |w|^2)
    P_current = norm(W, 'fro')^2;
    if P_current > Pmax
        W = W * sqrt(Pmax / P_current);
    end
end

%% ================================================================
%  Helper: Compute SINR and rates
% ================================================================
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

%% ================================================================
%  Helper: Sensing loss via beampattern matching
% ================================================================
function [L_sense, P_theta] = compute_sensing_loss(W, theta, P_des, M)
    Rx = W * W';  % transmit covariance

    L = length(theta);
    P_theta = zeros(L, 1);

    for l = 1:L
        a = exp(1i * pi * (0:M-1)' * sin(theta(l)));  % ULA steering vector
        P_theta(l) = real(a' * Rx * a);
    end

    L_sense = sum((P_theta - P_des).^2);
end

%% ================================================================
%  Helper: Penalty for QoS constraints
% ================================================================
function P_penalty = compute_penalty(SINR, gamma_k, lambda)
    v_k = max(0, gamma_k - SINR);
    P_penalty = lambda * sum(v_k.^2);
end
