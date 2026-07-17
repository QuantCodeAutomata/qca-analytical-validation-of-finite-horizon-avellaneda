# Repository Knowledge Base

## Project Overview
Analytical validation and Monte Carlo simulation of the finite-horizon Avellaneda-Stoikov (AS) market-making model.

## Key Equations
- Reservation price: r(s,q,t) = s - q*gamma*sigma^2*(T-t)
- Reservation ask: r^a = s + ((1-2q)*gamma*sigma^2*(T-t))/2
- Reservation bid: r^b = s + ((-1-2q)*gamma*sigma^2*(T-t))/2
- c_gamma = (1/gamma)*ln(1+gamma/k)
- Spread (full): gamma*sigma^2*(T-t) + 2/gamma*ln(1+gamma/k)
- Spread (table/constant): 2/gamma*ln(1+gamma/k)

## Parameters
- s0=100, T=1, sigma=2, A=140, k=1.5
- gamma values: 0.01, 0.1, 0.5
- Simulation: dt=0.005, N=200, M=1000

## Module Structure
- src/formulas.py: Core AS analytical formulas
- src/symbolic_tests.py: SymPy symbolic derivations
- src/appendix_model.py: GBM mean-variance appendix model
- src/parameters.py: Model parameters dataclass
- src/strategies.py: Quoting strategies (inventory/symmetric, equation/table modes)
- src/simulator.py: Vectorized Monte Carlo simulation engine
- src/metrics.py: Performance metrics computation
- src/plotting.py: Visualization utilities
- src/intensity_calibration.py: Exponential intensity calibration (pareto_mle, fit_log_impact, calibrate_exponential_intensity, derive_power_law_intensity, synthetic_calibration_illustration, validate_calibrated_params, bootstrap_intensity_params)

## Exp 2 Monte Carlo Simulation (exp/run_exp2.py)
- Sweeps modes=['equation','table'], gammas=[0.1,0.01,0.5], strategies=['inventory','symmetric']
- Seeds: inventory=42, symmetric=43 (deterministic, same across gamma values)
- simulate_paths() returns dict: 'pi_T' (M,), 'q_T' (M,), 'path' (N+1 arrays: t,S,q,x,r,p_ask,p_bid)
- Path[0] is the representative path; all random variables (epsilon,uniform_a,uniform_b) pre-drawn as (N,M) arrays
- Terminal PnL: Pi_T = x_N + q_N * S_N
- Fill prob warning threshold: 0.2 (fires once per call, fills still applied when p>1 via Bernoulli comparison)
- 'table' mode is the better match to paper targets (total deviation ~21.7 vs ~38.0 for 'equation' mode)
- gamma=0.5 inventory table mode gives mean~23.7 (vs paper 33.92) — difference due to seed/aggressive forced-liquidation below mid when inventory builds
- Outputs: exp2_summary_equation.csv, exp2_summary_table.csv, exp2_path_gamma01.png, exp2_hist_gamma{01,001,05}.png, exp2_spread_comparison.png, exp2_report.md

## Exp 3 Intensity Calibration (run_exp3.py)
- Synthetic-illustrative mode: no empirical data needed
- alpha_values = [1.53, 1.4, 1.5]; K_values = 1.5/alpha (back-computed so k≈1.5)
- Lambda = 140 * 1.53 = 214.2 (implied from A=140, alpha=1.53, A=Lambda/alpha)
- Key formulae: k = alpha*K, A = Lambda/alpha
- Power-law alternative (beta=0.5 sqr-root impact): lambda(delta) = B*delta^(-alpha/beta)
- Outputs: exp3_calibration.csv, exp3_intensity_curves.png, exp3_intensity_comparison.png, exp3_report.md

## Exp 1 Analytical Validation (exp/run_exp1.py)
- Runs 6 SymPy symbolic tests (all expected to PASS) + 165 numeric grid checks (all PASS at tol 1e-8)
- Indifference checks are done in log-space: |log(-v_lhs) - log(-v_rhs)| to avoid exp overflow for extreme q
  (max observed residual ~1e-14, algebraically zero)
- spread_table values for [0.01, 0.1, 0.5]: ≈ [1.33, 1.29, 1.15] (match paper table)
- spread_full(t=0) - spread_table = gamma*sigma^2*T: [0.04, 0.40, 2.00]
- Flag: equation_faithful (model implements full time-varying spread, not just table approximation)
- Outputs: results/exp1_summary.csv, results/exp1_audit.md

## Exp 4 GBM Mean-Variance Appendix (exp/run_exp4.py)
- appendix_value = x + q*s - (gamma/2)*q^2*s^2*(exp(sigma^2*(T-t))-1)  [positive-signed unlike CARA]
- Indifference checks use direct appendix_value comparison (no log-space needed, no exp overflow)
- Boundary: R^a, R^b → s as t → T because exp(sigma^2*(T-t))-1 → 0  (confirmed for all q)
- GBM variance = s^2*(exp(sigma^2*(T-t))-1) >> sigma^2*(T-t) for s=100, sigma=2
  (ratio ~63,618x at t=0.25), so reservation prices are far outside normal bid-ask range
- Same sign pattern as main model: R^a > s for q < 1/2, R^b < s for q > -1/2
- Scale discrepancy suggests paper appendix uses relative sigma (sigma_GBM = sigma_ABM/s)
- All 66 indifference checks PASS at tol 1e-6 (residuals are machine epsilon)
- Outputs: results/exp4_summary.csv, results/exp4_report.md

## Symbolic Test Design (src/symbolic_tests.py)
- verify_inactive_value: MGF of Gaussian E[exp(a*Z)] = exp(a*mu + 0.5*a^2*var) with a=-gamma*q
- verify_reservation_ask/bid: solved in log-space (linear equation in r_a/r_b), avoids SymPy exp issues
- verify_c_gamma: substitute c_gamma = ln(1+gamma/k)/gamma into FOC (not solve); FOC simplifies to 0
- All symbols defined with positive/real assumptions for clean simplification
- Spread identity: delta^a+delta^b collapses to gamma*sigma^2*(T-t)+2/gamma*ln(1+gamma/k) via sp.expand

## Known Issues
- Paper inconsistency: full spread formula gamma*sigma^2*(T-t)+2c_gamma is time-varying but table values use only 2c_gamma
- 'equation-faithful' mode uses full time-varying spread; 'table-faithful' mode uses constant 2c_gamma spread

## Testing
- Run: pytest tests/ -v
- Tolerances: 1e-10 for algebraic identities, 1e-8 for floating-point checks
