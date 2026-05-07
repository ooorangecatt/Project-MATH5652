"""
Supplemental Appendix Code
Project: When Do Standard MCMC Diagnostics Fail to Detect Poor Mixing?

This script implements a controlled simulation study for four MCMC diagnostic experiments:

Experiment 1: Correlated Gaussian target
Experiment 2: Multimodal Gaussian mixture target
Experiment 3: Heavy-tailed Student-t target
Experiment 4: Neal's funnel distribution (optional geometry-pathology experiment)

The purpose is not to introduce a new sampler. Instead, this code studies when standard
MCMC diagnostics, such as acceptance rate, trace plots, autocorrelation, ESS, and R-hat,
may fail to detect poor global mixing.

The code is written to be reproducible and to generate figures/tables that can be placed
in a workshop-style supplemental appendix.

Author: <Your Name>
"""

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 0. Global settings
# ============================================================

RANDOM_SEED = 123
np.random.seed(RANDOM_SEED)

OUTPUT_DIR = "/Users/ooorangecatt/Documents/山财/明尼苏达大学双城分校/2026Spring/MATH5652/final_proj/mcmc_diagnostic_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. Basic utility functions
# ============================================================

def normal_logpdf(x, mean=0.0, sd=1.0):
    """
    Log-density of a univariate normal distribution.

    Parameters
    ----------
    x : float or np.ndarray
        Evaluation point.
    mean : float
        Mean of the normal distribution.
    sd : float
        Standard deviation of the normal distribution.

    Returns
    -------
    float or np.ndarray
        Log-density value.
    """
    return -0.5 * np.log(2 * np.pi * sd**2) - 0.5 * ((x - mean) / sd) ** 2


def logsumexp_two(a, b):
    """
    Stable log(exp(a) + exp(b)) for two scalar log-values.

    This is used for the Gaussian mixture log-density to avoid numerical underflow.
    """
    m = max(a, b)
    return m + np.log(np.exp(a - m) + np.exp(b - m))


def autocorrelation_1d(x, max_lag=100):
    """
    Estimate the sample autocorrelation function for a one-dimensional chain.

    Parameters
    ----------
    x : np.ndarray
        One-dimensional MCMC samples.
    max_lag : int
        Maximum lag used for autocorrelation.

    Returns
    -------
    np.ndarray
        Autocorrelation values from lag 0 to max_lag.
    """
    x = np.asarray(x)
    x = x - np.mean(x)
    n = len(x)
    var = np.dot(x, x) / n

    if var == 0:
        return np.ones(max_lag + 1)

    acf = []
    for lag in range(max_lag + 1):
        if lag == 0:
            acf.append(1.0)
        else:
            cov = np.dot(x[:-lag], x[lag:]) / (n - lag)
            acf.append(cov / var)

    return np.array(acf)


def effective_sample_size_1d(x, max_lag=100):
    """
    Estimate effective sample size (ESS) using the initial positive autocorrelation idea.

    This is a simple implementation for educational and appendix purposes. In production
    Bayesian workflows, packages such as ArviZ, Stan, or posterior provide more robust
    bulk ESS and tail ESS estimates.

    Parameters
    ----------
    x : np.ndarray
        One-dimensional MCMC samples.
    max_lag : int
        Maximum lag used in the autocorrelation calculation.

    Returns
    -------
    float
        Estimated effective sample size.
    """
    x = np.asarray(x)
    n = len(x)
    acf = autocorrelation_1d(x, max_lag=max_lag)

    # Sum positive autocorrelations only.
    positive_sum = 0.0
    for lag in range(1, len(acf)):
        if acf[lag] <= 0:
            break
        positive_sum += acf[lag]

    ess = n / (1.0 + 2.0 * positive_sum)
    return max(1.0, min(float(ess), float(n)))


def rhat(chains):
    """
    Compute the basic split-chain R-hat diagnostic for multiple chains.

    Parameters
    ----------
    chains : np.ndarray
        Array with shape (num_chains, num_samples).

    Returns
    -------
    float
        Basic R-hat value.

    Notes
    -----
    This is the classical R-hat implementation. It is intentionally simple because one
    goal of this project is to study cases where basic diagnostics can be misleading.
    """
    chains = np.asarray(chains)
    m, n = chains.shape

    chain_means = np.mean(chains, axis=1)
    chain_vars = np.var(chains, axis=1, ddof=1)

    B = n * np.var(chain_means, ddof=1)
    W = np.mean(chain_vars)

    if W == 0:
        return np.nan

    var_hat = ((n - 1) / n) * W + (1 / n) * B
    return float(np.sqrt(var_hat / W))


def summarize_chains(chains, true_mean=None, true_var=None, max_lag=100):
    """
    Compute common scalar diagnostics for multiple MCMC chains.

    Parameters
    ----------
    chains : np.ndarray
        Array with shape (num_chains, num_samples).
    true_mean : float or None
        Known target mean. Used to compute mean error.
    true_var : float or None
        Known target variance. Used to compute variance error.
    max_lag : int
        Maximum lag for ESS calculation.

    Returns
    -------
    dict
        Dictionary of diagnostic summaries.
    """
    chains = np.asarray(chains)
    pooled = chains.reshape(-1)

    output = {
        "sample_mean": np.mean(pooled),
        "sample_var": np.var(pooled, ddof=1),
        "rhat": rhat(chains),
        "mean_ess": np.mean([effective_sample_size_1d(c, max_lag=max_lag) for c in chains]),
        "min_ess": np.min([effective_sample_size_1d(c, max_lag=max_lag) for c in chains])
    }

    if true_mean is not None:
        output["mean_error"] = abs(output["sample_mean"] - true_mean)

    if true_var is not None:
        output["var_error"] = abs(output["sample_var"] - true_var)

    return output


def save_trace_plot(chains, title, filename, ylabel="x"):
    """
    Save a trace plot for multiple chains.
    """
    plt.figure(figsize=(9, 4))
    for i in range(chains.shape[0]):
        plt.plot(chains[i], alpha=0.75, linewidth=0.8, label=f"chain {i+1}")
    plt.title(title)
    plt.xlabel("Iteration")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()


def save_histogram(samples, title, filename, bins=60, density=True):
    """
    Save a histogram of pooled MCMC samples.
    """
    plt.figure(figsize=(7, 4))
    plt.hist(samples, bins=bins, density=density, alpha=0.75)
    plt.title(title)
    plt.xlabel("Sample value")
    plt.ylabel("Density" if density else "Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()


def save_heatmap(df, row_col, col_col, value_col, title, filename):
    """
    Save a heatmap from a long-format DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format table.
    row_col : str
        Column to use as heatmap rows.
    col_col : str
        Column to use as heatmap columns.
    value_col : str
        Column to use as heatmap values.
    title : str
        Plot title.
    filename : str
        Output filename.
    """
    table = df.pivot(index=row_col, columns=col_col, values=value_col)

    plt.figure(figsize=(7, 5))
    im = plt.imshow(table.values, aspect="auto", origin="lower")
    plt.colorbar(im, label=value_col)

    plt.xticks(np.arange(table.shape[1]), table.columns)
    plt.yticks(np.arange(table.shape[0]), table.index)

    plt.xlabel(col_col)
    plt.ylabel(row_col)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()


# ============================================================
# 2. Random-Walk Metropolis sampler
# ============================================================

def random_walk_metropolis(log_target, x0, num_samples, proposal_sd, burn_in=0):
    """
    Random-Walk Metropolis sampler for a univariate or multivariate target distribution.

    Parameters
    ----------
    log_target : callable
        Function that returns the log-density up to an additive constant.
    x0 : float or np.ndarray
        Initial state.
    num_samples : int
        Number of post-burn-in samples to keep.
    proposal_sd : float
        Standard deviation of Gaussian random-walk proposal.
    burn_in : int
        Number of initial samples discarded.

    Returns
    -------
    samples : np.ndarray
        MCMC samples.
    accept_rate : float
        Acceptance rate after burn-in and sampling period.
    """
    x = np.array(x0, dtype=float)
    if x.ndim == 0:
        x = x.reshape(1)

    total_iters = num_samples + burn_in
    samples = []
    accepted = 0

    current_logp = log_target(x)

    for t in range(total_iters):
        proposal = x + np.random.normal(0, proposal_sd, size=x.shape)
        proposal_logp = log_target(proposal)

        log_alpha = proposal_logp - current_logp

        if np.log(np.random.uniform()) < log_alpha:
            x = proposal
            current_logp = proposal_logp
            if t >= burn_in:
                accepted += 1

        if t >= burn_in:
            samples.append(x.copy())

    samples = np.array(samples)

    if samples.shape[2:] == ():
        samples = samples.squeeze()

    accept_rate = accepted / num_samples
    return samples, accept_rate


# ============================================================
# 3. Experiment 1: Correlated Gaussian target
# ============================================================

def correlated_gaussian_logpdf(x, rho):
    """
    Log-density of a two-dimensional correlated Gaussian target.

    Target:
        X ~ N(0, [[1, rho], [rho, 1]])

    This experiment studies whether standard diagnostics detect slow exploration when
    the target distribution becomes highly correlated.
    """
    x = np.asarray(x)
    inv_factor = 1.0 / (1.0 - rho**2)

    quad = inv_factor * (x[0]**2 - 2 * rho * x[0] * x[1] + x[1]**2)
    log_det = np.log(1.0 - rho**2)

    return -0.5 * (2 * np.log(2 * np.pi) + log_det + quad)


def gibbs_correlated_gaussian(rho, x0, num_samples, burn_in=0):
    """
    Gibbs sampler for the two-dimensional correlated Gaussian target.

    Conditional distributions:
        X1 | X2 = x2 ~ N(rho*x2, 1-rho^2)
        X2 | X1 = x1 ~ N(rho*x1, 1-rho^2)
    """
    x = np.array(x0, dtype=float)
    total_iters = num_samples + burn_in
    samples = []

    conditional_sd = math.sqrt(1.0 - rho**2)

    for t in range(total_iters):
        x[0] = np.random.normal(rho * x[1], conditional_sd)
        x[1] = np.random.normal(rho * x[0], conditional_sd)

        if t >= burn_in:
            samples.append(x.copy())

    return np.array(samples)


def run_experiment_correlated_gaussian():
    """
    Run Experiment 1.

    The experiment compares Random-Walk Metropolis and Gibbs sampling under increasing
    correlation rho. The expected failure mode is slow movement along the narrow direction
    of the target distribution.
    """
    print("Running Experiment 1: Correlated Gaussian target")

    rhos = [0.0, 0.5, 0.9, 0.99]
    proposal_sds = [0.2, 0.5, 1.0]
    num_chains = 4
    num_samples = 3000
    burn_in = 1000

    rows = []

    for rho in rhos:
        for proposal_sd in proposal_sds:
            chains_x1 = []
            accept_rates = []

            for chain_id in range(num_chains):
                x0 = np.random.normal(0, 3, size=2)
                samples, acc = random_walk_metropolis(
                    log_target=lambda z, rho=rho: correlated_gaussian_logpdf(z, rho),
                    x0=x0,
                    num_samples=num_samples,
                    proposal_sd=proposal_sd,
                    burn_in=burn_in
                )
                chains_x1.append(samples[:, 0])
                accept_rates.append(acc)

            chains_x1 = np.array(chains_x1)
            summary = summarize_chains(chains_x1, true_mean=0.0, true_var=1.0)

            rows.append({
                "target": "correlated_gaussian",
                "sampler": "RWM",
                "rho": rho,
                "proposal_sd": proposal_sd,
                "accept_rate": np.mean(accept_rates),
                **summary
            })

        # Gibbs sampler does not have an acceptance rate.
        chains_x1 = []
        for chain_id in range(num_chains):
            x0 = np.random.normal(0, 3, size=2)
            samples = gibbs_correlated_gaussian(
                rho=rho,
                x0=x0,
                num_samples=num_samples,
                burn_in=burn_in
            )
            chains_x1.append(samples[:, 0])

        chains_x1 = np.array(chains_x1)
        summary = summarize_chains(chains_x1, true_mean=0.0, true_var=1.0)

        rows.append({
            "target": "correlated_gaussian",
            "sampler": "Gibbs",
            "rho": rho,
            "proposal_sd": np.nan,
            "accept_rate": np.nan,
            **summary
        })

        if rho in [0.9, 0.99]:
            save_trace_plot(
                chains_x1,
                title=f"Experiment 1: Gibbs trace plot, rho={rho}",
                filename=f"exp1_gibbs_trace_rho_{rho}.png",
                ylabel="x1"
            )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "experiment1_correlated_gaussian.csv"), index=False)
    return df


# ============================================================
# 4. Experiment 2: Multimodal Gaussian mixture target
# ============================================================

def bimodal_mixture_logpdf(x, a):
    """
    Log-density of a symmetric bimodal Gaussian mixture.

    Target:
        pi(x) = 0.5*N(-a, 1) + 0.5*N(a, 1)

    The true mean is 0 and the true variance is 1 + a^2.

    This experiment is the main diagnostic-failure experiment. A chain may stay inside
    one mode for a long time, creating local stability but poor global mixing.
    """
    x = float(np.asarray(x).reshape(-1)[0])
    left = np.log(0.5) + normal_logpdf(x, mean=-a, sd=1.0)
    right = np.log(0.5) + normal_logpdf(x, mean=a, sd=1.0)
    return logsumexp_two(left, right)


def mode_coverage_ratio(samples, a):
    """
    Compute mode coverage ratio for a symmetric bimodal target.

    We classify samples with x < 0 as left-mode samples and x >= 0 as right-mode samples.
    A chain covers both modes if it has at least one sample on both sides.

    Returns
    -------
    float
        0.5 if only one mode is visited, 1.0 if both modes are visited.
    """
    samples = np.asarray(samples).reshape(-1)
    visited_left = np.any(samples < 0)
    visited_right = np.any(samples >= 0)
    return (int(visited_left) + int(visited_right)) / 2.0


def mode_weight_error(samples):
    """
    Compute mode weight error for a symmetric two-mode distribution.

    True mode weights are (0.5, 0.5). If all samples stay in one mode, the error is 1.
    """
    samples = np.asarray(samples).reshape(-1)
    w_left = np.mean(samples < 0)
    w_right = 1.0 - w_left
    return abs(w_left - 0.5) + abs(w_right - 0.5)


def diagnostic_failure_rule(summary, coverage, weight_error, accept_rate):
    """
    Define a diagnostic failure event.

    A diagnostic failure occurs when standard diagnostics appear acceptable but
    ground-truth-based metrics show poor global sampling.

    This function is intentionally simple and transparent. The thresholds can be changed
    in sensitivity analysis.

    Standard diagnostics appear acceptable if:
        R-hat < 1.05
        mean ESS > 300
        0.15 < acceptance rate < 0.75

    Ground truth says bad if:
        mode coverage ratio < 1
        OR mode weight error > 0.4
        OR mean error > 0.5
    """
    standard_good = (
        (summary["rhat"] < 1.05) and
        (summary["mean_ess"] > 300) and
        (0.15 < accept_rate < 0.75)
    )

    ground_truth_bad = (
        (coverage < 1.0) or
        (weight_error > 0.4) or
        (summary.get("mean_error", 0.0) > 0.5)
    )

    return int(standard_good and ground_truth_bad)


def run_experiment_bimodal_mixture():
    """
    Run Experiment 2.

    This is the central experiment for the paper. It tests whether common diagnostics
    can miss poor mixing when all chains are trapped in the same mode.

    Two initialization designs are used:
        same_mode: all chains start near -a
        dispersed: half chains start near -a and half near +a
    """
    print("Running Experiment 2: Bimodal Gaussian mixture target")

    separations = [2, 4, 6, 8]
    proposal_sds = [0.5, 1.0, 2.0, 4.0]
    init_designs = ["same_mode", "dispersed"]

    num_chains = 4
    num_samples = 4000
    burn_in = 1000
    num_replications = 50

    rows = []

    for a in separations:
        true_mean = 0.0
        true_var = 1.0 + a**2

        for proposal_sd in proposal_sds:
            for init_design in init_designs:
                failure_list = []

                for rep in range(num_replications):
                    chains = []
                    accept_rates = []

                    for chain_id in range(num_chains):
                        if init_design == "same_mode":
                            x0 = np.array([-a])
                        else:
                            if chain_id < num_chains // 2:
                                x0 = np.array([-a])
                            else:
                                x0 = np.array([a])

                        samples, acc = random_walk_metropolis(
                            log_target=lambda z, a=a: bimodal_mixture_logpdf(z, a),
                            x0=x0,
                            num_samples=num_samples,
                            proposal_sd=proposal_sd,
                            burn_in=burn_in
                        )

                        chains.append(samples.reshape(-1))
                        accept_rates.append(acc)

                    chains = np.array(chains)
                    pooled = chains.reshape(-1)

                    summary = summarize_chains(chains, true_mean=true_mean, true_var=true_var)
                    coverage = mode_coverage_ratio(pooled, a)
                    weight_error = mode_weight_error(pooled)
                    avg_accept = np.mean(accept_rates)
                    failure = diagnostic_failure_rule(summary, coverage, weight_error, avg_accept)
                    failure_list.append(failure)

                    rows.append({
                        "target": "bimodal_mixture",
                        "sampler": "RWM",
                        "a": a,
                        "proposal_sd": proposal_sd,
                        "init_design": init_design,
                        "replication": rep,
                        "accept_rate": avg_accept,
                        "mode_coverage": coverage,
                        "mode_weight_error": weight_error,
                        "diagnostic_failure": failure,
                        **summary
                    })

                # Save example trace plots only for a few representative settings.
                if a in [4, 8] and proposal_sd in [1.0, 2.0] and init_design == "same_mode":
                    save_trace_plot(
                        chains,
                        title=f"Experiment 2: Bimodal trace, a={a}, proposal_sd={proposal_sd}, {init_design}",
                        filename=f"exp2_trace_a_{a}_sd_{proposal_sd}_{init_design}.png",
                        ylabel="x"
                    )
                    save_histogram(
                        pooled,
                        title=f"Experiment 2: Bimodal histogram, a={a}, proposal_sd={proposal_sd}, {init_design}",
                        filename=f"exp2_hist_a_{a}_sd_{proposal_sd}_{init_design}.png"
                    )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "experiment2_bimodal_mixture_full.csv"), index=False)

    failure_df = (
        df.groupby(["a", "proposal_sd", "init_design"])["diagnostic_failure"]
        .mean()
        .reset_index()
        .rename(columns={"diagnostic_failure": "failure_rate"})
    )

    failure_df.to_csv(os.path.join(OUTPUT_DIR, "experiment2_failure_rates.csv"), index=False)

    for init_design in init_designs:
        sub = failure_df[failure_df["init_design"] == init_design]
        save_heatmap(
            sub,
            row_col="a",
            col_col="proposal_sd",
            value_col="failure_rate",
            title=f"Experiment 2: Diagnostic failure rate ({init_design})",
            filename=f"exp2_failure_heatmap_{init_design}.png"
        )

    return df, failure_df


# ============================================================
# 5. Experiment 3: Heavy-tailed Student-t target
# ============================================================

def student_t_logpdf(x, nu):
    """
    Log-density of Student-t distribution up to constants.

    Target:
        X ~ t_nu

    The constant is omitted because Random-Walk Metropolis only requires log-density
    differences.
    """
    x = float(np.asarray(x).reshape(-1)[0])
    return -0.5 * (nu + 1) * np.log(1 + (x**2) / nu)


def student_t_tail_probability(nu, threshold=5.0, grid_max=200.0, num_grid=200000):
    """
    Numerically approximate P(|X| > threshold) for Student-t_nu.

    This avoids dependence on scipy and keeps the script minimal. For more precise
    work, scipy.stats.t.sf can be used.
    """
    grid = np.linspace(-grid_max, grid_max, num_grid)
    log_density = np.array([student_t_logpdf(x, nu) for x in grid])

    # Normalize numerically.
    density_unnormalized = np.exp(log_density - np.max(log_density))
    dx = grid[1] - grid[0]
    z = np.sum(density_unnormalized) * dx
    density = density_unnormalized / z

    tail_prob = np.sum(density[np.abs(grid) > threshold]) * dx
    return float(tail_prob)


def run_experiment_student_t():
    """
    Run Experiment 3.

    This experiment tests whether standard diagnostics detect poor tail exploration.
    Instead of only estimating the mean, it estimates tail probability P(|X| > 5),
    which is more meaningful for heavy-tailed targets.
    """
    print("Running Experiment 3: Heavy-tailed Student-t target")

    nus = [1, 2, 5, 30]
    proposal_sds = [0.5, 1.0, 2.0, 4.0]
    threshold = 5.0

    num_chains = 4
    num_samples = 4000
    burn_in = 1000
    num_replications = 30

    rows = []

    true_tail_probs = {
        nu: student_t_tail_probability(nu, threshold=threshold)
        for nu in nus
    }

    for nu in nus:
        for proposal_sd in proposal_sds:
            for rep in range(num_replications):
                chains = []
                accept_rates = []

                for chain_id in range(num_chains):
                    x0 = np.array([np.random.normal(0, 2)])
                    samples, acc = random_walk_metropolis(
                        log_target=lambda z, nu=nu: student_t_logpdf(z, nu),
                        x0=x0,
                        num_samples=num_samples,
                        proposal_sd=proposal_sd,
                        burn_in=burn_in
                    )
                    chains.append(samples.reshape(-1))
                    accept_rates.append(acc)

                chains = np.array(chains)
                pooled = chains.reshape(-1)

                # For nu <= 1, the true mean is undefined. We therefore avoid using
                # mean error as the main criterion for the Cauchy case.
                true_mean = 0.0 if nu > 1 else None
                true_var = nu / (nu - 2) if nu > 2 else None

                summary = summarize_chains(chains, true_mean=true_mean, true_var=true_var)

                estimated_tail_prob = np.mean(np.abs(pooled) > threshold)
                tail_error = abs(estimated_tail_prob - true_tail_probs[nu])

                rows.append({
                    "target": "student_t",
                    "sampler": "RWM",
                    "nu": nu,
                    "proposal_sd": proposal_sd,
                    "replication": rep,
                    "accept_rate": np.mean(accept_rates),
                    "true_tail_prob": true_tail_probs[nu],
                    "estimated_tail_prob": estimated_tail_prob,
                    "tail_error": tail_error,
                    **summary
                })

            if nu in [1, 2] and proposal_sd in [1.0, 2.0]:
                save_trace_plot(
                    chains,
                    title=f"Experiment 3: Student-t trace, nu={nu}, proposal_sd={proposal_sd}",
                    filename=f"exp3_trace_nu_{nu}_sd_{proposal_sd}.png",
                    ylabel="x"
                )
                save_histogram(
                    pooled,
                    title=f"Experiment 3: Student-t histogram, nu={nu}, proposal_sd={proposal_sd}",
                    filename=f"exp3_hist_nu_{nu}_sd_{proposal_sd}.png"
                )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "experiment3_student_t.csv"), index=False)

    return df


# ============================================================
# 6. Experiment 4: Neal's funnel distribution
# ============================================================

def funnel_logpdf(z):
    """
    Log-density of a two-dimensional Neal's funnel distribution.

    A simple two-dimensional funnel:
        y ~ N(0, 3^2)
        x | y ~ N(0, exp(y))

    The narrow neck of the funnel creates difficult geometry. This experiment is useful
    as an optional demonstration of geometric pathologies in MCMC.

    Parameters
    ----------
    z : np.ndarray
        z[0] = y, z[1] = x
    """
    z = np.asarray(z)
    y = z[0]
    x = z[1]

    logp_y = normal_logpdf(y, mean=0.0, sd=3.0)

    # x | y has variance exp(y), so standard deviation is exp(y/2).
    # log p(x | y) = -0.5*log(2*pi*exp(y)) - x^2/(2*exp(y))
    logp_x_given_y = -0.5 * np.log(2 * np.pi) - 0.5 * y - 0.5 * x**2 / np.exp(y)

    return logp_y + logp_x_given_y


def run_experiment_funnel():
    """
    Run Experiment 4.

    This optional experiment shows that even in two dimensions, target geometry can
    produce poor mixing. Random-Walk Metropolis may struggle to move between the wide
    mouth and narrow neck of the funnel.
    """
    print("Running Experiment 4: Neal's funnel distribution")

    proposal_sds = [0.2, 0.5, 1.0, 2.0]
    num_chains = 4
    num_samples = 5000
    burn_in = 1000
    num_replications = 20

    rows = []

    for proposal_sd in proposal_sds:
        for rep in range(num_replications):
            chains_y = []
            chains_x = []
            accept_rates = []

            for chain_id in range(num_chains):
                x0 = np.array([
                    np.random.normal(0, 3),
                    np.random.normal(0, 1)
                ])

                samples, acc = random_walk_metropolis(
                    log_target=funnel_logpdf,
                    x0=x0,
                    num_samples=num_samples,
                    proposal_sd=proposal_sd,
                    burn_in=burn_in
                )

                chains_y.append(samples[:, 0])
                chains_x.append(samples[:, 1])
                accept_rates.append(acc)

            chains_y = np.array(chains_y)
            chains_x = np.array(chains_x)

            summary_y = summarize_chains(chains_y, true_mean=0.0, true_var=9.0)
            summary_x = summarize_chains(chains_x, true_mean=0.0, true_var=None)

            rows.append({
                "target": "funnel",
                "sampler": "RWM",
                "proposal_sd": proposal_sd,
                "replication": rep,
                "accept_rate": np.mean(accept_rates),
                "y_rhat": summary_y["rhat"],
                "y_mean_ess": summary_y["mean_ess"],
                "y_mean_error": summary_y["mean_error"],
                "y_var_error": summary_y["var_error"],
                "x_rhat": summary_x["rhat"],
                "x_mean_ess": summary_x["mean_ess"]
            })

        if proposal_sd in [0.5, 1.0]:
            save_trace_plot(
                chains_y,
                title=f"Experiment 4: Funnel y trace, proposal_sd={proposal_sd}",
                filename=f"exp4_funnel_y_trace_sd_{proposal_sd}.png",
                ylabel="y"
            )

            plt.figure(figsize=(6, 5))
            pooled_y = chains_y.reshape(-1)
            pooled_x = chains_x.reshape(-1)
            plt.scatter(pooled_y, pooled_x, s=3, alpha=0.25)
            plt.title(f"Experiment 4: Funnel samples, proposal_sd={proposal_sd}")
            plt.xlabel("y")
            plt.ylabel("x")
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, f"exp4_funnel_scatter_sd_{proposal_sd}.png"), dpi=300)
            plt.close()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "experiment4_funnel.csv"), index=False)

    return df


# ============================================================
# 7. Main script
# ============================================================

def main():
    """
    Run all experiments and save output files.

    Output files include:
        - CSV result tables
        - trace plots
        - histograms
        - failure-rate heatmaps

    The result tables can be summarized in the main paper, while full tables and figures
    can be included in the Supplemental Appendix.
    """
    exp1 = run_experiment_correlated_gaussian()
    exp2_full, exp2_failure = run_experiment_bimodal_mixture()
    exp3 = run_experiment_student_t()
    exp4 = run_experiment_funnel()

    # Save a compact summary of key output files.
    summary = pd.DataFrame({
        "experiment": [
            "Experiment 1",
            "Experiment 2",
            "Experiment 2 failure rates",
            "Experiment 3",
            "Experiment 4"
        ],
        "output_file": [
            "experiment1_correlated_gaussian.csv",
            "experiment2_bimodal_mixture_full.csv",
            "experiment2_failure_rates.csv",
            "experiment3_student_t.csv",
            "experiment4_funnel.csv"
        ]
    })

    summary.to_csv(os.path.join(OUTPUT_DIR, "output_file_summary.csv"), index=False)

    print("All experiments completed.")
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
