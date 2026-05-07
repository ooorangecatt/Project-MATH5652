import os
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(5652)

# set work dir
WORK_DIR = "/Users/ooorangecatt/Documents/GitHub/Project-MATH5652"
FIG_DIR = WORK_DIR + "/figures"
os.chdir(WORK_DIR)

# log density of a bivariate normal distribution
def bvnorm_logpdf(x, mean, cov):
    x = np.array(x)
    mean = np.array(mean)
    d = len(mean)
    diff = x - mean
    inv_cov = np.linalg.inv(cov)
    det_cov = np.linalg.det(cov)
    return -0.5 * (d * np.log(2 * np.pi) + np.log(det_cov) + diff.T @ inv_cov @ diff)

# Random-Walk Metropolis-Hastings sampler
def random_walk_mh(log_target, start, n_iter, proposal_sd):
    samples = np.zeros((n_iter, len(start)))
    samples[0] = start
    accept = 0
    for i in range(1, n_iter):
        current = samples[i - 1]
        proposal = current + np.random.normal(0, proposal_sd, size=len(start))
        log_ratio = log_target(proposal) - log_target(current)
        # MH acceptance step
        if np.log(np.random.rand()) < log_ratio:
            samples[i] = proposal
            accept += 1
        else:
            samples[i] = current
    # accept rate
    accept_rate = accept / (n_iter - 1)
    return samples, accept_rate

# Gibbs sampler for correlated bivariate normal
def gibbs_normal(rho, start, n_iter):
    samples = np.zeros((n_iter, 2))
    samples[0] = start
    cond_sd = np.sqrt(1 - rho ** 2)
    for i in range(1, n_iter):
        old_x, old_y = samples[i - 1]
        new_x = np.random.normal(rho * old_y, cond_sd)
        new_y = np.random.normal(rho * new_x, cond_sd)
        samples[i, :] = [new_x, new_y]
    return samples

# sample autocorrelation for one coordinate
def acf(x, max_lag=100):
    x = np.array(x)
    x = x - np.mean(x)
    denom = np.sum(x ** 2)
    values = np.zeros(max_lag + 1)
    values[0] = 1
    for lag in range(1, max_lag + 1):
        values[lag] = np.sum(x[:-lag] * x[lag:]) / denom
    return values

# simple ESS approximation using positive autocorrelations
def ess(x, max_lag=100):
    acf_values = acf(x, max_lag)
    s = 0
    for r in acf_values[1:]:
        if r > 0:
            s += r
        else:
            break
    return len(x) / (1 + 2 * s)

def mc_error(samples, true_mean):
    return np.mean(samples, axis=0) - true_mean

# Experiment 1: correlated bivariate normal
# parameter setting
rho = 0.9
mean = np.array([0.0, 0.0])
cov = np.array([[1.0, rho], [rho, 1.0]])
n1 = 10000

def log_target_gaussian(x):
    return bvnorm_logpdf(x, mean, cov)

# RW MH
mh_gaussian, mh_gaussian_acc = random_walk_mh(
    log_target_gaussian,
    start=np.array([3.0, -3.0]),
    n_iter=n1,
    proposal_sd=0.5
)

# Gibbs
gibbs_gaussian = gibbs_normal(
    rho=rho,
    start=np.array([3.0, -3.0]),
    n_iter=n1
)

# trace plot
plt.figure(figsize=(12, 5))
plt.plot(mh_gaussian[:, 0], label="Random-Walk MH", linewidth=0.8)
plt.plot(gibbs_gaussian[:, 0], label="Gibbs Sampling", linewidth=0.8, alpha=0.8)
plt.xlabel("Iteration")
plt.ylabel("x-coordinate")
plt.title("Trace Plot for Correlated Bivariate Normal Target")
plt.legend()
plt.tight_layout()
plt.savefig("figures/gaussian_trace.png", dpi=300)
plt.show()
plt.close()

# trajectory plots
plt.figure(figsize=(6, 6))
plt.plot(mh_gaussian[:, 0], mh_gaussian[:, 1], linewidth=0.5, alpha=0.7)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Sample Trajectory: Random-Walk MH")
plt.tight_layout()
plt.savefig("figures/mh_gaussian_trajectory.png", dpi=300)
plt.show()
plt.close()

plt.figure(figsize=(6, 6))
plt.plot(gibbs_gaussian[:, 0], gibbs_gaussian[:, 1], linewidth=0.5, alpha=0.7)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Sample Trajectory: Gibbs Sampling")
plt.tight_layout()
plt.savefig("figures/gibbs_gaussian_trajectory.png", dpi=300)
plt.show()
plt.close()

# autocorrelation plot
mh_gaussian_acf = acf(mh_gaussian[:, 0])
gibbs_gaussian_acf = acf(gibbs_gaussian[:, 0])

plt.figure(figsize=(8, 4))
plt.plot(mh_gaussian_acf, label="Random-Walk MH")
plt.plot(gibbs_gaussian_acf, label="Gibbs Sampling")
plt.xlabel("Lag")
plt.ylabel("Autocorrelation")
plt.title("Autocorrelation for Correlated Gaussian Target")
plt.legend()
plt.tight_layout()
plt.savefig("figures/gaussian_acf.png", dpi=300)
plt.show()
plt.close()

mh_gaussian_ess = ess(mh_gaussian[:, 0])
gibbs_gaussian_ess = ess(gibbs_gaussian[:, 0])

mh_gaussian_error = mc_error(mh_gaussian, np.array([0.0, 0.0]))
gibbs_gaussian_error = mc_error(gibbs_gaussian, np.array([0.0, 0.0]))

# Experiment 2: multimodal distribution
# parameter settings
mu1 = np.array([-3.0, -3.0])
mu2 = np.array([3.0, 3.0])
mix_cov = np.array([[1.0, 0.0], [0.0, 1.0]])
n2 = 10000

# log density for a two-component Gaussian mixture
def log_target_mixture(x):
    log_1 = np.log(0.5) + bvnorm_logpdf(x, mu1, mix_cov)
    log_2 = np.log(0.5) + bvnorm_logpdf(x, mu2, mix_cov)
    # log-sum-exp for numerical stability
    m = max(log_1, log_2)
    return m + np.log(np.exp(log_1 - m) + np.exp(log_2 - m))

mix_small, mix_small_acc = random_walk_mh(
    log_target_mixture,
    start=np.array([-3.0, -3.0]),
    n_iter=n2,
    proposal_sd=1.0
)

mix_middle, mix_middle_acc = random_walk_mh(
    log_target_mixture,
    start=np.array([-3.0, -3.0]),
    n_iter=n2,
    proposal_sd=2.5
)

mix_large, mix_large_acc = random_walk_mh(
    log_target_mixture,
    start=np.array([-3.0, -3.0]),
    n_iter=n2,
    proposal_sd=5.0
)

# trace plot for multimodal target
plt.figure(figsize=(12, 5))
plt.plot(mix_small[:, 0], label="proposal sd = 1.0", linewidth=0.8, alpha=0.8)
plt.plot(mix_middle[:, 0], label="proposal sd = 2.5", linewidth=0.8, alpha=0.8)
plt.plot(mix_large[:, 0], label="proposal sd = 5.0", linewidth=0.8, alpha=0.8)
plt.xlabel("Iteration")
plt.ylabel("x-coordinate")
plt.title("Trace Plot for Multimodal Target")
plt.legend()
plt.tight_layout()
plt.savefig("figures/mixture_trace.png", dpi=300)
plt.show()
plt.close()

# trajectory plots for mixture target
plt.figure(figsize=(6, 6))
plt.plot(mix_small[:, 0], mix_small[:, 1], linewidth=0.5, alpha=0.7)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Multimodal Target, Proposal SD = 1.0")
plt.tight_layout()
plt.savefig("figures/mixture_trajectory_small.png", dpi=300)
plt.show()
plt.close()

plt.figure(figsize=(6, 6))
plt.plot(mix_middle[:, 0], mix_middle[:, 1], linewidth=0.5, alpha=0.7)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Multimodal Target, Proposal SD = 2.5")
plt.tight_layout()
plt.savefig("figures/mixture_trajectory_middle.png", dpi=300)
plt.show()
plt.close()

plt.figure(figsize=(6, 6))
plt.plot(mix_large[:, 0], mix_large[:, 1], linewidth=0.5, alpha=0.7)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Multimodal Target, Proposal SD = 5.0")
plt.tight_layout()
plt.savefig("figures/mixture_trajectory_large.png", dpi=300)
plt.show()
plt.close()

# autocorrelation for mixture target
mix_small_acf = acf(mix_small[:, 0])
mix_middle_acf = acf(mix_middle[:, 0])
mix_large_acf = acf(mix_large[:, 0])

plt.figure(figsize=(8, 4))
plt.plot(mix_small_acf, label="proposal sd = 1.0")
plt.plot(mix_middle_acf, label="proposal sd = 2.5")
plt.plot(mix_large_acf, label="proposal sd = 5.0")
plt.xlabel("Lag")
plt.ylabel("Autocorrelation")
plt.title("Autocorrelation for Multimodal Target")
plt.legend()
plt.tight_layout()
plt.savefig("figures/mixture_acf.png", dpi=300)
plt.show()
plt.close()

mix_small_ess = ess(mix_small[:, 0])
mix_middle_ess = ess(mix_middle[:, 0])
mix_large_ess = ess(mix_large[:, 0])

mix_small_error = mc_error(mix_small, np.array([0.0, 0.0]))
mix_middle_error = mc_error(mix_middle, np.array([0.0, 0.0]))
mix_large_error = mc_error(mix_large, np.array([0.0, 0.0]))

# Results
print("\nExperiment 1: Correlated Bivariate Normal")
print(f"Random-Walk MH acceptance rate: {mh_gaussian_acc:.4f}")
print(f"Random-Walk MH ESS for x: {mh_gaussian_ess:.2f}")
print(f"Gibbs Sampling ESS for x: {gibbs_gaussian_ess:.2f}")
print(f"Random-Walk MH MC error: ({mh_gaussian_error[0]:.4f}, {mh_gaussian_error[1]:.4f})")
print(f"Gibbs Sampling MC error: ({gibbs_gaussian_error[0]:.4f}, {gibbs_gaussian_error[1]:.4f})")

print("\nExperiment 2: Multimodal Distribution")
print(f"Proposal SD = 1.0 acceptance rate: {mix_small_acc:.4f}")
print(f"Proposal SD = 2.5 acceptance rate: {mix_middle_acc:.4f}")
print(f"Proposal SD = 5.0 acceptance rate: {mix_large_acc:.4f}")
print(f"Proposal SD = 1.0 ESS for x: {mix_small_ess:.2f}")
print(f"Proposal SD = 2.5 ESS for x: {mix_middle_ess:.2f}")
print(f"Proposal SD = 5.0 ESS for x: {mix_large_ess:.2f}")
print(f"Proposal SD = 1.0 MC error: ({mix_small_error[0]:.4f}, {mix_small_error[1]:.4f})")
print(f"Proposal SD = 2.5 MC error: ({mix_middle_error[0]:.4f}, {mix_middle_error[1]:.4f})")
print(f"Proposal SD = 5.0 MC error: ({mix_large_error[0]:.4f}, {mix_large_error[1]:.4f})")