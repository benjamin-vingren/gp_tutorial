import numpy as np
from sklearn.gaussian_process.kernels import RBF
import matplotlib.pyplot as plt


def rbf_kernel(x1, x2, length=1, sigma=1000):
    cov = np.zeros([len(x1), len(x2)])
    for i in range(len(x1)):
        for j in range(len(x2)):
            cov[i, j] = sigma * np.exp(- (x1[i] - x2[j])**2 / (2 * length**2))
    return cov


# Assume we have one feature X with 100 points
X = np.linspace(5, 10, 100).reshape(-1, 1)

# Create the covariance matrix using an RBF kernel (100x100)
cov = rbf_kernel(X, X)

# Assume a mean function m(x) with zero everywhere
means = np.zeros(len(X))

# Draw 1000 samples from each point (1000x100 matrix)
y = np.random.multivariate_normal(mean=means, cov=cov, size=1000)

# Example for two points to show that this is a multivariate normal
# distribution where points nearby are correlated and points far away are not.

# 1000 y from point 0 and point 90
plt.figure()
plt.scatter(y[:, 0], y[:, 90], label='Low correlation (two points far apart)')
plt.xlabel('$y(X_0)$')
plt.ylabel('$y(X_{90})$')
plt.legend()

# 1000 y from point 0 and point 5
plt.figure()
plt.scatter(y[:, 0], y[:, 5], label='High correlation (two points nearby)')
plt.xlabel('$y(X_0)$')
plt.ylabel('$y(X_{5})$')
plt.legend()

# Plot the a few of the drawn samples for each point
plt.figure()
plt.plot(X, y[0, :].T, color='k', linestyle='-', alpha=0.2, label='GP prior samples')
plt.plot(X, y[1:20, :].T, color='k', linestyle='-', alpha=0.2)
plt.plot(X, means, color='C0', label='GP prior mean')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()

# Now let's create posterior predictions from our GP
# Assume we have some observations D = {x_obs, y_obs}
x_obs = np.linspace(5, 10, 5).reshape(-1, 1)
y_obs = 4 * np.array([0.5, 1.8, 2.2, 3.4, 0.9]).reshape(-1, 1)
plt.plot(x_obs, y_obs, color='C1', label='observed', marker='.', linestyle='None')


# The posterior distribution p(f | D) is a GP with mean function
cov1 = rbf_kernel(X, x_obs)  # covariance of all possible X points vs. observations
cov2 = rbf_kernel(x_obs, x_obs)  # covariance of observations
means_posterior = np.matmul(np.matmul(cov1, np.linalg.inv(cov2 + np.identity(len(cov2)))), y_obs)

# and a kernel [1]
cov_posterior = cov - np.matmul(
    np.matmul(cov1, np.linalg.inv(cov2 + np.identity(len(cov2)))), cov1.T)

# [1] E. Schulz et al. / Journal of Mathematical Psychology 85 (2018) 1-16 / eqns. 4-5


# Draw samples from the posterior multivariate normal
y_predicted = np.random.multivariate_normal(means_posterior.squeeze(), cov_posterior, size=20)

plt.figure()
plt.plot(X, y_predicted.T[:, 0], color='k', alpha=0.2, label='GP posterior samples')
plt.plot(X, y_predicted.T[:, 1:], color='k', alpha=0.2)
plt.plot(X, means_posterior, label='GP posterior mean')
plt.plot(x_obs, y_obs, color='C1', marker='.', linestyle='None', label='observed')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
