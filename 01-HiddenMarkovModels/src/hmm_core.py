import numpy as np

class HMM:
    def __init__(self, A, B, pi):
        self.A = A
        self.B = B
        self.pi = pi

    def forward(self, obs):
        N = len(self.pi)
        T = len(obs)

        alpha = np.zeros((T, N))
        alpha[0] = self.pi * self.B[:, obs[0]]

        for t in range(1, T):
            for j in range(N):
                alpha[t, j] = np.sum(alpha[t-1] * self.A[:, j]) * self.B[j, obs[t]]

        return np.log(np.sum(alpha[-1]) + 1e-12)

    def viterbi(self, obs):
        N = len(self.pi)
        T = len(obs)

        dp = np.zeros((T, N))
        ptr = np.zeros((T, N), dtype=int)

        dp[0] = np.log(self.pi + 1e-12) + np.log(self.B[:, obs[0]] + 1e-12)

        for t in range(1, T):
            for j in range(N):
                vals = dp[t-1] + np.log(self.A[:, j] + 1e-12)
                ptr[t, j] = np.argmax(vals)
                dp[t, j] = np.max(vals) + np.log(self.B[j, obs[t]] + 1e-12)

        states = [np.argmax(dp[-1])]
        for t in reversed(range(1, T)):
            states.append(ptr[t, states[-1]])

        return list(reversed(states))

    def baum_welch(self, sequences, n_iter=100):
        N = len(self.pi)

        for _ in range(n_iter):
            A_num = np.zeros_like(self.A)
            A_den = np.zeros(N)

            B_num = np.zeros_like(self.B)
            B_den = np.zeros(N)

            pi_new = np.zeros(N)

            for obs in sequences:
                T = len(obs)

                # Forward
                alpha = np.zeros((T, N))
                alpha[0] = self.pi * self.B[:, obs[0]]
                for t in range(1, T):
                    for j in range(N):
                        alpha[t, j] = np.sum(alpha[t-1] * self.A[:, j]) * self.B[j, obs[t]]

                # Backward
                beta = np.zeros((T, N))
                beta[-1] = 1
                for t in reversed(range(T-1)):
                    for i in range(N):
                        beta[t, i] = np.sum(self.A[i] * self.B[:, obs[t+1]] * beta[t+1])

                # Gamma
                gamma = alpha * beta
                gamma /= gamma.sum(axis=1, keepdims=True) + 1e-12

                # Xi
                xi = np.zeros((T-1, N, N))
                for t in range(T-1):
                    denom = np.sum(alpha[t] * self.A * self.B[:, obs[t+1]] * beta[t+1])
                    for i in range(N):
                        numer = alpha[t, i] * self.A[i] * self.B[:, obs[t+1]] * beta[t+1]
                        xi[t, i] = numer / (denom + 1e-12)

                pi_new += gamma[0]

                for i in range(N):
                    for j in range(N):
                        A_num[i, j] += np.sum(xi[:, i, j])
                    A_den[i] += np.sum(gamma[:-1, i])

                for t in range(T):
                    B_num[:, obs[t]] += gamma[t]
                    B_den += gamma[t]

            self.pi = pi_new / len(sequences)
            self.A = A_num / (A_den[:, None] + 1e-12)
            self.B = B_num / (B_den[:, None] + 1e-12)