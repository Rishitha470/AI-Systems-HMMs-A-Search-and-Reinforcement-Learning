import numpy as np
from src.hmm_core import HMM


def encode_observations(raw_sequence):
    encoded = []

    for log in raw_sequence:
        f = log["failed_logins"]
        b = log["bytes_sent"]
        d = log["dns_queries"]

        # base bins
        f_bin = min(f // 3, 3)
        b_bin = min(b // 10000, 3)
        d_bin = min(d // 50, 3)

        # structured encoding (max < 50)
        val = f_bin * 9 + b_bin * 3 + d_bin
        encoded.append(val)

    return encoded


def build_model(encoded_sequences):
    np.random.seed(42)

    n_states = 3

    max_obs = max(max(seq) for seq in encoded_sequences if seq)
    n_obs = max_obs + 1

    # -------- TRANSITION MATRIX --------
    A = np.array([
        [0.7, 0.2, 0.1],
        [0.2, 0.6, 0.2],
        [0.1, 0.3, 0.6]
    ])

    # -------- EMISSION MATRIX (IMPORTANT FIX) --------
    B = np.zeros((n_states, n_obs))

    for seq in encoded_sequences:
        for obs in seq:
            if obs < n_obs // 3:
                B[0][obs] += 1
            elif obs < 2 * n_obs // 3:
                B[1][obs] += 1
            else:
                B[2][obs] += 1

    # smoothing to avoid zeros
    B += 1e-3
    B /= B.sum(axis=1, keepdims=True)

    # -------- INITIAL STATE --------
    pi = np.array([0.6, 0.3, 0.1])

    return HMM(A, B, pi)


def detect_intrusion(model, sequence):
    if len(sequence) == 0:
        return -1e9
    return model.forward(sequence)


def compare_models(seq, model_a, model_b):
    score_a = detect_intrusion(model_a, seq)
    score_b = detect_intrusion(model_b, seq)

    return "A" if score_a > score_b else "B"

