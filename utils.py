import torch
import numpy as np
from mitim_tools.misc_tools import PLASMAtools

def to_tensor(**kwargs):
    return tuple(torch.tensor(v) for v in kwargs.values())

def to_tensor_dict(**kwargs):
    return {k: torch.tensor(v) for k, v in kwargs.items() if isinstance(v, (list, np.ndarray, int, float)) or torch.is_tensor(v)}

def to_numpy(**kwargs):
    return tuple(v.numpy() if isinstance(v, torch.Tensor) else np.array(v) for v in kwargs.values())


def calculate_ricci(y1, y2, y1_std, y2_std, d0, la):
    return PLASMAtools.RicciMetric(
        y1,
        y2,
        y1_std,
        y2_std,
        d0=d0,
        l=la
    )

def calculate_residuals(y1, y2):
    return torch.abs(y2 - y1).mean().item()


def compute_fitness(train_data, d0, lmbda, eps=0.05, punishment=20, apply_penalty=True):
    total_error = 0
    valid_count = 0

    for plasma_name, entry in train_data.items():
        ricci_series = []
        for it in entry["iter_list"]:
            y1, y2, y1_std, y2_std = to_tensor(**it)
            _, chiR = calculate_ricci(y1, y2, y1_std, y2_std, d0, lmbda)
            ricci_series.append(float(chiR))

        ricci_series = np.array(ricci_series)
        true_t = entry["converged_at"]

        detected = None
        for t in range(len(ricci_series) - 5):
            if ricci_series[t] < eps:
                detected = t
                break

        if true_t is None:
            if detected is not None:
                total_error += punishment ** 2
        else:
            valid_count += 1
            if detected is None:
                total_error += punishment ** 2
            else:
                if detected < true_t:
                    error = 2 * (true_t - detected) ** 2
                else:
                    error = (detected - true_t) ** 2
                total_error += error

    if valid_count == 0:
        if apply_penalty:
            return 1e6
        else:
            return np.nan
    else:
        avg_mse = total_error / valid_count
        return np.sqrt(avg_mse)