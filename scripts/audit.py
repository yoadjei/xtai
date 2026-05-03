"""Transparency audit metrics: ECE, NLL, Deletion AUC, alignment, MisRate, abstain gain."""

import numpy as np
from scipy.stats import spearmanr


# ── Calibration ──────────────────────────────────────────────────────────────

def expected_calibration_error(probs: np.ndarray, labels: np.ndarray,
                               n_bins: int = 15) -> float:
    """ECE with equal-width bins."""
    confidences = probs.max(axis=-1)
    predictions = probs.argmax(axis=-1)
    correct = (predictions == labels).astype(float)

    ece = 0.0
    bins = np.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        ece += mask.sum() / len(labels) * abs(correct[mask].mean() - confidences[mask].mean())
    return float(ece)


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean negative log-likelihood."""
    return float(-np.log(probs[np.arange(len(labels)), labels] + 1e-10).mean())


# ── Explanation / Deletion AUC ────────────────────────────────────────────────

def occlusion_attribution(model_fn, x: np.ndarray, target: int,
                           window: int = 50, stride: int = 25) -> np.ndarray:
    """Temporal occlusion attribution map (T,).

    model_fn: callable (1, C, T) -> probs (1, n_classes)
    Returns attribution weight per time step (averaged over windows).
    """
    import torch
    T = x.shape[-1]
    attr = np.zeros(T)
    count = np.zeros(T)

    x_t = torch.tensor(x[None], dtype=torch.float32)
    with torch.no_grad():
        base_prob = model_fn(x_t)[0, target].item()

    starts = range(0, T - window + 1, stride)
    for s in starts:
        xm = x_t.clone()
        xm[0, :, s: s + window] = 0.0
        with torch.no_grad():
            prob_masked = model_fn(xm)[0, target].item()
        delta = base_prob - prob_masked
        attr[s: s + window] += delta
        count[s: s + window] += 1

    count = np.maximum(count, 1)
    return attr / count


def deletion_auc(model_fn, x: np.ndarray, attr: np.ndarray, target: int,
                 window: int = 50, stride: int = 25, n_steps: int = 10) -> float:
    """Compute Deletion AUC by removing top-ranked windows."""
    import torch
    T = x.shape[-1]
    starts = list(range(0, T - window + 1, stride))
    window_scores = [attr[s: s + window].mean() for s in starts]
    ranked = [s for _, s in sorted(zip(window_scores, starts), reverse=True)]

    x_t = torch.tensor(x[None], dtype=torch.float32)
    step_size = max(1, len(ranked) // n_steps)
    probs_curve = []

    xm = x_t.clone()
    for i in range(0, len(ranked), step_size):
        for s in ranked[i: i + step_size]:
            xm[0, :, s: s + window] = 0.0
        with torch.no_grad():
            p = model_fn(xm)[0, target].item()
        probs_curve.append(p)

    return float(np.trapz(probs_curve) / len(probs_curve))


# ── Alignment Metrics ─────────────────────────────────────────────────────────

def spearman_alignment(entropy: np.ndarray, del_auc: np.ndarray) -> float:
    """Spearman ρ between predictive entropy and Deletion AUC."""
    if entropy.std() < 1e-8 or del_auc.std() < 1e-8:
        return float("nan")
    rho, _ = spearmanr(entropy, del_auc)
    return float(rho)


def monotonicity_score(entropy: np.ndarray, del_auc: np.ndarray, K: int = 10) -> float:
    """Fraction of consecutive entropy bins where mean Deletion AUC increases."""
    order = np.argsort(entropy)
    bins = np.array_split(order, K)
    means = [del_auc[b].mean() for b in bins if len(b) > 0]
    if len(means) < 2:
        return float("nan")
    return float(np.mean([means[i + 1] > means[i] for i in range(len(means) - 1)]))


def misalignment_rate(entropy: np.ndarray, del_auc: np.ndarray,
                      k_attr: np.ndarray, k: int = 3,
                      q_entropy: float = 75.0, q_attr: float = 75.0) -> float:
    """Fraction of trials with high entropy AND high top-k attribution mass."""
    h_thresh = np.percentile(entropy, q_entropy)
    a_thresh = np.percentile(k_attr, q_attr)
    flag = (entropy > h_thresh) & (k_attr > a_thresh)
    return float(flag.mean())


def top_k_mass(attr: np.ndarray, k: int = 3, window: int = 50, stride: int = 25) -> float:
    """Fraction of total attribution in top-k windows."""
    T = attr.shape[0]
    starts = list(range(0, T - window + 1, stride))
    scores = np.array([abs(attr[s: s + window]).sum() for s in starts])
    total = scores.sum() + 1e-10
    return float(np.sort(scores)[::-1][:k].sum() / total)


# ── Abstain-to-Explain ────────────────────────────────────────────────────────

def abstain_gain(entropy: np.ndarray, del_auc: np.ndarray,
                 threshold_percentile: float = 80.0) -> dict:
    """Compute abstain fraction and faithfulness gain on retained set."""
    q = np.percentile(entropy, threshold_percentile)
    retain_mask = entropy <= q
    abstain_fraction = float((~retain_mask).mean())
    full_mean = float(del_auc.mean())
    retained_mean = float(del_auc[retain_mask].mean()) if retain_mask.any() else full_mean
    return {
        "abstain_fraction": abstain_fraction,
        "delta": full_mean - retained_mean,
        "full_mean_del_auc": full_mean,
        "retained_mean_del_auc": retained_mean,
    }
