"""Run full transparency audit on trained checkpoints."""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from audit import (
    expected_calibration_error, nll,
    occlusion_attribution, deletion_auc,
    spearman_alignment, monotonicity_score,
    misalignment_rate, top_k_mass, abstain_gain,
)
from data import load_subject, inject_artefact, ARTEFACT_FAMILIES, SEVERITIES
from models import build_model
from uq import DeepEnsemble

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_CLASSES, N_CHANNELS, N_TIMES = 4, 22, 875
ENSEMBLE_SIZE = 5
MC_SAMPLES = 30


def load_ensemble(ckpt_dir: str, arch: str) -> DeepEnsemble:
    models = []
    for i in range(ENSEMBLE_SIZE):
        m = build_model(arch, n_classes=N_CLASSES, n_channels=N_CHANNELS, n_times=N_TIMES)
        m.load_state_dict(torch.load(os.path.join(ckpt_dir, f"ensemble_{i}.pt"), map_location=DEVICE))
        m.to(DEVICE).eval()
        models.append(m)
    return DeepEnsemble(models)


def model_fn_from_ensemble(ensemble: DeepEnsemble):
    def fn(x_t: torch.Tensor) -> torch.Tensor:
        probs_list = []
        for m in ensemble.models:
            with torch.no_grad():
                probs_list.append(F.softmax(m(x_t.to(DEVICE)), dim=-1))
        return torch.stack(probs_list).mean(0).cpu()
    return fn


def audit_subject(subject: int, arch: str, ckpt_dir: str, rng) -> dict:
    _, _, X_te, y_te = load_subject(subject)
    ensemble = load_ensemble(ckpt_dir, arch)
    model_fn = model_fn_from_ensemble(ensemble)

    results = {}
    for family in ["clean"] + ARTEFACT_FAMILIES:
        for sev in SEVERITIES:
            if family == "clean" and sev > 0:
                continue
            tag = "clean" if family == "clean" else f"{family}_sev{sev}"

            X_pert = inject_artefact(X_te, family, sev, rng)

            # calibration under Pi_E (explainer perturbations on perturbed input)
            probs_all, entropy_all, del_auc_all, topk_all = [], [], [], []
            for i in range(len(X_pert)):
                x = X_pert[i]
                x_t = torch.tensor(x[None], dtype=torch.float32)
                p, ent = ensemble.predict(x_t)
                probs_all.append(p[0])
                entropy_all.append(ent[0])

                # attribution + deletion auc
                target = int(y_te[i])
                attr = occlusion_attribution(model_fn, x, target)
                dauc = deletion_auc(model_fn, x, attr, target)
                del_auc_all.append(dauc)
                topk_all.append(top_k_mass(attr, k=3))

            probs_all = np.array(probs_all)
            entropy_all = np.array(entropy_all)
            del_auc_all = np.array(del_auc_all)
            topk_all = np.array(topk_all)

            ece = expected_calibration_error(probs_all, y_te)
            nll_val = nll(probs_all, y_te)
            rho = spearman_alignment(entropy_all, del_auc_all)
            mono = monotonicity_score(entropy_all, del_auc_all)
            misrate = misalignment_rate(entropy_all, del_auc_all, topk_all)
            ab = abstain_gain(entropy_all, del_auc_all)

            results[tag] = {
                "ece": ece, "nll": nll_val,
                "mean_del_auc": float(del_auc_all.mean()),
                "rho_align": rho, "monotonicity": mono,
                "misrate": misrate,
                **{f"abstain_{k}": v for k, v in ab.items()},
            }
            print(f"    [{tag}] ECE={ece:.3f} rho={rho:.3f} MisRate={misrate:.3f} Δ={ab['delta']:.3f}")

    return results


def run(args):
    with open(os.path.join(args.ckpt_dir, "manifest.json")) as f:
        manifest = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(42)
    all_results = {}

    for key, meta in manifest.items():
        subject = meta["subject"]
        arch = meta["arch"]
        ckpt_dir = meta["ckpt_dir"]
        print(f"\nAuditing {key}...")
        all_results[key] = audit_subject(subject, arch, ckpt_dir, rng)

    out_path = os.path.join(args.out_dir, "audit_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAudit complete → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", default="../results/checkpoints")
    parser.add_argument("--out_dir", default="../results")
    run(parser.parse_args())
