"""Shared experiment settings and comparison runner for the UI and CLI."""
import pandas as pd

from . import lane, noise

PRESETS = {
    "CE baseline": {"variant": "ce"},
    "AUM-drop (simplified)": {"variant": "aum_drop"},
    "LANE-sim (AUM weights)": {"variant": "lane_sim"},
    "LANE-alm (no weighting)": {"variant": "lane_alm"},
    "LANE (local adaptation)": {"variant": "lane"},
    "LANE + sigmoid weights [idea]": {"variant": "lane", "weight_fn": "sigmoid"},
    "LANE + linear weights [idea]": {"variant": "lane", "weight_fn": "linear"},
    "LANE + centroid similarity [idea]": {"variant": "lane", "sim_source": "centroid"},
    "LANE + epoch-level stats [idea]": {"variant": "lane", "stat_scope": "epoch"},
    "LANE without contrastive loss [idea]": {"variant": "lane", "scl_weight": 0.0},
}


def _parse_list(text, convert, valid, error):
    try:
        values = [convert(part.strip()) for part in str(text).replace(";", ",").split(",")]
    except ValueError:
        raise ValueError(error) from None
    if not all(valid(value) for value in values) or len(set(values)) != len(values):
        raise ValueError(error)
    return values


def parse_rates(text):
    return _parse_list(text, float, lambda value: 0 <= value <= 1,
                       "Enter unique comma-separated noise rates from 0 to 1, such as 0, 0.2, 0.4.")


def parse_seeds(text):
    return _parse_list(text, int, lambda value: 0 <= value < 2**32,
                       "Enter unique comma-separated whole-number seeds, such as 0, 1, 2.")


def run_comparison(data, presets, rates, seeds, kind, gamma, tau, sim=None, **cfg_fields):
    """Use the same corruption and model seed for every preset at a given rate and seed."""
    if not presets or any(name not in PRESETS for name in presets) or len(set(presets)) != len(presets):
        raise ValueError("Choose at least one comparison configuration.")
    rates = parse_rates(",".join(map(str, rates)))
    seeds = parse_seeds(",".join(map(str, seeds)))
    tr = data["train"]
    texts, labels, classes = tr.text.tolist(), tr.label.values, data["n_classes"]
    uses_centroid = any(PRESETS[name].get("sim_source", cfg_fields.get("sim_source")) == "centroid"
                        for name in presets)
    if sim is None and (uses_centroid or (any(rates) and noise.needs_similarity(kind, data["mode"]))):
        sim = noise.class_similarity(texts, labels, classes)
    configs = {name: lane.LaneConfig(**(cfg_fields | PRESETS[name])) for name in presets}
    for config in configs.values():
        lane.validate_config(config)
    rows = []
    for rate in rates:
        for seed in seeds:
            noisy, realised = noise.make_noisy(texts, labels, classes, kind, rate, seed,
                                              gamma, tau, sim, data["mode"])
            for name, cfg in configs.items():
                cfg.seed = seed
                context = f"{name} · noise {rate:.0%} · seed {seed}"
                for event, payload in lane.train_lane(cfg, data, noisy, sim):
                    if event == "log":
                        yield f"{context} · {payload}", None
                    else:
                        best = payload["best"]
                        rows.append({"config": name, **payload["config"], "rate": rate,
                                     "realised_rate": realised, "noise": kind, "gamma": gamma, "tau": tau,
                                     "epoch": best["epoch"], "val_macro_f1": best["val_macro_f1"],
                                     "macro_f1": best["test_macro_f1"], "acc": best["test_acc"],
                                     "weighted_f1": best["test_weighted_f1"], "alm_auc": payload["alm_auc"],
                                     "resolved_lr": payload["resolved_lr"], "resolved_device": payload["resolved_device"],
                                     "seconds": payload["seconds"]})
                        yield f"{context} · test macro-F1 {best['test_macro_f1']:.3f}", pd.DataFrame(rows)
