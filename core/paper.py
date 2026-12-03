"""Published LANE reference results for the two datasets supported by the lab."""
import pandas as pd

PAPER_URL = "https://openreview.net/pdf?id=PuayLKdrFz"
AUTHORS_CODE = "https://github.com/tsosea2/Label-Aware-Noise-Elimination"

# Mean and standard deviation in percentage points, over five runs.
# Tables 2, 3, and 7 of the conference PDF. Table 7 has no BASE results.
REFERENCE = {
    "SST-5 (zip)": ("Accuracy", "acc", {
        0.0: ((56.3, 0.6), (58.9, 0.4)),
        0.2: ((48.9, 1.5), (53.1, 1.6)),
        0.4: (None, (45.7, 1.3)),
    }),
    "GoEmotions (zip)": ("Weighted F1", "weighted_f1", {
        0.0: ((63.6, 1.2), (66.5, 0.5)),
        0.2: ((21.5, 2.8), (24.3, 1.2)),
        0.4: (None, (20.5, 0.9)),
    }),
}


def paper_comparison(data, results=None):
    if data is None or data["name"] not in REFERENCE:
        return pd.DataFrame()
    metric, column, settings = REFERENCE[data["name"]]
    rows = []
    for rate, benchmarks in settings.items():
        for config, benchmark in zip(("CE baseline", "LANE (local adaptation)"), benchmarks):
            selected = None
            if results is not None:
                eligible = (results["config"] == config) & (results["rate"].sub(rate).abs() < 1e-9)
                if rate:
                    eligible &= results["noise"] == "paper_shuffle"
                selected = results.loc[eligible, column] * 100
            count = 0 if selected is None else len(selected)
            local = round(selected.mean(), 2) if count else None
            rows.append({"Dataset": data["name"], "Selected noise (%)": int(rate * 100),
                         "Configuration": config, "Metric": metric,
                         "Paper table": {0.0: 2, 0.2: 3, 0.4: 7}[rate],
                         "Paper mean (%)": benchmark[0] if benchmark else None,
                         "Paper SD": benchmark[1] if benchmark else None,
                         "Local mean (%)": local, "Local SD": round(selected.std(), 2) if count > 1 else None,
                         "Local runs": count,
                         "Descriptive difference (pp)": round(local - benchmark[0], 2) if count and benchmark else None})
    return pd.DataFrame(rows)
