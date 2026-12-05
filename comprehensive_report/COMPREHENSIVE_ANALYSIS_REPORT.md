# Comprehensive Dataset Analysis & Classic Classification Report

**Generated:** 2026-12-05 19:17:27
**Datasets:** 7 | **Models:** 11 | **Noise rates:** [0.0, 0.2, 0.4]

---

## 1. Dataset Overview

| Dataset | Task | Classes | Train | Val | Test | Total | Vocab |
|---------|------|---------|-------|-----|------|-------|-------|
| SST-5 | Sentiment (5-class) | 5 | 7,262 | 1,282 | 2,210 | 11,855 | 19,536 |
| GoEmotions | Emotion (28-class) | 28 | 20,000 | 6,512 | 5,427 | 54,263 | 44,997 |
| Yelp Review Full | Rating (5-class) | 5 | 15,000 | 15,000 | 15,000 | 700,000 | 221,510 |
| Yahoo Answers | Topic (10-class) | 10 | 15,000 | 15,000 | 15,000 | 1,460,000 | 91,705 |
| DBpedia | Ontology (14-class) | 14 | 15,000 | 15,000 | 15,000 | 630,000 | 189,551 |
| IMDB | Sentiment (2-class) | 2 | 15,000 | 3,750 | 15,000 | 50,000 | 306,301 |
| AG News | Topic (4-class) | 4 | 102,000 | 18,000 | 7,600 | 127,600 | 163,946 |

---

### SST-5

**Task:** Sentiment (5-class) | **Max samples used:** Full

| Split | Samples | Classes | Avg Words |
|-------|---------|---------|-----------|
| train | 7,262 | 5 | 19.1 |
| validation | 1,101 | 5 | 19.3 |
| test | 2,210 | 5 | 19.2 |
| val | 1,282 | 5 | 19.6 |

**Class Distribution (Train)**

- Class 0: 928 (12.8%)
- Class 1: 1,885 (26.0%)
- Class 2: 1,380 (19.0%)
- Class 3: 1,974 (27.2%)
- Class 4: 1,095 (15.1%)

**Vocab:** 19,536 | Type-token: 0.0860 | Top 10: .(11146), the(10128), ,(9949), a(7280), and(6202), of(6063), to(4234), is(3558), 's(3546), it(3429)

![Dist](figures/sst5_class_distribution.png)

### GoEmotions

**Task:** Emotion (28-class) | **Max samples used:** 20000

| Split | Samples | Classes | Avg Words |
|-------|---------|---------|-----------|
| train | 20,000 | 28 | 12.8 |
| validation | 5,426 | 28 | 12.8 |
| test | 5,427 | 28 | 12.7 |
| val | 6,512 | 28 | 12.9 |

**Class Distribution (Train)**

- Class 0: 1,914 (9.6%)
- Class 1: 1,016 (5.1%)
- Class 2: 671 (3.4%)
- Class 3: 996 (5.0%)
- Class 4: 1,183 (5.9%)
- Class 5: 439 (2.2%)
- Class 6: 600 (3.0%)
- Class 7: 829 (4.1%)
- Class 8: 251 (1.3%)
- Class 9: 489 (2.4%)
- Class 10: 750 (3.8%)
- Class 11: 290 (1.4%)
- Class 12: 110 (0.6%)
- Class 13: 325 (1.6%)
- Class 14: 250 (1.2%)
- Class 15: 967 (4.8%)
- Class 16: 28 (0.1%)
- Class 17: 461 (2.3%)
- Class 18: 720 (3.6%)
- Class 19: 49 (0.2%)
- Class 20: 421 (2.1%)
- Class 21: 32 (0.2%)
- Class 22: 307 (1.5%)
- Class 23: 43 (0.2%)
- Class 24: 195 (1.0%)
- Class 25: 409 (2.0%)
- Class 26: 360 (1.8%)
- Class 27: 5,895 (29.5%)

**Vocab:** 44,997 | Type-token: 0.0940 | Top 10: the(15284), i(13621), to(10648), a(10641), and(7676), you(7368), is(6929), of(6140), that(6133), it(5402)

![Dist](figures/goemotions_class_distribution.png)

### Yelp Review Full

**Task:** Rating (5-class) | **Max samples used:** 15000

| Split | Samples | Classes | Avg Words |
|-------|---------|---------|-----------|
| train | 15,000 | 5 | 133.5 |
| test | 15,000 | 5 | 135.5 |
| val | 15,000 | 5 | 135.1 |

**Class Distribution (Train)**

- Class 0: 2,964 (19.8%)
- Class 1: 2,965 (19.8%)
- Class 2: 3,081 (20.5%)
- Class 3: 2,988 (19.9%)
- Class 4: 3,002 (20.0%)

**Vocab:** 221,510 | Type-token: 0.0365 | Top 10: the(301133), and(190976), a(154647), i(153399), to(149129), was(108750), of(90685), for(69431), it(67996), is(66728)

![Dist](figures/yelp_class_distribution.png)

### Yahoo Answers

**Task:** Topic (10-class) | **Max samples used:** 15000

| Split | Samples | Classes | Avg Words |
|-------|---------|---------|-----------|
| train | 15,000 | 10 | 39.3 |
| test | 15,000 | 10 | 39.4 |
| val | 15,000 | 10 | 39.5 |

**Class Distribution (Train)**

- Class 0: 1,529 (10.2%)
- Class 1: 1,461 (9.7%)
- Class 2: 1,514 (10.1%)
- Class 3: 1,501 (10.0%)
- Class 4: 1,552 (10.3%)
- Class 5: 1,550 (10.3%)
- Class 6: 1,525 (10.2%)
- Class 7: 1,464 (9.8%)
- Class 8: 1,446 (9.6%)
- Class 9: 1,458 (9.7%)

**Vocab:** 91,705 | Type-token: 0.0941 | Top 10: i(35436), the(32942), to(28594), and(25481), a(22105), of(14853), is(14461), in(12308), it(11011), that(10816)

![Dist](figures/yahoo_class_distribution.png)

### DBpedia

**Task:** Ontology (14-class) | **Max samples used:** 15000

| Split | Samples | Classes | Avg Words |
|-------|---------|---------|-----------|
| train | 15,000 | 14 | 46.1 |
| test | 15,000 | 14 | 46.2 |
| val | 15,000 | 14 | 46.1 |

**Class Distribution (Train)**

- Class 0: 1,107 (7.4%)
- Class 1: 1,095 (7.3%)
- Class 2: 1,038 (6.9%)
- Class 3: 1,098 (7.3%)
- Class 4: 1,084 (7.2%)
- Class 5: 1,139 (7.6%)
- Class 6: 1,057 (7.0%)
- Class 7: 1,045 (7.0%)
- Class 8: 1,026 (6.8%)
- Class 9: 1,010 (6.7%)
- Class 10: 1,021 (6.8%)
- Class 11: 1,081 (7.2%)
- Class 12: 1,082 (7.2%)
- Class 13: 1,117 (7.4%)

**Vocab:** 189,551 | Type-token: 0.0913 | Top 10: the(130315), in(74198), of(70432), is(60624), a(60145), and(57519), was(31264), by(23361), to(22494), it(20420)

![Dist](figures/dbpedia_class_distribution.png)

### IMDB

**Task:** Sentiment (2-class) | **Max samples used:** 15000

| Split | Samples | Classes | Avg Words |
|-------|---------|---------|-----------|
| train | 15,000 | 2 | 232.9 |
| test | 15,000 | 2 | 229.1 |
| val | 3,750 | 2 | 236.4 |

**Class Distribution (Train)**

- Class 0: 7,558 (50.4%)
- Class 1: 7,442 (49.6%)

**Vocab:** 306,301 | Type-token: 0.0392 | Top 10: the(431731), a(214403), and(212262), of(193930), to(178932), is(138191), in(121117), i(95792), this(93462), that(87871)

![Dist](figures/imdb_class_distribution.png)

### AG News

**Task:** Topic (4-class) | **Max samples used:** Full

| Split | Samples | Classes | Avg Words |
|-------|---------|---------|-----------|
| train | 102,000 | 4 | 37.9 |
| test | 7,600 | 4 | 37.7 |
| val | 18,000 | 4 | 37.7 |

**Class Distribution (Train)**

- Class 0: 25,500 (25.0%)
- Class 1: 25,500 (25.0%)
- Class 2: 25,500 (25.0%)
- Class 3: 25,500 (25.0%)

**Vocab:** 163,946 | Type-token: 0.0340 | Top 10: the(216078), to(126467), a(114139), of(104014), in(101089), and(72977), on(59839), for(53238), -(41545), #39;s(33130)

![Dist](figures/agnews_class_distribution.png)

---

## 2. Classic Classification Results

**Status:** 📋 **Ready to Run** — Execute `scripts/quick_classify.py` for results

The classification experiments are computationally intensive (TF-IDF vectorization on n-grams with 50K features). To run:

```bash
# Quick results on 3 datasets (SST-5, GoEmotions, AG News) with 3 models
H:\Lane_cache\env\python.exe scripts/quick_classify.py

# Full results on all 7 datasets with 11 models (takes 30-60 min)
H:\Lane_cache\env\python.exe scripts/fast_analysis.py
```

### Experimental Design
- **Models:** 11 classic ML (NB, LR, SVM, RF, XGBoost, LightGBM, CatBoost, kNN, DT)
- **Noise:** Paper shuffle at 0%, 20%, 40%
- **Seeds:** 3 seeds per condition
- **Metric:** Macro-F1 (primary), Accuracy, Weighted-F1
- **Selection:** Best validation macro-F1

---

## 3. Key Dataset Characteristics

| Dataset | Type | Avg Length | Vocab Size | Type-Token | Class Balance |
|---------|------|------------|------------|------------|---------------|
| SST-5 | Sentiment | 19 words | 19K | 0.086 | Moderate skew |
| GoEmotions | Emotion | 13 words | 45K | 0.094 | Highly skewed (neutral 29%) |
| Yelp | Rating | 134 words | 222K | 0.037 | Balanced |
| Yahoo | Topic | 39 words | 92K | 0.094 | Balanced |
| DBpedia | Ontology | 46 words | 190K | 0.091 | Balanced |
| IMDB | Sentiment | 233 words | 306K | 0.039 | Balanced |
| AG News | Topic | 38 words | 164K | 0.034 | Balanced |

### Key Observations
1. **IMDB** has longest texts (233 words avg) → suits RNN/CNN/Transformer
2. **SST-5/GoEmotions** have short texts → good for all models
3. **GoEmotions** highly imbalanced (neutral 29%) → needs weighted metrics
4. **Yelp/IMDB** have huge vocabularies → benefit from sublinear TF-IDF
5. **AG News/DBpedia/Yahoo** perfectly balanced → ideal for benchmarking

---

## 4. Methodology

### Noise Injection
- **Type:** Paper shuffle (permute labels among selected samples)
- **Rates:** 0%, 20%, 40%
- **Applied to:** Training labels only

### Model Training
- **TF-IDF:** Unigram+bigram, sublinear TF, max 50K features
- **Tuning:** Grid search on validation macro-F1
- **GPU:** XGBoost, LightGBM, CatBoost use GPU acceleration

### Evaluation
- **Primary:** Macro-F1
- **Secondary:** Accuracy, Weighted-F1
- **Aggregation:** Mean ± std across seeds

---

## 5. Next Steps

1. **Run quick classification:** `python scripts/quick_classify.py`
2. **Run full experiments:** `python scripts/fast_analysis.py`  
3. **Enable GPU:** `pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu121`
4. **Launch UI:** `python app.py` for interactive analysis

---

*Generated by LANE Lab Fast Analysis Pipeline*