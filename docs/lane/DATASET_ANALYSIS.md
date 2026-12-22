# Dataset analysis of the seven cached benchmarks

This inventory profiles the current prepared splits in the LANE cache. It reports loaded rows and labels before model fitting or synthetic label corruption. See the [main report](REPORT.md) for experiments and paper alignment.

Lengths count whitespace-delimited units, including punctuation attached to a word. Duplicate diagnostics use nonblank normalized text keys with Unicode NFKC, case folding and whitespace collapse. Conflicts and overlap count keys, and a key can appear in both. Label percentages use the entire supplied split as denominator. The audit reports counts and publishes no example text.

## SST-5

Five ordered sentiment categories from very negative to very positive.

| Split | Rows | Blank text | Missing label | Labels present | Mean words | Median | 95th percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 8,544 | 0.0 | 0.0 | 5 | 19.14 | 18 | 35 |
| validation | 1,101 | 0.0 | 0.0 | 5 | 19.32 | 19 | 35 |
| test | 2,210 | 0.0 | 0.0 | 5 | 19.19 | 18 | 35 |

**Text quality.** 12 repeated keys cover 26 rows. 3 keys appear across splits, and 0 keys have conflicting labels.

| Label | train | validation | test |
|---|---:|---:|---:|
| 0 very negative | 1,092 (12.8%) | 139 (12.6%) | 279 (12.6%) |
| 1 negative | 2,218 (26.0%) | 289 (26.2%) | 633 (28.6%) |
| 2 neutral | 1,624 (19.0%) | 229 (20.8%) | 389 (17.6%) |
| 3 positive | 2,322 (27.2%) | 279 (25.3%) | 510 (23.1%) |
| 4 very positive | 1,288 (15.1%) | 165 (15.0%) | 399 (18.1%) |

## GoEmotions

Fine-grained emotion classification on the prepared single-label subset.

| Split | Rows | Blank text | Missing label | Labels present | Mean words | Median | 95th percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 36,308 | 0.0 | 0.0 | 28 | 12.62 | 12 | 24 |
| validation | 4,548 | 0.0 | 0.0 | 28 | 12.52 | 12 | 24 |
| test | 4,590 | 0.0 | 0.0 | 28 | 12.51 | 12 | 24 |

**Text quality.** 169 repeated keys cover 450 rows. 72 keys appear across splits, and 59 keys have conflicting labels.

| Label | train | validation | test |
|---|---:|---:|---:|
| 0 admiration | 2,710 (7.5%) | 326 (7.2%) | 348 (7.6%) |
| 1 amusement | 1,652 (4.5%) | 208 (4.6%) | 186 (4.1%) |
| 2 anger | 1,025 (2.8%) | 109 (2.4%) | 131 (2.9%) |
| 3 annoyance | 1,451 (4.0%) | 164 (3.6%) | 194 (4.2%) |
| 4 approval | 1,873 (5.2%) | 258 (5.7%) | 236 (5.1%) |
| 5 caring | 649 (1.8%) | 96 (2.1%) | 86 (1.9%) |
| 6 confusion | 858 (2.4%) | 102 (2.2%) | 97 (2.1%) |
| 7 curiosity | 1,389 (3.8%) | 164 (3.6%) | 176 (3.8%) |
| 8 desire | 389 (1.1%) | 52 (1.1%) | 56 (1.2%) |
| 9 disappointment | 709 (2.0%) | 91 (2.0%) | 88 (1.9%) |
| 10 disapproval | 1,402 (3.9%) | 212 (4.7%) | 195 (4.2%) |
| 11 disgust | 498 (1.4%) | 61 (1.3%) | 76 (1.7%) |
| 12 embarrassment | 203 (0.6%) | 20 (0.4%) | 23 (0.5%) |
| 13 excitement | 510 (1.4%) | 52 (1.1%) | 57 (1.2%) |
| 14 fear | 430 (1.2%) | 58 (1.3%) | 65 (1.4%) |
| 15 gratitude | 1,857 (5.1%) | 261 (5.7%) | 260 (5.7%) |
| 16 grief | 39 (0.1%) | 6 (0.1%) | 2 (0.0%) |
| 17 joy | 853 (2.3%) | 106 (2.3%) | 93 (2.0%) |
| 18 love | 1,427 (3.9%) | 173 (3.8%) | 160 (3.5%) |
| 19 nervousness | 85 (0.2%) | 8 (0.2%) | 12 (0.3%) |
| 20 optimism | 861 (2.4%) | 119 (2.6%) | 107 (2.3%) |
| 21 pride | 51 (0.1%) | 9 (0.2%) | 7 (0.2%) |
| 22 realization | 586 (1.6%) | 74 (1.6%) | 89 (1.9%) |
| 23 relief | 88 (0.2%) | 8 (0.2%) | 7 (0.2%) |
| 24 remorse | 353 (1.0%) | 40 (0.9%) | 44 (1.0%) |
| 25 sadness | 817 (2.3%) | 84 (1.8%) | 102 (2.2%) |
| 26 surprise | 720 (2.0%) | 95 (2.1%) | 87 (1.9%) |
| 27 neutral | 12,823 (35.3%) | 1,592 (35.0%) | 1,606 (35.0%) |

## Yelp Review Full

Five business-review ratings. The current cache has 650,000 training rows.

| Split | Rows | Blank text | Missing label | Labels present | Mean words | Median | 95th percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 650,000 | 0.0 | 0.0 | 5 | 134.10 | 99 | 370 |
| test | 50,000 | 0.0 | 0.0 | 5 | 134.29 | 99 | 368 |

**Text quality.** 83 repeated keys cover 168 rows. 15 keys appear across splits, and 28 keys have conflicting labels.

| Label | train | test |
|---|---:|---:|
| 0 1 star | 130,000 (20.0%) | 10,000 (20.0%) |
| 1 2 stars | 130,000 (20.0%) | 10,000 (20.0%) |
| 2 3 stars | 130,000 (20.0%) | 10,000 (20.0%) |
| 3 4 stars | 130,000 (20.0%) | 10,000 (20.0%) |
| 4 5 stars | 130,000 (20.0%) | 10,000 (20.0%) |

## Yahoo Answers

Ten question topics. The current adapter combines the title and body. The earlier body-only adapter produced 631,655 blank training inputs and 27,106 blank test inputs. Combining title and body filled every blank. Including the best answer recovered zero additional rows.

| Split | Rows | Blank text | Missing label | Labels present | Mean words | Median | 95th percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 1,400,000 | 0.0 | 0.0 | 10 | 32.40 | 19 | 106 |
| test | 60,000 | 0.0 | 0.0 | 10 | 32.36 | 19 | 106 |

**Text quality.** 12,460 repeated keys cover 30,043 rows. 1,132 keys appear across splits, and 3,859 keys have conflicting labels.

| Label | train | test |
|---|---:|---:|
| 0 Society & Culture | 140,000 (10.0%) | 6,000 (10.0%) |
| 1 Science & Mathematics | 140,000 (10.0%) | 6,000 (10.0%) |
| 2 Health | 140,000 (10.0%) | 6,000 (10.0%) |
| 3 Education & Reference | 140,000 (10.0%) | 6,000 (10.0%) |
| 4 Computers & Internet | 140,000 (10.0%) | 6,000 (10.0%) |
| 5 Sports | 140,000 (10.0%) | 6,000 (10.0%) |
| 6 Business & Finance | 140,000 (10.0%) | 6,000 (10.0%) |
| 7 Entertainment & Music | 140,000 (10.0%) | 6,000 (10.0%) |
| 8 Family & Relationships | 140,000 (10.0%) | 6,000 (10.0%) |
| 9 Politics & Government | 140,000 (10.0%) | 6,000 (10.0%) |

## DBpedia

Fourteen ontology categories. This extends the local inventory beyond the paper's benchmarks.

| Split | Rows | Blank text | Missing label | Labels present | Mean words | Median | 95th percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 560,000 | 0.0 | 0.0 | 14 | 46.13 | 46 | 80 |
| test | 70,000 | 0.0 | 0.0 | 14 | 46.14 | 46 | 80 |

**Text quality.** 113 repeated keys cover 253 rows. 18 keys appear across splits, and 0 keys have conflicting labels.

| Label | train | test |
|---|---:|---:|
| 0 Company | 40,000 (7.1%) | 5,000 (7.1%) |
| 1 EducationalInstitution | 40,000 (7.1%) | 5,000 (7.1%) |
| 2 Artist | 40,000 (7.1%) | 5,000 (7.1%) |
| 3 Athlete | 40,000 (7.1%) | 5,000 (7.1%) |
| 4 OfficeHolder | 40,000 (7.1%) | 5,000 (7.1%) |
| 5 MeanOfTransportation | 40,000 (7.1%) | 5,000 (7.1%) |
| 6 Building | 40,000 (7.1%) | 5,000 (7.1%) |
| 7 NaturalPlace | 40,000 (7.1%) | 5,000 (7.1%) |
| 8 Village | 40,000 (7.1%) | 5,000 (7.1%) |
| 9 Animal | 40,000 (7.1%) | 5,000 (7.1%) |
| 10 Plant | 40,000 (7.1%) | 5,000 (7.1%) |
| 11 Album | 40,000 (7.1%) | 5,000 (7.1%) |
| 12 Film | 40,000 (7.1%) | 5,000 (7.1%) |
| 13 WrittenWork | 40,000 (7.1%) | 5,000 (7.1%) |

## IMDB

Binary film-review sentiment. This extends the local inventory beyond the paper's benchmarks.

| Split | Rows | Blank text | Missing label | Labels present | Mean words | Median | 95th percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 25,000 | 0.0 | 0.0 | 2 | 233.79 | 174 | 598 |
| test | 25,000 | 0.0 | 0.0 | 2 | 228.53 | 172 | 582.05 |

**Text quality.** 406 repeated keys cover 824 rows. 123 keys appear across splits, and 0 keys have conflicting labels.

| Label | train | test |
|---|---:|---:|
| 0 negative | 12,500 (50.0%) | 12,500 (50.0%) |
| 1 positive | 12,500 (50.0%) | 12,500 (50.0%) |

## AG News

Four news topics. This extends the local inventory beyond the paper's benchmarks.

| Split | Rows | Blank text | Missing label | Labels present | Mean words | Median | 95th percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 120,000 | 0.0 | 0.0 | 4 | 37.85 | 37 | 53 |
| test | 7,600 | 0.0 | 0.0 | 4 | 37.72 | 37 | 52 |

**Text quality.** 161 repeated keys cover 322 rows. 10 keys appear across splits, and 22 keys have conflicting labels.

| Label | train | test |
|---|---:|---:|
| 0 World | 30,000 (25.0%) | 1,900 (25.0%) |
| 1 Sports | 30,000 (25.0%) | 1,900 (25.0%) |
| 2 Business | 30,000 (25.0%) | 1,900 (25.0%) |
| 3 Sci/Tech | 30,000 (25.0%) | 1,900 (25.0%) |
