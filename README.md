# Project 3 — Unsupervised Learning: Customer Segmentation

**DecodeLabs Industrial Training Kit | Batch 2026**

---

## Overview

Project 3 applies unsupervised learning to discover hidden behavioral groupings in the e-commerce order dataset. There are no labels, no target variable, and no supervision — the algorithm must find mathematical structure in the data entirely on its own. The output is a set of actionable customer personas that a marketing or product team can act on directly.

---

## Dataset

| Property | Value |
|---|---|
| Input | `cleaned_dataset.csv` (Project 1 output) |
| Rows | 1,200 orders |
| Raw features before OHE | 8 numeric/engineered |
| Features after OHE | 33 |
| Output | `segmented_customers.csv` (1,200 rows + `Cluster` column) |

The cleaned dataset is used directly — imputed values, winsorized outliers, and all 6 engineered features from Project 1 are already present.

---

## Pipeline — IPO Architecture

```
SCALE  →  COMPRESS  →  CLUSTER  →  TRANSLATE
```

### Phase 1 — Scale: StandardScaler

K-Means uses Euclidean distance: `d(p, q) = sqrt(sum((pi − qi)²))`

Because Euclidean distance treats all spatial directions equally, magnitude dictates influence. `TotalPrice` (range: 11–3330) would dominate `CartUtilizationRate` (range: 0.17–1.0) by a factor of ~3000x without scaling, rendering smaller but equally important behavioral features mathematically irrelevant.

**StandardScaler:** `z = (x − μ) / σ` maps every feature to `μ=0, σ=1`, establishing equal mathematical voting power across all 33 features.

---

### Phase 2 — Compress: PCA

**The Curse of Dimensionality:** In high-dimensional space (D=33), volume grows exponentially relative to distance. All data points become nearly equidistant from each other, causing Euclidean distance to lose all discriminative power.

**PCA** (Principal Component Analysis) identifies orthogonal axes of maximum variance via the eigenvalue equation `Σv = λv`, then projects data onto them — compressing the high-dimensional cloud onto a lower-dimensional surface while preserving the widest spread of the original behavioral signals.

**95% Threshold Rule:**

```
Retain components until  sum(EVRi) >= 0.95
```

| Dimension | Value |
|---|---|
| Input dimensions | 33 |
| Output dimensions | 23 |
| Variance retained | ≥ 95% |
| Noise dimensions discarded | 10 |

2D and 3D projections are also computed separately for visualization only.

---

### Phase 3 — Cluster: K-Means

K-Means minimizes the Within-Cluster Sum of Squares (WCSS):

```
WCSS = sum(||x − μk||²)
```

The algorithm cannot determine how many clusters exist — it forces data into whatever K it is given. The optimal K must be mathematically proven using two diagnostic gatekeepers.

**Gatekeeper 1 — Elbow Method (WCSS):**
Adding clusters always reduces variance. The elbow marks the inflection point of diminishing returns — where we stop gaining meaningful behavioral insight and start artificially splitting natural customer groups. Detected via second derivative (maximum curvature) of the WCSS curve.

**Gatekeeper 2 — Silhouette Score:**
```
s(i) = (b(i) − a(i)) / max(a(i), b(i))
```
Where `a(i)` = mean intra-cluster distance, `b(i)` = mean distance to nearest cluster.

| Score | Meaning |
|---|---|
| Near +1 | Excellent separation — customer clearly belongs to this group |
| Near 0 | Overlapping segments — ambiguous assignment |
| Near −1 | Wrong cluster — customer closer to a different group |

**K selection range tested:** 2 through 10

| K | WCSS | Silhouette |
|---|---|---|
| see script output | see script output | see script output |

*Run the script to get exact values.*

**Final K:** determined by the peak Silhouette Score (authoritative metric for cluster quality).

---

### Phase 4 — Translate: Centroids → Business Personas

K-Means centroids exist in PCA space — abstract synthetic coordinates that mean nothing to a marketing team. The reverse transform pipeline reconstructs human-readable feature values:

```
C_pca  →  inverse PCA  →  C_scaled  →  inverse StandardScaler  →  C_original
Formula: C_original = (C_scaled ⊙ σ) + μ
```

Cluster profiles are then built from actual data (group means) and the most frequent categorical value per cluster, giving interpretable metrics: avg `TotalPrice`, avg `Quantity`, top `Product`, top `PaymentMethod`, discount coupon usage rate, etc.

**Personas are ranked by average `TotalPrice`** (highest revenue cluster = highest business priority).

---

## Business Personas

Personas are assigned based on cluster rank by average `TotalPrice`. The number of personas equals the optimal K found by the algorithm. Example persona types the algorithm may identify:

| Persona | Key Signal | Recommended Action |
|---|---|---|
| High-Value Power Buyers | High TotalPrice, no coupon usage | VIP loyalty, premium bundles, early access |
| Deal-Driven Bargain Hunters | High coupon rate, lower unit price | Flash sales, BOGO, buy-now-pay-later |
| Active Mid-Tier Explorers | Mid TotalPrice, high cart utilisation | Cross-sell, cart abandonment nudges |
| Selective Mid-Range Shoppers | Mid TotalPrice, low cart utilisation | Curated recommendations, wish-list reminders |
| Low-Engagement Casual Browsers | Low TotalPrice, low coupon usage | Re-engagement emails, introductory discounts |

*Exact personas depend on the K found by the algorithm and the data distribution.*

---

## How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python customer_segmentation.py
```

Place `cleaned_dataset.csv` (output of Project 1) in the same directory.

---

## Output Files

```
segmented_customers.csv                  ← original dataset + Cluster column
customer_segmentation_dashboard.png     ← 12-panel analysis dashboard
```

**Dashboard panels:**
1. PCA Scree Plot (per-component and cumulative variance)
2. Elbow Method (WCSS vs K)
3. Silhouette Scores (vs K)
4. Silhouette per-sample plot (cohesion quality per cluster)
5. 2D PCA scatter with centroids
6. 3D PCA scatter
7. TotalPrice boxplot by cluster
8. Discount coupon usage by cluster
9. Normalised feature profile comparison
10. Product mix by cluster (stacked bar)
11. Order status mix by cluster (stacked bar)
12. Pipeline summary + persona matrix card

---

## Key Decisions

- **Cleaned dataset as input** — Project 1's output is used directly; re-running imputation or engineering here would be redundant and could introduce inconsistencies
- **StandardScaler before PCA** — PCA is sensitive to variance; without scaling, high-magnitude features would dominate the principal components and the compression would be meaningless
- **95% variance threshold** — enterprise standard; discards only low-information noise while retaining the core behavioral signal
- **Silhouette Score as authoritative metric** — WCSS always decreases with more clusters and can be gamed; Silhouette Score measures actual cluster quality (cohesion vs. separation) independent of K
- **`k-means++` initialization** — avoids poor centroid initialization that causes K-Means to converge to suboptimal local minima; `n_init=50` in final fit runs 50 initializations and keeps the best
- **Reverse centroid projection** — centroids are inverse-transformed through PCA and StandardScaler to produce human-readable feature values in original units, making them actionable for non-technical stakeholders
