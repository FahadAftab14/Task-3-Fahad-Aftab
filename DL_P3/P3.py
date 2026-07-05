import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from mpl_toolkits.mplot3d import Axes3D

cmap = plt.colormaps['tab10']
COLORS = cmap.colors

# STEP 0: LOAD CLEANED DATASET (Project 1 output)

print("\nSTEP 0: LOAD CLEANED DATASET (Project 1 output)")

df = pd.read_csv('cleaned_dataset.csv')
df['Date'] = pd.to_datetime(df['Date'])

print(f"Shape   : {df.shape}")
print(f"Columns : {df.columns.tolist()}")
print(f"Missing : {df.isnull().sum().sum()}  (zero — already cleaned in Project 1)")
print("\nEngineered features already present from Project 1:")
print("  RevenuePerItem, OrderMonth, HasDiscountCoupon, CartUtilizationRate")

# STEP 1: BUILD FEATURE MATRIX

print("\nSTEP 1: BUILD FEATURE MATRIX")

drop_cols = ['OrderID', 'CustomerID', 'TrackingNumber', 'ShippingAddress', 'Date']
cat_cols  = ['Product', 'PaymentMethod', 'OrderStatus', 'ReferralSource', 'CouponCode']

df_model = pd.get_dummies(
    df.drop(columns=drop_cols),
    columns=cat_cols,
    drop_first=False,
    dtype=int
)

feature_names = df_model.columns.tolist()
X = df_model.values

print(f"Numeric original  : Quantity, UnitPrice, ItemsInCart, TotalPrice")
print(f"Numeric engineered: RevenuePerItem, CartUtilizationRate, OrderMonth, HasDiscountCoupon")
print(f"OHE categorical   : {len([c for c in feature_names if any(c.startswith(p+'_') for p in cat_cols)])} columns")
print(f"\nFinal feature matrix: {X.shape[0]} orders x {X.shape[1]} features")
print(f"Features: {feature_names}")

# STEP 2: SCALE — StandardScaler

print("\nSTEP 2: SCALE — StandardScaler  [z = (x - mu) / sigma]")

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Before → TotalPrice range      : [{df['TotalPrice'].min():.0f}, {df['TotalPrice'].max():.0f}]")
print(f"Before → CartUtilizationRate   : [{df['CartUtilizationRate'].min():.2f}, {df['CartUtilizationRate'].max():.2f}]")
print(f"After  → all {X.shape[1]} features     : mu=0, sigma=1  (equal Euclidean voting power)")

# STEP 3: COMPRESS — PCA (95% cumulative variance threshold)

print("\nSTEP 3: COMPRESS — PCA  [sum(EVRi) >= 0.95]")

pca_full   = PCA(random_state=42)
pca_full.fit(X_scaled)
evr        = pca_full.explained_variance_ratio_
cumulative = np.cumsum(evr)
n_95       = int(np.argmax(cumulative >= 0.95)) + 1

print(f"\nPer-component explained variance:")
for i, (e, c) in enumerate(zip(evr, cumulative)):
    marker = '  <-- 95% threshold reached' if i + 1 == n_95 else ''
    print(f"  PC{i+1:02d}: {e*100:5.2f}%   cumulative = {c*100:5.2f}%{marker}")
    if i + 1 >= n_95 + 2:
        print(f"  ... ({len(evr) - (i+1)} more components)")
        break

print(f"\n  {n_95} components retain >= 95% variance")
print(f"  Compressed {X.shape[1]}D  -->  {n_95}D  ({X.shape[1] - n_95} noise dims discarded)")

# Fit final PCA at optimal components
pca   = PCA(n_components=n_95, random_state=42)
X_pca = pca.fit_transform(X_scaled)

# 2D and 3D for visualisation only
pca_2d = PCA(n_components=2, random_state=42); X_2d = pca_2d.fit_transform(X_scaled)
pca_3d = PCA(n_components=3, random_state=42); X_3d = pca_3d.fit_transform(X_scaled)

# STEP 4: OPTIMAL K — Elbow Method + Silhouette Score

print("\nSTEP 4: OPTIMAL K — Elbow Method + Silhouette Score")

K_RANGE    = list(range(2, 11))
wcss       = []
sil_scores = []

print(f"\n{'K':>3}  {'WCSS':>12}  {'Silhouette':>12}")
print("-" * 32)
for k in K_RANGE:
    km  = KMeans(n_clusters=k, init='k-means++', n_init=20,
                 max_iter=500, random_state=42)
    lbl = km.fit_predict(X_pca)
    wcss.append(km.inertia_)
    sil_scores.append(silhouette_score(X_pca, lbl))
    print(f"  {k:>2}  {km.inertia_:>12.1f}  {sil_scores[-1]:>12.4f}")

# Elbow via second derivative (maximum curvature point)
diffs2  = np.diff(np.diff(np.array(wcss)))
elbow_k = K_RANGE[int(np.argmax(np.abs(diffs2))) + 1]
sil_k   = K_RANGE[int(np.argmax(sil_scores))]

print(f"\n  Elbow Method    --> K = {elbow_k}")
print(f"  Silhouette peak --> K = {sil_k}  (score = {max(sil_scores):.4f})")
print(f"\n  OPTIMAL K = {sil_k}  (Silhouette Score is the authoritative metric)")

# STEP 5: FINAL K-MEANS CLUSTERING

optimal_k = sil_k

print(f"\nSTEP 5: FINAL K-MEANS CLUSTERING  (K = {optimal_k})")

kmeans = KMeans(n_clusters=optimal_k, init='k-means++', n_init=50,
                max_iter=1000, random_state=42)
labels    = kmeans.fit_predict(X_pca)
df['Cluster'] = labels

final_sil = silhouette_score(X_pca, labels)
colors    = [COLORS[i] for i in range(optimal_k)]

print(f"\nFinal Silhouette Score : {final_sil:.4f}")
print(f"Final WCSS             : {kmeans.inertia_:.1f}")
print(f"\nCluster sizes:")
for c, cnt in df['Cluster'].value_counts().sort_index().items():
    print(f"  Cluster {c} : {cnt} orders  ({cnt/len(df)*100:.1f}%)")

# STEP 6: TRANSLATE — Reverse-Engineer Centroids --> Business Personas

print("\nSTEP 6: TRANSLATE — Centroids --> Business Personas")

# Reverse-engineer centroids to original feature space
centroids_pca    = kmeans.cluster_centers_
centroids_scaled = pca.inverse_transform(centroids_pca)
centroids_orig   = scaler.inverse_transform(centroids_scaled)
centroids_df     = pd.DataFrame(centroids_orig, columns=feature_names)

# Build readable cluster profiles from actual data
key_num = ['Quantity', 'UnitPrice', 'ItemsInCart', 'TotalPrice',
           'RevenuePerItem', 'CartUtilizationRate', 'OrderMonth', 'HasDiscountCoupon']

profile = df.groupby('Cluster')[key_num].mean().round(2)
profile['Size']    = df['Cluster'].value_counts().sort_index()
profile['SizePct'] = (profile['Size'] / len(df) * 100).round(1)

for col in ['Product', 'PaymentMethod', 'OrderStatus', 'ReferralSource', 'CouponCode']:
    profile['Top_' + col] = df.groupby('Cluster')[col].agg(lambda x: x.mode()[0])

# Assign personas ranked by average TotalPrice (highest revenue = highest priority)
PERSONA_NAMES = [
    'High-Value Power Buyers',
    'Deal-Driven Bargain Hunters',
    'Active Mid-Tier Explorers',
    'Selective Mid-Range Shoppers',
    'Low-Engagement Casual Browsers',
    'Premium Seasonal Buyers',
    'Frequent Discount Seekers',
    'Churning Returners',
    'Tech Enthusiasts'
]
PERSONA_ACTIONS = [
    'VIP loyalty program, premium bundles, early product access, dedicated support.',
    'Flash sales, BOGO deals, targeted coupon campaigns, buy-now-pay-later.',
    'Cross-sell campaigns, cart abandonment nudges, referral incentive programs.',
    'Curated product recommendations, wish-list reminders, limited-time offers.',
    'Re-engagement email drips, introductory discounts, social proof campaigns.',
    'Seasonal launch campaigns, limited-edition drops, holiday bundle offers.',
    'Coupon-to-loyalty conversion, spending threshold rewards, segment uplift.',
    'Return policy simplification, quality assurance messaging, trust signals.',
    'New product launch previews, tech review content, community engagement.'
]

sorted_by_price    = profile['TotalPrice'].sort_values(ascending=False).index.tolist()
persona_assignment = {}
for rank, c in enumerate(sorted_by_price):
    persona_assignment[c] = (
        PERSONA_NAMES[rank % len(PERSONA_NAMES)],
        PERSONA_ACTIONS[rank % len(PERSONA_ACTIONS)]
    )

print("\nCluster Profiles (original feature space — centroids reverse-transformed):\n")
print(profile.to_string())

print("\nSTRATEGIC PERSONA MATRIX  (ranked by Avg TotalPrice)")

for c in sorted_by_price:
    row             = profile.loc[c]
    persona, action = persona_assignment[c]
    print(f"\n  Cluster {c} --- {persona}")
    print(f"  " + "-" * 55)
    print(f"  Size              : {int(row['Size'])} orders  ({row['SizePct']}%)")
    print(f"  Avg TotalPrice    : ${row['TotalPrice']:.2f}")
    print(f"  Avg Quantity      : {row['Quantity']:.2f}")
    print(f"  Avg UnitPrice     : ${row['UnitPrice']:.2f}")
    print(f"  Avg ItemsInCart   : {row['ItemsInCart']:.2f}")
    print(f"  Revenue / Item    : ${row['RevenuePerItem']:.2f}")
    print(f"  Cart Utilisation  : {row['CartUtilizationRate']:.2f}")
    print(f"  Discount Coupon % : {row['HasDiscountCoupon']*100:.0f}%")
    print(f"  Top Product       : {row['Top_Product']}")
    print(f"  Top Payment       : {row['Top_PaymentMethod']}")
    print(f"  Top Order Status  : {row['Top_OrderStatus']}")
    print(f"  Top Referral      : {row['Top_ReferralSource']}")
    print(f"  Top Coupon        : {row['Top_CouponCode']}")
    print(f"  Strategy          : {action}")

# STEP 7: VISUALISATION DASHBOARD (12 panels)

print("\nGenerating dashboard ...")

fig = plt.figure(figsize=(24, 20))
fig.suptitle(
    'Project 3: Customer Segmentation Dashboard\n'
    '(cleaned_dataset.csv  —  Project 1 Output)',
    fontsize=15, fontweight='bold', y=0.99
)

# 1 — PCA Scree Plot
ax1 = fig.add_subplot(3, 4, 1)
n_show = min(len(evr), 25)
ax1.bar(range(1, n_show+1), evr[:n_show]*100, color='steelblue', alpha=0.7)
ax1.plot(range(1, n_show+1), cumulative[:n_show]*100,
         'ro-', lw=2, markersize=3, label='Cumulative')
ax1.axhline(95, color='orange', linestyle='--', lw=1.5, label='95% threshold')
ax1.axvline(n_95, color='red', linestyle=':', lw=1.5, label=f'PC{n_95}')
ax1.set_xlabel('Principal Component'); ax1.set_ylabel('Variance %')
ax1.set_title(f'PCA Scree Plot\n95% at {n_95} components')
ax1.legend(fontsize=7); ax1.grid(alpha=0.3)

# 2 — Elbow Method
ax2 = fig.add_subplot(3, 4, 2)
ax2.plot(K_RANGE, wcss, 'bo-', lw=2, markersize=6)
ax2.axvline(elbow_k, color='red', linestyle='--', lw=1.5, label=f'Elbow K={elbow_k}')
ax2.scatter([elbow_k], [wcss[K_RANGE.index(elbow_k)]], color='red', zorder=5, s=100)
ax2.set_xlabel('K'); ax2.set_ylabel('WCSS')
ax2.set_title('Elbow Method\n(WCSS inflection point)')
ax2.legend(fontsize=9); ax2.grid(alpha=0.3)

# 3 — Silhouette Scores
ax3 = fig.add_subplot(3, 4, 3)
ax3.plot(K_RANGE, sil_scores, 'go-', lw=2, markersize=6)
ax3.axvline(sil_k, color='red', linestyle='--', lw=1.5, label=f'Best K={sil_k}')
ax3.scatter([sil_k], [max(sil_scores)], color='red', zorder=5, s=100)
ax3.set_xlabel('K'); ax3.set_ylabel('Silhouette Score')
ax3.set_title(f'Silhouette Score\nBest K={sil_k}  ({max(sil_scores):.4f})')
ax3.legend(fontsize=9); ax3.grid(alpha=0.3)

# 4 — Silhouette per-sample plot
ax4 = fig.add_subplot(3, 4, 4)
sil_vals = silhouette_samples(X_pca, labels)
y_lower  = 10
for c in range(optimal_k):
    cv      = np.sort(sil_vals[labels == c])
    y_upper = y_lower + len(cv)
    ax4.fill_betweenx(np.arange(y_lower, y_upper), 0, cv,
                      facecolor=colors[c], alpha=0.75, label=f'C{c}')
    y_lower = y_upper + 5
ax4.axvline(final_sil, color='red', linestyle='--', lw=1.5,
            label=f'Avg={final_sil:.3f}')
ax4.set_xlabel('Silhouette Coefficient')
ax4.set_title(f'Silhouette per Sample  (K={optimal_k})')
ax4.legend(fontsize=6, ncol=2); ax4.set_yticks([])

# 5 — 2D PCA Scatter
ax5 = fig.add_subplot(3, 4, 5)
for c in range(optimal_k):
    mask = labels == c
    ax5.scatter(X_2d[mask, 0], X_2d[mask, 1],
                c=[colors[c]], s=12, alpha=0.6, label=f'C{c}')
cent_inv = scaler.inverse_transform(pca.inverse_transform(kmeans.cluster_centers_))
cent_2d  = pca_2d.transform(scaler.transform(cent_inv))
ax5.scatter(cent_2d[:, 0], cent_2d[:, 1],
            c='black', marker='X', s=200, zorder=5, label='Centroids')
ax5.set_xlabel('PC1'); ax5.set_ylabel('PC2')
ax5.set_title('2D PCA Cluster Scatter')
ax5.legend(fontsize=6, ncol=2); ax5.grid(alpha=0.3)

# 6 — 3D PCA Scatter
ax6 = fig.add_subplot(3, 4, 6, projection='3d')
for c in range(optimal_k):
    mask = labels == c
    ax6.scatter(X_3d[mask, 0], X_3d[mask, 1], X_3d[mask, 2],
                c=[colors[c]], s=8, alpha=0.5, label=f'C{c}')
ax6.set_xlabel('PC1', fontsize=7); ax6.set_ylabel('PC2', fontsize=7)
ax6.set_zlabel('PC3', fontsize=7)
ax6.set_title('3D PCA Cluster Scatter')
ax6.legend(fontsize=6, ncol=3)

# 7 — TotalPrice boxplot by cluster
ax7 = fig.add_subplot(3, 4, 7)
data_bp = [df[df['Cluster'] == c]['TotalPrice'].values for c in range(optimal_k)]
bp = ax7.boxplot(data_bp, patch_artist=True)
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color); patch.set_alpha(0.7)
ax7.set_xticklabels([f'C{c}' for c in range(optimal_k)], fontsize=7)
ax7.set_ylabel('TotalPrice ($)')
ax7.set_title('TotalPrice by Cluster')
ax7.grid(axis='y', alpha=0.3)

# 8 — Discount coupon usage by cluster
ax8 = fig.add_subplot(3, 4, 8)
coupon_pct = [df[df['Cluster'] == c]['HasDiscountCoupon'].mean() * 100
              for c in range(optimal_k)]
bars = ax8.bar([f'C{c}' for c in range(optimal_k)],
               coupon_pct, color=colors, edgecolor='white')
for bar, val in zip(bars, coupon_pct):
    ax8.text(bar.get_x() + bar.get_width()/2, val + 1,
             f'{val:.0f}%', ha='center', fontsize=7)
ax8.set_ylabel('% Orders with Discount Coupon')
ax8.set_title('Discount Coupon Usage\nper Cluster')
ax8.set_ylim(0, 130); ax8.grid(axis='y', alpha=0.3)
ax8.tick_params(axis='x', labelsize=7)

# 9 — Normalised feature profile
ax9 = fig.add_subplot(3, 4, 9)
metrics_show = ['Quantity', 'UnitPrice', 'TotalPrice', 'RevenuePerItem', 'CartUtilizationRate']
norm_p = profile[metrics_show].copy()
for col in metrics_show:
    rng = norm_p[col].max() - norm_p[col].min()
    norm_p[col] = (norm_p[col] - norm_p[col].min()) / (rng + 1e-9)
x_pos = np.arange(len(metrics_show)); w = 0.8 / optimal_k
for i, c in enumerate(range(optimal_k)):
    ax9.bar(x_pos + i*w, norm_p.loc[c, metrics_show].values,
            w, color=colors[c], alpha=0.8, label=f'C{c}')
ax9.set_xticks(x_pos + w*(optimal_k-1)/2)
ax9.set_xticklabels(['Qty', 'UPrice', 'Total', 'RevPI', 'CartUtil'],
                    fontsize=8, rotation=15)
ax9.set_ylabel('Normalised (0-1)')
ax9.set_title('Normalised Feature Profile\nper Cluster')
ax9.legend(fontsize=6, ncol=3); ax9.grid(axis='y', alpha=0.3)

# 10 — Product mix by cluster
ax10 = fig.add_subplot(3, 4, 10)
prod_ct = pd.crosstab(df['Cluster'], df['Product'])
prod_ct.div(prod_ct.sum(axis=1), axis=0).plot(
    kind='bar', ax=ax10, stacked=True, colormap='tab10', legend=True)
ax10.set_xlabel('Cluster'); ax10.set_ylabel('Proportion')
ax10.set_title('Product Mix by Cluster')
ax10.tick_params(axis='x', rotation=0, labelsize=8)
ax10.legend(fontsize=6)

# 11 — Order Status mix by cluster
ax11 = fig.add_subplot(3, 4, 11)
st_ct = pd.crosstab(df['Cluster'], df['OrderStatus'])
st_ct.div(st_ct.sum(axis=1), axis=0).plot(
    kind='bar', ax=ax11, stacked=True, colormap='Set2', legend=True)
ax11.set_xlabel('Cluster'); ax11.set_ylabel('Proportion')
ax11.set_title('Order Status by Cluster')
ax11.tick_params(axis='x', rotation=0, labelsize=8)
ax11.legend(fontsize=6)

# 12 — Summary card
ax12 = fig.add_subplot(3, 4, 12)
ax12.axis('off')
lines = [
    'PIPELINE SUMMARY',
    '-' * 26,
    f'Input   : cleaned_dataset.csv',
    f'Feats   : {X.shape[1]}D  (Project 1 output)',
    f'PCA     : {X.shape[1]}D --> {n_95}D  (95% var)',
    f'Elbow K : {elbow_k}',
    f'Sil K   : {sil_k}  (score={max(sil_scores):.4f})',
    f'Final K : {optimal_k}',
    f'Sil Score: {final_sil:.4f}',
    '',
    'PERSONAS  (by TotalPrice)',
    '-' * 26
]
for c in sorted_by_price:
    pname = persona_assignment[c][0]
    lines.append(f'C{c}: {pname[:22]}')
    lines.append(f'  {int(profile.loc[c, "Size"])} orders | ${profile.loc[c, "TotalPrice"]:.0f} avg')
    lines.append('')

ax12.text(0.02, 0.98, '\n'.join(lines),
          transform=ax12.transAxes, fontsize=7.5, va='top',
          fontfamily='monospace',
          bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

plt.tight_layout()
plt.savefig('customer_segmentation_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()
print("Dashboard saved: customer_segmentation_dashboard.png")

# SAVE OUTPUT
df.to_csv('segmented_customers.csv', index=False)
print("Segmented dataset saved: segmented_customers.csv")