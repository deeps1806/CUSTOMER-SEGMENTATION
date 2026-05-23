import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("  CUSTOMER SEGMENTATION — K-Means Clustering")
print("=" * 50)

# ── STEP 1: Load Data ─────────────────────────────
df = pd.read_csv('customer_1.csv')
print(f"\nLoaded {len(df)} customers, {df.shape[1]} columns")
print(df.head(3).to_string())

# ── STEP 2: Select Features ───────────────────────
features = ['age', 'annual_income', 'total_spend',
            'purchase_frequency', 'last_purchase_days']
X = df[features].copy()
X.fillna(X.median(), inplace=True)

# ── STEP 3: Scale ─────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\nData scaled with StandardScaler — ready for clustering.")

# ── STEP 4: Elbow Method ──────────────────────────
print("\nRunning elbow method (K = 2 to 10)...")
inertia = []
K_range = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(8, 4))
plt.plot(K_range, inertia, 'o-', color='#7F77DD', linewidth=2.5, markersize=8, markerfacecolor='white', markeredgewidth=2)
plt.axvline(x=4, color='#D85A30', linestyle='--', alpha=0.6, label='Chosen K=4')
plt.xlabel('Number of clusters (K)', fontsize=12)
plt.ylabel('Inertia', fontsize=12)
plt.title('Elbow Method — optimal K selection', fontsize=13, fontweight='bold')
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig('elbow_chart.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: elbow_chart.png")

# ── STEP 5: Train K-Means with K=4 ───────────────
K = 4
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

# ── STEP 6: Auto-label clusters by spend ─────────
cluster_means = df.groupby('cluster')['total_spend'].mean().sort_values(ascending=False)
spend_rank = {cid: rank for rank, cid in enumerate(cluster_means.index)}
label_map_by_rank = {0:'High Value', 1:'Loyal Regulars', 2:'New Customers', 3:'At Risk'}
df['segment'] = df['cluster'].map(lambda c: label_map_by_rank[spend_rank[c]])

print("\nCluster sizes:")
print(df['segment'].value_counts().to_string())

# ── STEP 7: Segment profiles ──────────────────────
profile = df.groupby('segment')[features + ['satisfaction_score']].mean().round(1)
print("\n── Segment Profiles (averages) ──")
print(profile.to_string())

# ── STEP 8: Scatter plot (PCA 2D) ─────────────────
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
df['pca_x'] = X_pca[:, 0]
df['pca_y'] = X_pca[:, 1]

SEG_COLORS = {'High Value':'#7F77DD','Loyal Regulars':'#1D9E75','At Risk':'#D85A30','New Customers':'#BA7517'}
fig, ax = plt.subplots(figsize=(10, 7))
for seg, col in SEG_COLORS.items():
    mask = df['segment'] == seg
    ax.scatter(df[mask]['pca_x'], df[mask]['pca_y'],
               c=col, label=seg, s=70, alpha=0.75, edgecolors='white', linewidth=0.4)
ax.set_title('Customer segments — PCA 2D projection', fontsize=14, fontweight='bold')
ax.set_xlabel('Principal Component 1'); ax.set_ylabel('Principal Component 2')
ax.legend(title='Segment', bbox_to_anchor=(1.02, 1), loc='upper left')
ax.grid(True, alpha=0.2); plt.tight_layout()
plt.savefig('segments_scatter.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved: segments_scatter.png")

# ── STEP 9: Heatmap ───────────────────────────────
norm = profile[features].copy()
norm = (norm - norm.min()) / (norm.max() - norm.min())
plt.figure(figsize=(10, 4))
sns.heatmap(norm, annot=profile[features], fmt='.0f', cmap='YlOrRd',
            linewidths=0.5, cbar_kws={'label':'Normalized score (0–1)'})
plt.title('Segment characteristics heatmap', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('segment_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: segment_heatmap.png")

# ── STEP 10: Bar charts per feature ───────────────
segs = list(SEG_COLORS.keys())
cols = list(SEG_COLORS.values())
fig, axes = plt.subplots(1, len(features), figsize=(18, 5))
for i, feat in enumerate(features):
    vals = [profile.loc[s, feat] if s in profile.index else 0 for s in segs]
    axes[i].bar(segs, vals, color=cols, edgecolor='white', width=0.6)
    axes[i].set_title(feat.replace('_',' ').title(), fontsize=11)
    axes[i].tick_params(axis='x', rotation=35, labelsize=9)
    axes[i].grid(axis='y', alpha=0.3)
plt.suptitle('Average feature value per segment', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('segment_bars.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: segment_bars.png")

# ── STEP 11: Category preference chart ────────────
cat_seg = df.groupby(['segment','category_preference']).size().unstack(fill_value=0)
cat_seg.plot(kind='bar', figsize=(10,5), colormap='tab10', edgecolor='white')
plt.title('Category preference by segment', fontsize=13, fontweight='bold')
plt.xlabel('Segment'); plt.ylabel('Number of customers')
plt.xticks(rotation=20); plt.legend(title='Category', bbox_to_anchor=(1.02,1))
plt.tight_layout()
plt.savefig('category_preference.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: category_preference.png")

# ── STEP 12: Export ────────────────────────────────
out_cols = ['customer_id','name','age','gender','annual_income','total_spend',
            'purchase_frequency','last_purchase_days','category_preference',
            'city','satisfaction_score','cluster','segment']
df[out_cols].to_csv('customers_segmented.csv', index=False)
print("\nSaved: customers_segmented.csv")

print("\n" + "="*50)
print("  DONE — Files created:")
print("  1. elbow_chart.png")
print("  2. segments_scatter.png")
print("  3. segment_heatmap.png")
print("  4. segment_bars.png")
print("  5. category_preference.png")
print("  6. customers_segmented.csv")
print("="*50)

print("\n── Marketing Actions by Segment ──")
actions = {
    'High Value':      'VIP rewards, early product access, personal account manager',
    'Loyal Regulars':  'Loyalty points program, referral bonuses, bundle deals',
    'At Risk':         'Win-back email campaign, 20% off coupon, feedback survey',
    'New Customers':   'Welcome series emails, first-order discount, onboarding guide',
}
for seg, action in actions.items():
    count = len(df[df['segment']==seg])
    print(f"  {seg} ({count} customers): {action}")
