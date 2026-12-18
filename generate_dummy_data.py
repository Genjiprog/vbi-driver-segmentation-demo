import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

SEED = 42
rng = np.random.default_rng(SEED)

OUT_DIR = Path("data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Konfigurasi sesuai hasil penelitian & Gambar 4.41
N_DRIVERS = 4077
WEEKS = pd.date_range("2026-01-05", "2026-10-19", freq="W-MON")  # 42 minggu
N_WEEKS = len(WEEKS)
CITIES = [f"Kota {chr(ord('A') + i)}" for i in range(24)]  # Kota A - Kota X

SEG_HIGH = "High Activity and Service Quality"
SEG_LOWER = "Lower Activity and Service Quality"
SEG_RISK = "Service Quality Risk"

SEGMENT_COUNTS = {
    SEG_HIGH: 32503,
    SEG_LOWER: 9146,
    SEG_RISK: 1101,
}
CLUSTER_MAP = {
    SEG_LOWER: 0,
    SEG_HIGH: 1,
    SEG_RISK: 2,
}
TOTAL_ROWS = sum(SEGMENT_COUNTS.values())  # 42,750

# Tabulasi silang aktual Status Program per Segmen (Tabel 4.7)
STATUS_COUNTS = {
    SEG_HIGH: {
        "Qualified": 30591,
        "Not Qualified": 1897,
        "Moved": 8,
        "No Hist. Record": 7,
    },
    SEG_LOWER: {
        "Qualified": 8640,
        "Not Qualified": 504,
        "Moved": 1,
        "No Hist. Record": 1,
    },
    SEG_RISK: {
        "Qualified": 1044,
        "Not Qualified": 56,
        "Moved": 1,
        "No Hist. Record": 0,
    },
}

# 2. Bangkitkan pasangan (driver, minggu) unik: seluruh 4.077 mitra muncul >= 1x
assigned = np.zeros((N_DRIVERS, N_WEEKS), dtype=bool)
init_weeks = rng.integers(0, N_WEEKS, size=N_DRIVERS)
assigned[np.arange(N_DRIVERS), init_weeks] = True

rem_d, rem_w = np.where(~assigned)
driver_activity = rng.gamma(shape=2.2, scale=1.0, size=N_DRIVERS)
# Sedikit fluktuasi tren mingguan agar grafik tren terlihat alami
week_trend = np.linspace(0.92, 1.08, N_WEEKS) + rng.normal(0, 0.03, size=N_WEEKS)
week_trend = np.clip(week_trend, 0.75, 1.25)

slot_weights = driver_activity[rem_d] * week_trend[rem_w]
slot_probs = slot_weights / slot_weights.sum()

extra_idx = rng.choice(
    len(rem_d), size=TOTAL_ROWS - N_DRIVERS, replace=False, p=slot_probs
)
driver_ids = np.concatenate([np.arange(N_DRIVERS), rem_d[extra_idx]])
week_ids = np.concatenate([init_weeks, rem_w[extra_idx]])

# 3. Tetapkan kode kota per mitra (dengan ~1,5% mobilitas lintas kota)
city_weights = np.array([1.0 / (i + 1.4) ** 1.15 for i in range(len(CITIES))])
city_probs = city_weights / city_weights.sum()
home_city = rng.choice(CITIES, size=N_DRIVERS, p=city_probs)
row_cities = home_city[driver_ids].copy()

mobile_mask = rng.random(TOTAL_ROWS) < 0.015
row_cities[mobile_mask] = rng.choice(CITIES, size=mobile_mask.sum(), p=city_probs)

# 4. Tetapkan segmen dengan kontinuitas mitra antar minggu & jumlah eksak
driver_perf = rng.normal(0.0, 1.0, size=N_DRIVERS)
row_score = driver_perf[driver_ids] + rng.normal(0.0, 0.85, size=TOTAL_ROWS)
order = np.argsort(row_score)

segments = np.empty(TOTAL_ROWS, dtype=object)
n_risk = SEGMENT_COUNTS[SEG_RISK]
n_lower = SEGMENT_COUNTS[SEG_LOWER]
segments[order[:n_risk]] = SEG_RISK
segments[order[n_risk : n_risk + n_lower]] = SEG_LOWER
segments[order[n_risk + n_lower :]] = SEG_HIGH

# 5. Tetapkan status program eksak per segmen
program_status = np.empty(TOTAL_ROWS, dtype=object)
for seg_name, counts in STATUS_COUNTS.items():
    mask = segments == seg_name
    arr = np.concatenate(
        [np.full(cnt, st, dtype=object) for st, cnt in counts.items() if cnt > 0]
    )
    program_status[mask] = rng.permutation(arr)

# 6. Bangkitkan metrik operasional per segmen mendekati rata-rata & median Bab 4
rides = np.zeros(TOTAL_ROWS, dtype=int)
active_days = np.zeros(TOTAL_ROWS, dtype=int)
acceptance_rate = np.ones(TOTAL_ROWS, dtype=float)
completion_rate = np.zeros(TOTAL_ROWS, dtype=float)
cancellation_rate = np.zeros(TOTAL_ROWS, dtype=float)
earnings_per_ride = np.zeros(TOTAL_ROWS, dtype=float)

# High Activity and Service Quality (avg rides ~78.85, med ~74, active_days ~6.56, AR ~1.00, CR ~0.9733, Cancel ~0.0107)
m_high = segments == SEG_HIGH
nh = int(m_high.sum())
rides[m_high] = np.clip(np.round(rng.gamma(shape=6.0, scale=13.14, size=nh)), 1, None).astype(int)
active_days[m_high] = rng.choice(
    [1, 2, 3, 4, 5, 6, 7],
    size=nh,
    p=[0.001, 0.003, 0.008, 0.020, 0.055, 0.210, 0.703],
)
ar_h = np.ones(nh)
not_one_h = rng.random(nh) > 0.975
ar_h[not_one_h] = np.clip(rng.normal(0.95, 0.03, size=not_one_h.sum()), 0.75, 0.999)
acceptance_rate[m_high] = np.round(ar_h, 4)
completion_rate[m_high] = np.round(np.clip(rng.normal(0.9733, 0.025, size=nh), 0.70, 1.0), 4)
cancellation_rate[m_high] = np.round(np.clip(rng.exponential(0.0107, size=nh), 0.0, 0.20), 4)
earnings_per_ride[m_high] = np.clip(rng.normal(24600, 4200, size=nh), 11000, 85000)

# Lower Activity and Service Quality (avg rides ~17.88, med ~15, active_days ~3.43, AR ~0.99, CR ~0.9445, Cancel ~0.0210)
m_low = segments == SEG_LOWER
nl = int(m_low.sum())
rides_l = np.round(rng.gamma(shape=2.5, scale=7.15, size=nl)).astype(int)
# Sisipkan sedikit observasi 0 perjalanan agar realistis seperti kondisi lapangan
zero_idx = rng.choice(nl, size=48, replace=False)
rides_l[zero_idx] = 0
rides[m_low] = rides_l
active_days[m_low] = rng.choice(
    [1, 2, 3, 4, 5, 6, 7],
    size=nl,
    p=[0.18, 0.19, 0.18, 0.17, 0.13, 0.09, 0.06],
)
ar_l = np.ones(nl)
not_one_l = rng.random(nl) > 0.820
ar_l[not_one_l] = np.clip(rng.normal(0.93, 0.05, size=not_one_l.sum()), 0.60, 0.999)
acceptance_rate[m_low] = np.round(ar_l, 4)
completion_rate[m_low] = np.round(np.clip(rng.normal(0.9445, 0.055, size=nl), 0.50, 1.0), 4)
cancellation_rate[m_low] = np.round(np.clip(rng.exponential(0.0210, size=nl), 0.0, 0.30), 4)
epr_l = np.clip(rng.normal(26000, 5800, size=nl), 11000, 95000)
epr_l[rides_l == 0] = 0
earnings_per_ride[m_low] = epr_l

# Service Quality Risk (avg rides ~14.47, med ~9, active_days ~5.20, AR ~0.62, CR ~0.3705, Cancel ~0.1755, avg EPR ~40,012)
m_risk = segments == SEG_RISK
nr = int(m_risk.sum())
rides[m_risk] = np.clip(np.round(rng.gamma(shape=1.05, scale=13.78, size=nr)), 1, None).astype(int)
active_days[m_risk] = rng.choice(
    [1, 2, 3, 4, 5, 6, 7],
    size=nr,
    p=[0.04, 0.06, 0.09, 0.13, 0.18, 0.21, 0.29],
)
ar_r = np.clip(rng.normal(0.62, 0.22, size=nr), 0.05, 1.0)
one_r = rng.random(nr) < 0.05
ar_r[one_r] = 1.0
acceptance_rate[m_risk] = np.round(ar_r, 4)
completion_rate[m_risk] = np.round(np.clip(rng.normal(0.3705, 0.18, size=nr), 0.0, 0.85), 4)
cancellation_rate[m_risk] = np.round(np.clip(rng.normal(0.1755, 0.11, size=nr), 0.0, 0.75), 4)
# Sedikit korelasi negatif agar rata-rata earnings ~515k dan rata-rata EPR ~40k
epr_r = 43500 - 300 * np.minimum(rides[m_risk], 30) + rng.normal(0, 9500, size=nr)
earnings_per_ride[m_risk] = np.clip(epr_r, 14000, 120000)

earnings = np.round(rides * earnings_per_ride, -2).astype(int)
epr_rounded = np.where(rides > 0, np.round(earnings / np.maximum(rides, 1)).astype(int), 0)

# 7. Hitung PCA 2D pada 6 fitur terstandardisasi sesuai metodologi skripsi
X = np.column_stack([
    np.log1p(rides),
    active_days,
    acceptance_rate,
    completion_rate,
    cancellation_rate,
    np.log1p(epr_rounded),
])
X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=2, random_state=SEED)
coords = pca.fit_transform(X_scaled)

df = pd.DataFrame({
    "driver_key": [f"DRV_{i + 1:04d}" for i in driver_ids],
    "city_code": row_cities,
    "first_day_of_week": WEEKS[week_ids].strftime("%Y-%m-%d"),
    "cluster": [CLUSTER_MAP[s] for s in segments],
    "segment": segments,
    "program_status": program_status,
    "rides": rides,
    "earnings": earnings,
    "active_days": active_days,
    "acceptance_rate": acceptance_rate,
    "completion_rate": completion_rate,
    "cancellation_rate": cancellation_rate,
    "earnings_per_ride": epr_rounded,
    "pca_1": np.round(coords[:, 0], 4),
    "pca_2": np.round(coords[:, 1], 4),
})

df = df.sort_values(["first_day_of_week", "city_code", "driver_key"]).reset_index(drop=True)
df.to_csv(OUT_DIR / "deploy_detail_dummy.csv", index=False)

pca_meta = {
    "pc1_var_pct": round(float(pca.explained_variance_ratio_[0] * 100), 2),
    "pc2_var_pct": round(float(pca.explained_variance_ratio_[1] * 100), 2),
    "total_var_pct": round(float(pca.explained_variance_ratio_.sum() * 100), 2),
}
(OUT_DIR / "pca_meta.json").write_text(json.dumps(pca_meta, indent=2), encoding="utf-8")

# 8. Evaluasi K-Means aktual dari Bab 4 skripsi
kmeans_eval = pd.DataFrame([
    {"k": 2, "silhouette": 0.7336, "dbi": 0.9674, "chi": 15954.00, "inertia": 186788, "smallest_cluster_pct": 3.12, "largest_cluster_pct": 96.88, "ari_mean": 0.9800, "selected": False},
    {"k": 3, "silhouette": 0.4380, "dbi": 1.1153, "chi": 18052.42, "inertia": 139053, "smallest_cluster_pct": 2.58, "largest_cluster_pct": 76.03, "ari_mean": 0.9941, "selected": True},
    {"k": 4, "silhouette": 0.4382, "dbi": 1.0856, "chi": 16109.00, "inertia": 120389, "smallest_cluster_pct": 1.52, "largest_cluster_pct": 75.82, "ari_mean": 0.9874, "selected": False},
    {"k": 5, "silhouette": 0.2947, "dbi": 1.1612, "chi": 15943.00, "inertia": 102930, "smallest_cluster_pct": 1.49, "largest_cluster_pct": 51.55, "ari_mean": 0.9857, "selected": False},
    {"k": 6, "silhouette": 0.2932, "dbi": 1.1216, "chi": 15244.00, "inertia": 92158, "smallest_cluster_pct": 0.42, "largest_cluster_pct": 49.88, "ari_mean": 0.9822, "selected": False},
])
kmeans_eval.to_csv(OUT_DIR / "kmeans_evaluation.csv", index=False)

# 9. Evaluasi DBSCAN (parameter terbaik terverifikasi; baris kandidat lain dari Tabel 4.4 dapat ditambahkan)
dbscan_eval = pd.DataFrame([
    {
        "eps": 0.8,
        "min_samples": 15,
        "silhouette": 0.7832,
        "dbi": 0.1490,
        "chi": 1893.42,
        "n_clusters": 3,
        "noise_count": 2267,
        "noise_pct": 5.30,
        "non_noise_count": 40483,
        "largest_cluster_pct": 94.58,
        "selected": True,
    }
])
dbscan_eval.to_csv(OUT_DIR / "dbscan_evaluation.csv", index=False)

print("Selesai! Ringkasan data dummy:")
print(f"Total observasi : {len(df):,}")
print(f"Mitra unik      : {df['driver_key'].nunique():,}")
print(f"Rentang minggu  : {df['first_day_of_week'].min()} s/d {df['first_day_of_week'].max()}")
print(f"Porsi AR == 1.0 : {(df['acceptance_rate'] == 1.0).mean() * 100:.2f}%")
print("Distribusi segmen:")
print(df["segment"].value_counts())
print("Varians PCA dummy:", pca_meta)