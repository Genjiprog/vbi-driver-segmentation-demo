import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Dashboard Segmentasi Performa Mitra Pengemudi",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path("data")

SEGMENT_ORDER = [
    "High Activity and Service Quality",
    "Lower Activity and Service Quality",
    "Service Quality Risk",
]
# Urutan slice searah jarum jam dari pukul 12 agar sesuai Gambar 4.41
DONUT_SLICE_ORDER = [
    "High Activity and Service Quality",
    "Service Quality Risk",
    "Lower Activity and Service Quality",
]
SEGMENT_COLORS = {
    "High Activity and Service Quality": "#0072B2",
    "Lower Activity and Service Quality": "#E69F00",
    "Service Quality Risk": "#CC79A7",
}
STATUS_ORDER = ["Qualified", "Not Qualified", "Moved", "No Hist. Record"]
STATUS_COLORS = {
    "Qualified": "#0072B2",
    "Not Qualified": "#E69F00",
    "Moved": "#009E73",
    "No Hist. Record": "#CC79A7",
}


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_DIR / "deploy_detail_dummy.csv")
    df["week_dt"] = pd.to_datetime(df["first_day_of_week"])
    kmeans_df = pd.read_csv(DATA_DIR / "kmeans_evaluation.csv")
    dbscan_df = pd.read_csv(DATA_DIR / "dbscan_evaluation.csv")
    pca_meta = {"pc1_var_pct": 0.0, "pc2_var_pct": 0.0, "total_var_pct": 0.0}
    meta_path = DATA_DIR / "pca_meta.json"
    if meta_path.exists():
        pca_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return df, kmeans_df, dbscan_df, pca_meta


df, kmeans_eval, dbscan_eval, pca_meta = load_data()

# ==================== SIDEBAR ====================
st.sidebar.markdown("## Filter Dashboard")
st.sidebar.caption("Pilih nilai filter atau gunakan opsi Semua.")

city_options = ["Semua"] + sorted(df["city_code"].unique().tolist())
selected_city = st.sidebar.selectbox("Kota", city_options)

week_options = ["Semua"] + sorted(df["first_day_of_week"].unique().tolist())
selected_week = st.sidebar.selectbox(
    "Minggu",
    week_options,
    format_func=lambda x: x if x == "Semua" else pd.to_datetime(x).strftime("%d %b %Y"),
)

segment_options = ["Semua"] + SEGMENT_ORDER
selected_segment = st.sidebar.selectbox("Segmen", segment_options)

status_options = ["Semua"] + STATUS_ORDER
selected_status = st.sidebar.selectbox("Status Program", status_options)

st.sidebar.divider()
st.sidebar.caption("Data dummy dan telah dimasking.")

# ==================== FILTERING ====================
filtered = df.copy()
if selected_city != "Semua":
    filtered = filtered[filtered["city_code"] == selected_city]
if selected_week != "Semua":
    filtered = filtered[filtered["first_day_of_week"] == selected_week]
if selected_segment != "Semua":
    filtered = filtered[filtered["segment"] == selected_segment]
if selected_status != "Semua":
    filtered = filtered[filtered["program_status"] == selected_status]

# ==================== HEADER & KPI ====================
st.title("Dashboard Segmentasi Performa Mitra Pengemudi")
st.caption("Program Vehicle Branding Initiative (VBI) | Dashboard analitik berbasis data dummy")

st.warning(
    "Dashboard ini menggunakan data dummy yang telah dimasking. "
    "Nilai, kode kota, dan identitas mitra bukan data operasional aktual."
)

col_k1, col_k2, col_k3, col_k4 = st.columns(4)
col_k1.metric("Observasi Mitra-Minggu", f"{len(filtered):,}")
col_k2.metric("Mitra Unik", f"{filtered['driver_key'].nunique():,}")
col_k3.metric("Jumlah Segmen", f"{filtered['segment'].nunique()}")
latest_week = (
    filtered["week_dt"].max().strftime("%d %b %Y") if not filtered.empty else "-"
)
col_k4.metric("Minggu Terakhir", latest_week)

# ==================== 9 TABS ====================
(
    tab_summary,
    tab_profile,
    tab_trend,
    tab_city,
    tab_status,
    tab_pca,
    tab_kmeans,
    tab_dbscan,
    tab_data,
) = st.tabs([
    "Ringkasan",
    "Profil Segmen",
    "Tren Mingguan",
    "Analisis Kota",
    "Status Program",
    "PCA",
    "Evaluasi K-Means",
    "Evaluasi DBSCAN",
    "Data Dummy",
])


def empty_guard(data: pd.DataFrame) -> bool:
    if data.empty:
        st.info("Tidak ada data untuk kombinasi filter yang dipilih.")
        return True
    return False


# ---------- TAB 1: RINGKASAN ----------
with tab_summary:
    st.subheader("Komposisi Segmen")
    if not empty_guard(filtered):
        counts = (
            filtered["segment"]
            .value_counts()
            .reindex(SEGMENT_ORDER, fill_value=0)
            .reset_index()
        )
        counts.columns = ["segment", "jumlah"]
        counts = counts[counts["jumlah"] > 0]

        c_left, c_right = st.columns(2)

        with c_left:
            st.markdown("**Komposisi Observasi per Segmen**")
            donut_df = (
                counts.set_index("segment")
                .reindex([s for s in DONUT_SLICE_ORDER if s in counts["segment"].values])
                .reset_index()
            )
            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=donut_df["segment"],
                        values=donut_df["jumlah"],
                        hole=0.55,
                        sort=False,
                        direction="clockwise",
                        rotation=0,
                        textinfo="percent",
                        marker=dict(colors=[SEGMENT_COLORS[s] for s in donut_df["segment"]]),
                        hovertemplate="%{label}<br>Observasi: %{value:,}<br>Proporsi: %{percent}<extra></extra>",
                    )
                ]
            )
            fig_donut.update_layout(
                margin=dict(t=20, b=20, l=10, r=10),
                height=390,
                legend=dict(orientation="v", yanchor="top", y=0.95, xanchor="left", x=1.0),
            )
            st.plotly_chart(fig_donut, use_container_width=True)

        with c_right:
            st.markdown("**Jumlah Observasi per Segmen**")
            fig_bar = px.bar(
                counts,
                x="segment",
                y="jumlah",
                color="segment",
                color_discrete_map=SEGMENT_COLORS,
                category_orders={"segment": SEGMENT_ORDER},
                text="jumlah",
                labels={"jumlah": "Jumlah Observasi", "segment": ""},
            )
            fig_bar.update_traces(
                texttemplate="%{y}",
                textposition="auto",
                showlegend=False,
                hovertemplate="%{x}<br>Jumlah Observasi: %{y:,}<extra></extra>",
            )
            fig_bar.update_layout(
                margin=dict(t=20, b=40, l=20, r=20),
                height=390,
                xaxis_title="",
                yaxis_title="Jumlah Observasi",
                xaxis_tickangle=30,
                showlegend=False,
            )
            st.plotly_chart(fig_bar, use_container_width=True)


# ---------- TAB 2: PROFIL SEGMEN ----------
with tab_profile:
    st.subheader("Profil Statistik per Segmen")
    if not empty_guard(filtered):
        profile = (
            filtered.groupby("segment")
            .agg(
                Observasi=("driver_key", "count"),
                Mitra_Unik=("driver_key", "nunique"),
                Avg_Rides=("rides", "mean"),
                Median_Rides=("rides", "median"),
                Avg_Earnings=("earnings", "mean"),
                Avg_Active_Days=("active_days", "mean"),
                Avg_AR=("acceptance_rate", "mean"),
                Avg_CR=("completion_rate", "mean"),
                Avg_Cancel=("cancellation_rate", "mean"),
                Avg_EPR=("earnings_per_ride", "mean"),
            )
            .reindex([s for s in SEGMENT_ORDER if s in filtered["segment"].unique()])
            .reset_index()
        )
        profile["Porsi (%)"] = profile["Observasi"] / len(filtered) * 100

        display_prof = profile.copy()
        display_prof["Porsi (%)"] = display_prof["Porsi (%)"].map(lambda x: f"{x:.2f}%")
        display_prof["Avg_Rides"] = display_prof["Avg_Rides"].map(lambda x: f"{x:.2f}")
        display_prof["Median_Rides"] = display_prof["Median_Rides"].map(lambda x: f"{x:.0f}")
        display_prof["Avg_Earnings"] = display_prof["Avg_Earnings"].map(lambda x: f"Rp{x:,.0f}")
        display_prof["Avg_Active_Days"] = display_prof["Avg_Active_Days"].map(lambda x: f"{x:.2f}")
        display_prof["Avg_AR"] = display_prof["Avg_AR"].map(lambda x: f"{x * 100:.2f}%")
        display_prof["Avg_CR"] = display_prof["Avg_CR"].map(lambda x: f"{x * 100:.2f}%")
        display_prof["Avg_Cancel"] = display_prof["Avg_Cancel"].map(lambda x: f"{x * 100:.2f}%")
        display_prof["Avg_EPR"] = display_prof["Avg_EPR"].map(lambda x: f"Rp{x:,.0f}")

        st.dataframe(display_prof, use_container_width=True, hide_index=True)

        metric_map = {
            "Rata-rata Perjalanan (Rides)": "Avg_Rides",
            "Rata-rata Pendapatan (Rp)": "Avg_Earnings",
            "Rata-rata Hari Aktif": "Avg_Active_Days",
            "Acceptance Rate": "Avg_AR",
            "Completion Rate": "Avg_CR",
            "Cancellation Rate": "Avg_Cancel",
            "Pendapatan per Perjalanan (Rp)": "Avg_EPR",
        }
        chosen_label = st.selectbox("Pilih metrik perbandingan", list(metric_map.keys()))
        chosen_col = metric_map[chosen_label]

        fig_prof = px.bar(
            profile,
            x="segment",
            y=chosen_col,
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"segment": SEGMENT_ORDER},
            text_auto=".2f",
            labels={chosen_col: chosen_label, "segment": ""},
        )
        fig_prof.update_layout(showlegend=False, xaxis_tickangle=20, height=380)
        st.plotly_chart(fig_prof, use_container_width=True)
        st.caption(
            "Catatan: Jumlah mitra unik per segmen tidak dapat dijumlahkan karena "
            "unit analisis bersifat mitra-minggu (satu mitra dapat berpindah segmen)."
        )


# ---------- TAB 3: TREN MINGGUAN ----------
with tab_trend:
    st.subheader("Tren Mingguan Segmen")
    if not empty_guard(filtered):
        weekly_counts = (
            filtered.groupby(["first_day_of_week", "segment"])
            .size()
            .reset_index(name="observasi")
        )
        fig_wk = px.line(
            weekly_counts,
            x="first_day_of_week",
            y="observasi",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"segment": SEGMENT_ORDER},
            markers=True,
            labels={"first_day_of_week": "Minggu", "observasi": "Jumlah Observasi", "segment": "Segmen"},
            title="Jumlah Observasi Mingguan per Segmen",
        )
        fig_wk.update_layout(height=380)
        st.plotly_chart(fig_wk, use_container_width=True)

        trend_metric = st.selectbox(
            "Metrik tren mingguan",
            ["rides", "earnings", "active_days", "completion_rate", "cancellation_rate"],
            format_func=lambda c: {
                "rides": "Rata-rata Rides",
                "earnings": "Rata-rata Pendapatan (Rp)",
                "active_days": "Rata-rata Hari Aktif",
                "completion_rate": "Rata-rata Completion Rate",
                "cancellation_rate": "Rata-rata Cancellation Rate",
            }[c],
        )
        weekly_metric = (
            filtered.groupby(["first_day_of_week", "segment"])[trend_metric]
            .mean()
            .reset_index()
        )
        fig_wm = px.line(
            weekly_metric,
            x="first_day_of_week",
            y=trend_metric,
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"segment": SEGMENT_ORDER},
            markers=True,
            labels={"first_day_of_week": "Minggu", "segment": "Segmen"},
        )
        fig_wm.update_layout(height=360)
        st.plotly_chart(fig_wm, use_container_width=True)


# ---------- TAB 4: ANALISIS KOTA ----------
with tab_city:
    st.subheader("Distribusi Segmen per Kota (Kode Samaran)")
    if not empty_guard(filtered):
        city_order = filtered["city_code"].value_counts().index.tolist()
        city_seg = (
            filtered.groupby(["city_code", "segment"])
            .size()
            .reset_index(name="jumlah")
        )
        totals_city = city_seg.groupby("city_code")["jumlah"].transform("sum")
        city_seg["persen"] = city_seg["jumlah"] / totals_city * 100

        fig_city = px.bar(
            city_seg,
            x="city_code",
            y="persen",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"city_code": city_order, "segment": SEGMENT_ORDER},
            labels={"city_code": "Kota", "persen": "Proporsi (%)", "segment": "Segmen"},
            title="Komposisi Segmen per Kota (100% Stacked Bar)",
        )
        fig_city.update_layout(barmode="stack", height=420, yaxis_range=[0, 100])
        st.plotly_chart(fig_city, use_container_width=True)

        city_tbl = (
            filtered.groupby("city_code")
            .agg(
                Observasi=("driver_key", "count"),
                Mitra_Unik=("driver_key", "nunique"),
                Avg_Rides=("rides", "mean"),
                Avg_Earnings=("earnings", "mean"),
                Avg_CR=("completion_rate", "mean"),
                Avg_Cancel=("cancellation_rate", "mean"),
            )
            .reindex(city_order)
            .reset_index()
        )
        st.dataframe(city_tbl, use_container_width=True, hide_index=True)


# ---------- TAB 5: STATUS PROGRAM ----------
with tab_status:
    st.subheader("Analisis Silang: Status Program VBI per Segmen")
    if not empty_guard(filtered):
        ct_abs = pd.crosstab(filtered["segment"], filtered["program_status"]).reindex(
            index=[s for s in SEGMENT_ORDER if s in filtered["segment"].unique()],
            columns=[st_ for st_ in STATUS_ORDER if st_ in filtered["program_status"].unique()],
            fill_value=0,
        )
        ct_pct = ct_abs.div(ct_abs.sum(axis=1), axis=0) * 100

        status_long = ct_pct.reset_index().melt(
            id_vars="segment", var_name="program_status", value_name="persen"
        )
        fig_st = px.bar(
            status_long,
            x="segment",
            y="persen",
            color="program_status",
            color_discrete_map=STATUS_COLORS,
            category_orders={"segment": SEGMENT_ORDER, "program_status": STATUS_ORDER},
            text_auto=".2f",
            labels={"segment": "Segmen", "persen": "Proporsi (%)", "program_status": "Status Program"},
            title="Proporsi Status Program per Segmen (%)",
        )
        fig_st.update_layout(barmode="stack", height=400, yaxis_range=[0, 100])
        st.plotly_chart(fig_st, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Jumlah Observasi**")
            st.dataframe(ct_abs, use_container_width=True)
        with c2:
            st.markdown("**Persentase per Segmen (%)**")
            st.dataframe(ct_pct.round(2), use_container_width=True)

        st.caption(
            "Analisis ini bersifat deskriptif untuk membaca konteks operasional, "
            "bukan pembuktian hubungan sebab-akibat."
        )


# ---------- TAB 6: PCA ----------
with tab_pca:
    st.subheader("Visualisasi Proyeksi PCA 2D")
    if not empty_guard(filtered):
        sample_n = min(8000, len(filtered))
        pca_sample = (
            filtered.sample(n=sample_n, random_state=42)
            if len(filtered) > sample_n
            else filtered
        )
        fig_pca = px.scatter(
            pca_sample,
            x="pca_1",
            y="pca_2",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"segment": SEGMENT_ORDER},
            opacity=0.65,
            labels={"pca_1": f"PC1 ({pca_meta['pc1_var_pct']}%)", "pca_2": f"PC2 ({pca_meta['pc2_var_pct']}%)", "segment": "Segmen"},
            title=f"Sebaran Segmen pada Ruang PCA 2D (menampilkan {sample_n:,} observasi)",
        )
        fig_pca.update_traces(marker=dict(size=5))
        fig_pca.update_layout(height=480)
        st.plotly_chart(fig_pca, use_container_width=True)
        st.caption(
            f"PCA dummy menjelaskan {pca_meta['total_var_pct']}% variasi "
            f"(PC1: {pca_meta['pc1_var_pct']}%, PC2: {pca_meta['pc2_var_pct']}%). "
            "Sebagai rujukan laporan aktual, PCA 2D menjelaskan 65,74% variasi "
            "(PC1: 41,49%, PC2: 24,25%). PCA hanya digunakan untuk visualisasi, bukan input model."
        )


# ---------- TAB 7: EVALUASI K-MEANS ----------
with tab_kmeans:
    st.subheader("Evaluasi Pemodelan K-Means (K = 2 s/d 6)")
    st.dataframe(kmeans_eval, use_container_width=True, hide_index=True)

    r1c1, r1c2 = st.columns(2)
    r2c1, r2c2 = st.columns(2)

    with r1c1:
        fig_in = px.line(kmeans_eval, x="k", y="inertia", markers=True, title="Inertia (Elbow Method)")
        fig_in.add_vline(x=3, line_dash="dash", line_color="#0072B2")
        st.plotly_chart(fig_in, use_container_width=True)

    with r1c2:
        fig_sil = px.line(kmeans_eval, x="k", y="silhouette", markers=True, title="Silhouette Score")
        fig_sil.add_vline(x=3, line_dash="dash", line_color="#0072B2")
        st.plotly_chart(fig_sil, use_container_width=True)

    with r2c1:
        fig_dbi = px.line(kmeans_eval, x="k", y="dbi", markers=True, title="Davies-Bouldin Index (makin rendah makin baik)")
        fig_dbi.add_vline(x=3, line_dash="dash", line_color="#0072B2")
        st.plotly_chart(fig_dbi, use_container_width=True)

    with r2c2:
        fig_chi = px.line(kmeans_eval, x="k", y="chi", markers=True, title="Calinski-Harabasz Index (makin tinggi makin baik)")
        fig_chi.add_vline(x=3, line_dash="dash", line_color="#0072B2")
        st.plotly_chart(fig_chi, use_container_width=True)

    st.info(
        "**Model Terpilih: K = 3** — CHI tertinggi (18.052,42), stabilitas ARI tertinggi (0,9941), "
        "dan mencakup 100% observasi. **Uji sensitivitas tanpa `acceptance_rate`:** "
        "Silhouette 0,4380 → 0,4369 dengan ARI = 0,9474."
    )


# ---------- TAB 8: EVALUASI DBSCAN ----------
with tab_dbscan:
    st.subheader("Evaluasi Pemodelan DBSCAN & Perbandingan Setara")
    st.dataframe(dbscan_eval, use_container_width=True, hide_index=True)
    st.caption(
        "CSV `dbscan_evaluation.csv` memuat parameter terbaik terverifikasi (eps=0,8; min_samples=15). "
        "Sisa baris kandidat parameter dari Tabel 4.4 skripsi dapat ditambahkan langsung ke CSV tersebut."
    )

    c_d1, c_d2 = st.columns(2)
    with c_d1:
        dbscan_dist = pd.DataFrame([
            {"Kelompok": "Cluster 0", "Observasi": 40435, "Persentase": 94.58},
            {"Kelompok": "Noise", "Observasi": 2267, "Persentase": 5.30},
            {"Kelompok": "Cluster 1", "Observasi": 30, "Persentase": 0.07},
            {"Kelompok": "Cluster 2", "Observasi": 18, "Persentase": 0.04},
        ])
        fig_db = px.bar(
            dbscan_dist,
            x="Kelompok",
            y="Observasi",
            text="Observasi",
            color="Kelompok",
            color_discrete_sequence=["#0072B2", "#999999", "#E69F00", "#CC79A7"],
            title="Distribusi Kelompok DBSCAN (eps=0,8; min_samples=15)",
        )
        fig_db.update_traces(texttemplate="%{y}", textposition="auto", showlegend=False)
        st.plotly_chart(fig_db, use_container_width=True)

    with c_d2:
        st.markdown("**Perbandingan Setara (40.483 Observasi Non-Noise yang Sama)**")
        compare_df = pd.DataFrame([
            {
                "Model": "K-Means (K=2)",
                "Cakupan": "100,00%",
                "Silhouette": 0.8295,
                "DBI": 0.8755,
                "CHI": 2285.35,
                "Struktur": "1 klaster dominan",
            },
            {
                "Model": "K-Means (K=3) *",
                "Cakupan": "100,00%",
                "Silhouette": 0.4503,
                "DBI": 1.0377,
                "CHI": 12816.89,
                "Struktur": "3 segmen bermakna & stabil",
            },
            {
                "Model": "DBSCAN (0,8; 15)",
                "Cakupan": "94,70%",
                "Silhouette": 0.7832,
                "DBI": 0.1490,
                "CHI": 1893.42,
                "Struktur": "1 klaster (94,58%) + 2 mikro + noise",
            },
        ])
        st.dataframe(compare_df, use_container_width=True, hide_index=True)
        st.caption("* Model utama yang dipilih untuk segmentasi operasional.")


# ---------- TAB 9: DATA DUMMY ----------
with tab_data:
    st.subheader("Pratinjau Data Dummy (Telah Dimasking)")
    if not empty_guard(filtered):
        max_rows = st.slider(
            "Jumlah baris ditampilkan",
            min_value=50,
            max_value=min(2000, max(50, len(filtered))),
            value=min(200, len(filtered)),
            step=50,
        )
        show_cols = [c for c in filtered.columns if c != "week_dt"]
        st.dataframe(filtered[show_cols].head(max_rows), use_container_width=True, hide_index=True)

        csv_bytes = filtered[show_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Unduh Data Terfilter (CSV)",
            data=csv_bytes,
            file_name="deploy_detail_dummy_filtered.csv",
            mime="text/csv",
        )