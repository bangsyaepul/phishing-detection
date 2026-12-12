
import streamlit as st
import url_features as uf

st.set_page_config(
    page_title="Detektor URL Phishing (PhiUSIIL)",
    page_icon="🛡️",
    layout="wide"
)

# =====================================================
# LOAD MODEL DAN DATASET
# =====================================================

@st.cache_resource
def get_bundle():
    return uf.load_bundle("phishing_model.joblib")


@st.cache_resource
def get_lookup():
    return uf.load_lookup("url_lookup.joblib")


bundle = get_bundle()
lk = get_lookup()

m = bundle["metrics"]
THRESHOLD = 0.50


# =====================================================
# CSS: DARK MODE DAN RESPONSIVE DESIGN
# =====================================================

st.markdown("""
<style>

/* BACKGROUND */

.stApp {
    background-color: #0e1117 !important;
    color: #f1f5f9 !important;
}

html, body {
    background-color: #0e1117 !important;
}

/* HEADER STREAMLIT */

header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"] {
    background-color: #0e1117 !important;
}

/* AREA UTAMA */

.block-container {
    max-width: 1100px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

/* HEADER */

h1 {
    font-size: 2.4rem !important;
    font-weight: 750 !important;
    text-align: center;
    color: #f8fafc !important;
    margin-bottom: 0.5rem !important;
}

/* DESKRIPSI */

.stApp [data-testid="stCaptionContainer"] {
    text-align: left !important;
    font-size: 1rem;
    line-height: 1.7;
    color: #aab4c3 !important;
    margin-bottom: 1.5rem;
}

/* TAB */

.stTabs {
    width: 100%;
}

.stTabs [data-baseweb="tab-list"] {
    display: flex;
    justify-content: flex-start;
    gap: 12px;
    width: 100%;
    border-bottom: 1px solid #303846;
}

.stTabs [data-baseweb="tab"] {
    height: 55px;
    padding: 0 15px;
    font-size: 1.05rem;
    font-weight: 650;
    color: #cbd5e1 !important;
    white-space: nowrap;
}

.stTabs [aria-selected="true"] {
    color: #60a5fa !important;
}

.stTabs [data-baseweb="tab-panel"] {
    width: 100%;
    padding-top: 1.5rem;
    box-sizing: border-box;
}

/* LABEL INPUT */

.stTextInput label {
    font-size: 1.05rem !important;
    font-weight: 650 !important;
    color: #f1f5f9 !important;
}

/* INPUT URL */

.stTextInput input {
    min-height: 52px;
    font-size: 1.05rem !important;
    background-color: #1c2330 !important;
    color: #ffffff !important;
    border: 1px solid #475569 !important;
    border-radius: 9px !important;
}

.stTextInput input::placeholder {
    color: #94a3b8 !important;
}

/* TOMBOL */

.stButton > button {
    min-height: 48px;
    padding: 0.5rem 1.5rem;
    font-size: 1.02rem !important;
    font-weight: 650;
    border-radius: 9px !important;
    background-color: #2563eb !important;
    color: #ffffff !important;
    border: 1px solid #2563eb !important;
    box-shadow: none !important;
}

.stButton > button:hover {
    background-color: #1d4ed8 !important;
    border-color: #1d4ed8 !important;
    color: #ffffff !important;
}

.stButton > button:focus {
    color: #ffffff !important;
    border-color: #60a5fa !important;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.25) !important;
}

/* TEKS DAN JUDUL */

.stMarkdown p {
    color: #e2e8f0 !important;
    font-size: 1rem;
    line-height: 1.5;
    margin-bottom: 0.85rem;
}

.stMarkdown h3 {
    color: #f8fafc !important;
    font-size: 1.35rem !important;
    font-weight: 700;
}

/* HASIL PREDIKSI */

[data-testid="stAlert"] {
    border-radius: 10px;
    font-size: 1.05rem;
}

/* PROGRESS BAR CUSTOM */

.custom-progress {
    width: 100%;
    height: 10px;
    background-color: #263244;
    border-radius: 999px;
    overflow: hidden;
    margin-top: 8px;
    margin-bottom: 24px;
}

.custom-progress-fill {
    height: 100%;
    background-color: #2563eb;
    border-radius: 999px;
    transition: width 0.3s ease;
}

/* METRIC */

[data-testid="stMetric"] {
    background-color: #1c2330;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #303846;
    margin: 1rem 0 1.5rem 0;
}

[data-testid="stMetricLabel"] {
    color: #cbd5e1 !important;
    font-size: 1rem;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 2rem;
}

/* TABEL */

[data-testid="stDataFrame"] {
    border: 1px solid #303846;
    border-radius: 10px;
}

/* GARIS PEMISAH */

hr {
    border-color: #303846 !important;
}

/* RESPONSIVE UNTUK HP */

@media (max-width: 768px) {

    .block-container {
        padding: 1.5rem 1rem;
    }

    h1 {
        font-size: 1.8rem !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 3px;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 0 8px;
        font-size: 0.85rem;
    }

    .stMarkdown p {
        font-size: 0.95rem;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# HEADER APLIKASI
# =====================================================

st.title("🛡️ Detektor URL Phishing")


# =====================================================
# LAYOUT UTAMA
# =====================================================

left, center, right = st.columns([1, 5, 1])

with center:

    # DESKRIPSI APLIKASI

    st.caption(
        "Website ini hanya memproses URL yang ada di dataset PhiUSIIL. "
        "Tidak mencakup pemblokiran URL maupun deteksi secara realtime."
    )

    # =================================================
    # MENU TAB
    # =================================================

    tab1, tab2 = st.tabs([
        "Cek satu URL",
        "Uji dengan URL dataset PhiUSIIL"
    ])


    # =================================================
    # TAB 1: CEK SATU URL
    # =================================================

    with tab1:

        url = st.text_input(
            "Masukkan URL yang ada di dataset PhiUSIIL",
            placeholder="https://www.example.com"
        )

        if st.button(
            "Periksa",
            type="primary",
            use_container_width=True
        ) and url.strip():

            # PROSES PREDIKSI

            r = uf.predict_dataset_urls(
                [url],
                bundle,
                lk,
                THRESHOLD
            ).iloc[0]

            # URL TIDAK DITEMUKAN

            if not r["ditemukan"]:

                st.error(
                    "URL tidak ditemukan di dataset PhiUSIIL, "
                    "sehingga tidak diproses."
                )

                sug = uf.suggest_urls(url, lk, 5)

                if sug:

                    st.write("URL dataset yang mirip:")

                    for s in sug:
                        st.code(s, language=None)

            # URL DITEMUKAN

            else:

                # URL TIDAK DITAMPILKAN ULANG DI SINI

                st.markdown("### Hasil Prediksi")

                # PROBABILITAS PHISHING

                probability = float(r["proba_phishing"])

                # HASIL PREDIKSI

                if r["prediksi"] == "PHISHING":

                    st.error(
                        f"⚠️ **PHISHING** — probabilitas "
                        f"{probability:.1%}"
                    )

                else:

                    st.success(
                        f"✅ **LEGITIMATE** — probabilitas phishing "
                        f"{probability:.1%}"
                    )

                # PROGRESS BAR CUSTOM

                progress_value = min(
                    max(probability * 100, 0.0),
                    100.0
                )

                st.markdown(
                    f"""
                    <div class="custom-progress">
                        <div
                            class="custom-progress-fill"
                            style="width: {progress_value:.6f}%;">
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                # STATUS KESESUAIAN

                if bool(r["sesuai"]):

                    status = ":green[**PREDIKSI SESUAI ✅**]"

                else:

                    status = ":red[**PREDIKSI TIDAK SESUAI ❌**]"

                # INFORMASI HASIL

                st.markdown(
                    f"""
                    **Prediksi Aplikasi:** {r['prediksi']}

                    **Label Dataset:** {r['label_dataset']}

                    {status}
                    """
                )


    # =================================================
    # TAB 2: UJI DENGAN URL DATASET PHIUSIIL
    # =================================================

    with tab2:

        st.write(
            "Sampel acak dari **50 data uji** PhiUSIIL "
            "(tidak dipakai saat melatih model)."
        )

        if st.button(
            "Uji 50 Sampel Acak",
            type="primary",
            use_container_width=True
        ):

            # MENGAMBIL 50 URL ACAK DARI DATA UJI

            out = uf.predict_dataset_urls(
                uf.sample_test_urls(lk, 50),
                bundle,
                lk,
                THRESHOLD
            )

            # MENGHITUNG KESESUAIAN PREDIKSI

            ok = out["sesuai"].astype(bool)

            st.metric(
                "Kesesuaian prediksi dengan label dataset",
                f"{ok.mean():.2%}",
                f"{int(ok.sum())}/{len(out)} URL"
            )

            # MENYIAPKAN TABEL HASIL

            view = out[
                [
                    "url_dataset",
                    "proba_phishing",
                    "prediksi",
                    "label_dataset",
                    "sesuai"
                ]
            ].rename(
                columns={
                    "url_dataset": "url"
                }
            )

            # HASIL PEMERIKSAAN

            st.markdown("### Hasil Pemeriksaan")

            st.dataframe(
                view,
                use_container_width=True,
                hide_index=True
            )
