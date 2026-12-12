# Modul ini ditulis satu kali, lalu dipakai oleh notebook dan oleh aplikasi. Isinya: daftar nama fitur (URL 19, referensi 3, HTML 28, leksikal 14),
# extract_dataframe (menghitung 14 fitur leksikal dari teks URL, khusus Skenario 2), serta build_lookup dan predict_dataset_urls (jalur prediksi aplikasi).
# Ke-50 fitur numerik lainnya tidak dihitung ulang: nilainya dipakai apa adanya dari kolom dataset.
"""
url_features.py
================
Modul yang dipakai bersama oleh notebook dan aplikasi (app.py):
  1. Daftar nama fitur per kelompok (untuk memeriksa kolom dataset dan mengelompokkan fitur).
  2. Ekstraksi 14 fitur leksikal dari TEKS URL (satu-satunya fitur yang dihitung sendiri; khusus Skenario 2).
  3. Tabel pencarian URL dataset dan fungsi prediksi yang dipakai aplikasi.

Kelompok fitur:
  URL_FEATURES      (19) : fitur PhiUSIIL dari teks URL      -> dipakai apa adanya dari kolom dataset
  REF_FEATURES      (3)  : URLSimilarityIndex, TLDLegitimateProb, URLCharProb -> kolom dataset
  HTML_FEATURES     (28) : fitur dari isi halaman HTML        -> kolom dataset
  LEXICAL_FEATURES  (14) : fitur tambahan dari teks URL       -> DIHITUNG di modul ini
URL19 + REF3 + HTML28 = 50 fitur numerik dataset PhiUSIIL.
"""
import math
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

# Nama kolom sama dengan PhiUSIIL (termasuk salah ejaan 'Degits' dan 'Spacial')
URL_FEATURES = [
    "URLLength", "DomainLength", "IsDomainIP", "TLDLength", "NoOfSubDomain",
    "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
    "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
    "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL",
    "IsHTTPS", "CharContinuationRate",
]
REF_FEATURES = ["URLSimilarityIndex", "TLDLegitimateProb", "URLCharProb"]
HTML_FEATURES = [
    "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
    "URLTitleMatchScore", "HasFavicon", "Robots", "IsResponsive",
    "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription", "NoOfPopup",
    "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton",
    "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
    "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS",
    "NoOfSelfRef", "NoOfEmptyRef", "NoOfExternalRef",
]
LEXICAL_FEATURES = [
    "NoOfDots", "NoOfHyphens", "NoOfDotsInDomain", "NoOfHyphensInDomain",
    "PathLength", "QueryLength", "PathDepth",
    "URLEntropy", "DomainEntropy",
    "NoOfDigitsInDomain", "DigitRatioInDomain",
    "SuspiciousKeywordCount", "HasSuspiciousKeyword", "HasAtSymbol",
]
NUMERIC50 = URL_FEATURES + REF_FEATURES + HTML_FEATURES

SUSPICIOUS_KEYWORDS = [
    "login", "log-in", "signin", "sign-in", "verify", "verification", "secure",
    "account", "update", "confirm", "password", "passwd", "banking", "webscr",
    "wallet", "support", "billing", "invoice", "suspend", "unlock", "recover",
    "authenticate", "security", "validate",
]

_HERE = os.path.dirname(os.path.abspath(__file__))
LOOKUP_FILE = os.path.join(_HERE, "url_lookup.joblib")
_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*)://(.*)$", re.S)
_DIGIT_RE = re.compile(r"[0-9]")


# --------------------------------------------------------------------------
# (1) Fitur leksikal dari teks URL
# --------------------------------------------------------------------------
def split_url(url):
    """Pecah URL menjadi (scheme, host, path, query); tidak melempar error pada URL yang aneh."""
    url = str(url).strip()
    m = _SCHEME_RE.match(url)
    scheme, rest = (m.group(1).lower(), m.group(2)) if m else ("", url)
    cut = re.search(r"[/?#]", rest)
    authority = rest[:cut.start()] if cut else rest
    tail = rest[cut.start():] if cut else ""
    if "@" in authority:
        authority = authority.rsplit("@", 1)[1]
    if authority.startswith("["):                      # IPv6 literal
        end = authority.find("]")
        host = authority[:end + 1] if end != -1 else authority
    else:
        host = re.sub(r":\d*$", "", authority)
    q = tail.find("?")
    h = tail.find("#")
    path_end = min([i for i in (q, h) if i != -1], default=len(tail))
    path = tail[:path_end]
    query = ""
    if q != -1 and (h == -1 or q < h):
        query = tail[q + 1:(h if h != -1 else len(tail))]
    return scheme, host, path, query


def _entropy(s):
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def extract_lexical(url):
    """14 fitur leksikal dari satu string URL (dict, kunci = LEXICAL_FEATURES)."""
    url = str(url).strip()
    _, host, path, query = split_url(url)
    low = url.lower()
    host_digits = len(_DIGIT_RE.findall(host))
    kw_count = sum(1 for k in SUSPICIOUS_KEYWORDS if k in low)
    return {
        "NoOfDots": url.count("."),
        "NoOfHyphens": url.count("-"),
        "NoOfDotsInDomain": host.count("."),
        "NoOfHyphensInDomain": host.count("-"),
        "PathLength": len(path),
        "QueryLength": len(query),
        "PathDepth": len([s for s in path.split("/") if s]),
        "URLEntropy": _entropy(url),
        "DomainEntropy": _entropy(host),
        "NoOfDigitsInDomain": host_digits,
        "DigitRatioInDomain": host_digits / max(len(host), 1),
        "SuspiciousKeywordCount": kw_count,
        "HasSuspiciousKeyword": int(kw_count > 0),
        "HasAtSymbol": int("@" in url),
    }


def extract_dataframe(urls):
    """Fitur leksikal untuk banyak URL -> DataFrame (urutan kolom = LEXICAL_FEATURES)."""
    return pd.DataFrame([extract_lexical(u) for u in urls], columns=LEXICAL_FEATURES)


# --------------------------------------------------------------------------
# (2) Model & tabel pencarian URL dataset (jalur prediksi aplikasi)
# --------------------------------------------------------------------------
def load_bundle(path="phishing_model.joblib"):
    import joblib
    return joblib.load(path)


def build_lookup(urls, X, y, is_test, is_val=None, path=LOOKUP_FILE):
    """Simpan tabel URL -> fitur asli (float64) + label + penanda data uji/validasi (sisanya = latih)."""
    import joblib
    is_val = np.zeros(len(urls), bool) if is_val is None else np.asarray(is_val).astype(bool)
    obj = {"urls": [str(u) for u in urls], "columns": list(X.columns),
           "features": np.ascontiguousarray(X.to_numpy(dtype=np.float64)),
           "label": np.asarray(y).astype(np.int8), "is_test": np.asarray(is_test).astype(bool), "is_val": is_val}
    joblib.dump(obj, path, compress=3)
    return obj


def load_lookup(path=LOOKUP_FILE):
    import joblib
    lk = joblib.load(path)
    lk["index"] = {u: i for i, u in enumerate(lk["urls"])}
    return lk


def _candidates(q):
    q = str(q).strip()
    c = [q]
    if q and not _SCHEME_RE.match(q):                      # pengguna tidak mengetik skema
        for sch in ("https://", "http://"):
            c += [sch + q, sch + "www." + q]
    c += [x + "/" for x in c if not x.endswith("/")] + [x.rstrip("/") for x in c if x.endswith("/")]
    return list(dict.fromkeys(x for x in c if x))


def find_url(q, lk):
    """Indeks baris URL di dataset (pencocokan persis; skema/garis miring akhir dicoba otomatis) atau None."""
    for cand in _candidates(q):
        i = lk["index"].get(cand)
        if i is not None:
            return i
    return None


def suggest_urls(q, lk, n=5):
    """URL dataset yang mengandung teks yang diketik (untuk saran jika tidak ditemukan)."""
    ql = str(q).strip().lower()
    if len(ql) < 4:
        return []
    out = []
    for u in lk["urls"]:
        if ql in u.lower():
            out.append(u)
            if len(out) >= n:
                break
    return out


def predict_dataset_urls(urls, bundle, lk, threshold=0.5):
    """SATU-SATUNYA jalur prediksi aplikasi (tab 'Cek satu URL' dan tab uji memakai fungsi ini).
    Kolom: url_input, url_dataset, ditemukan, proba_phishing, prediksi, label_dataset, sesuai, data."""
    urls = [str(u) for u in urls]
    idx = [find_url(u, lk) for u in urls]
    found = np.array([i is not None for i in idx])
    res = pd.DataFrame({"url_input": urls, "url_dataset": None, "ditemukan": found, "proba_phishing": np.nan,
                        "prediksi": None, "label_dataset": None, "sesuai": None, "data": None}, dtype=object)
    if found.any():
        rows = np.array([i for i in idx if i is not None])
        X = pd.DataFrame(lk["features"][rows], columns=lk["columns"])[bundle["feature_names"]]
        proba = bundle["pipeline"].predict_proba(X)[:, 1]
        pred = np.where(proba >= threshold, "PHISHING", "LEGITIMATE")
        lab = np.where(lk["label"][rows] == 1, "PHISHING", "LEGITIMATE")
        split = np.where(lk["is_test"], "uji", np.where(lk.get("is_val", np.zeros(len(lk["urls"]), bool)), "validasi", "latih"))
        pos = np.where(found)[0]
        res.loc[pos, "url_dataset"] = [lk["urls"][i] for i in rows]
        res.loc[pos, "proba_phishing"] = proba
        res.loc[pos, "prediksi"] = pred
        res.loc[pos, "label_dataset"] = lab
        res.loc[pos, "sesuai"] = pred == lab
        res.loc[pos, "data"] = split[rows]
    res["proba_phishing"] = res["proba_phishing"].astype(float)
    return res


def sample_test_urls(lk, n=50, seed=None):
    """Ambil n URL acak dari DATA UJI dataset."""
    rng = np.random.RandomState(seed)
    pool = np.where(lk["is_test"])[0]
    return [lk["urls"][i] for i in rng.choice(pool, min(n, len(pool)), replace=False)]
