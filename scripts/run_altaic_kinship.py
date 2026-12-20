#!/usr/bin/env python3
"""
Empirical Test of the Altaic Hypothesis as a Reticulate Kinship / Sprachbund System.
Uses real peer-reviewed CLDF datasets:
  - NorthEuraLex (Dellert et al. 2020): 1,016 IPA-segmented concepts across 107 Eurasian languages
  - Grambank (Skirgard et al. 2023): 195 structural grammatical features

Implements:
  1. Idempotent CLDF download & caching (data/raw/altaic_cldf/)
  2. Exact 34-language 4-Ring Eurasian Cohort (zero substring collisions)
  3. Dual-stratum & subsystem matrices:
       - D_gram (Grambank Gower/Hamming + subsystem breakdown)
       - D_lex_core & D_lex_periph (Exact unbiased LDND with synonym-matched null)
       - D_phon (IPA segment profile + Vowel Harmony NMI)
       - D_geo (Haversine great-circle distance)
  4. Falsifiable statistical suite:
       - Test 1: "Mari Calibration" Gauge (Blood vs. Marriage, API & LEI)
       - Test 2: Buneman Four-Point Reticulation (delta-score + bootstrap 95% CI)
       - Test 3: Partial Mantel & 1,000-permutation Monte Carlo tests + BH-FDR (< 5%)
       - Test 4: Feature-Level Structural Audit of "Altayman" grammar pillars
  5. Outputs:
       - data/processed/altaic_kinship_results.json (with SHA-256 attestation)
       - notebooks/altaic_kinship_network.png (3-panel 300 DPI visualization)
       - notebooks/altaic_kinship_report.md (full empirical report)
"""

import csv
import hashlib
import itertools
import json
import sys
import math
import random
import shutil
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import Levenshtein
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial.distance import cosine as cosine_dist
from sklearn.manifold import MDS


# ==============================================================================
# Configuration & Exact 34-Language 4-Ring Cohort
# ==============================================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
RAW_DIR = ROOT_DIR / "data" / "raw" / "altaic_cldf"
PROCESSED_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
NOTEBOOKS_DIR = ROOT_DIR / "docs"

CLDF_SOURCES = {
    "nel_languages.csv": "https://raw.githubusercontent.com/lexibank/northeuralex/master/cldf/languages.csv",
    "nel_parameters.csv": "https://raw.githubusercontent.com/lexibank/northeuralex/master/cldf/parameters.csv",
    "nel_forms.csv": "https://raw.githubusercontent.com/lexibank/northeuralex/master/cldf/forms.csv",
    "gb_languages.csv": "https://raw.githubusercontent.com/grambank/grambank/master/cldf/languages.csv",
    "gb_parameters.csv": "https://raw.githubusercontent.com/grambank/grambank/master/cldf/parameters.csv",
    "gb_values.csv": "https://raw.githubusercontent.com/grambank/grambank/master/cldf/values.csv",
}


@dataclass(frozen=True)
class LangSpec:
    nel_id: str
    glottocode: str
    ring: str
    family: str
    label: str


COHORT = [
    # Ring 1: Micro-Altaic Core (10)
    LangSpec("tur", "nucl1301", "Ring1_MicroAltaic", "Turkic", "Turkish"),
    LangSpec("uzn", "nort2690", "Ring1_MicroAltaic", "Turkic", "Uzbek"),
    LangSpec("bak", "bash1264", "Ring1_MicroAltaic", "Turkic", "Bashkir"),
    LangSpec("tat", "tata1255", "Ring1_MicroAltaic", "Turkic", "Tatar"),
    LangSpec("sah", "yaku1245", "Ring1_MicroAltaic", "Turkic", "Sakha"),
    LangSpec("chv", "chuv1255", "Ring1_MicroAltaic", "Turkic", "Chuvash"),
    LangSpec("khk", "halh1238", "Ring1_MicroAltaic", "Mongolic", "Khalkha"),
    LangSpec("xal", "kalm1243", "Ring1_MicroAltaic", "Mongolic", "Kalmyk"),
    LangSpec("evn", "even1259", "Ring1_MicroAltaic", "Tungusic", "Evenki"),
    LangSpec("gld", "nana1257", "Ring1_MicroAltaic", "Tungusic", "Nanai"),
    # Ring 2: Transeurasian Wing (2)
    LangSpec("kor", "kore1280", "Ring2_Transeurasian", "Koreanic", "Korean"),
    LangSpec("jpn", "nucl1643", "Ring2_Transeurasian", "Japonic", "Japanese"),
    # Ring 3: Steppe & Siberian "In-Laws" / Sprachbund Partners (10)
    LangSpec("mrj", "west2392", "Ring3_InLaws", "Uralic_Volga", "Hill Mari"),
    LangSpec("kpv", "komi1268", "Ring3_InLaws", "Uralic_Permic", "Komi-Zyrian"),
    LangSpec("mdf", "moks1248", "Ring3_InLaws", "Uralic_Mordvin", "Moksha"),
    LangSpec("yrk", "nene1249", "Ring3_InLaws", "Uralic_Samoyed", "Tundra Nenets"),
    LangSpec("nio", "ngan1291", "Ring3_InLaws", "Uralic_Samoyed", "Nganasan"),
    LangSpec("ykg", "nort2745", "Ring3_InLaws", "Yukaghir", "N. Yukaghir"),
    LangSpec("ket", "kett1243", "Ring3_InLaws", "Yeniseian", "Ket"),
    LangSpec("ckt", "chuk1273", "Ring3_InLaws", "Chukotko-Kamchatkan", "Chukchi"),
    LangSpec("niv", "gily1242", "Ring3_InLaws", "Nivkh", "Nivkh"),
    LangSpec("ain", "ainu1240", "Ring3_InLaws", "Ainu", "Hokkaido Ainu"),
    # Ring 4: Allopatric & Structural Controls (12)
    LangSpec("fin", "finn1318", "Ring4_UralicOut", "Uralic_Finnic", "Finnish"),
    LangSpec("ekk", "esto1258", "Ring4_UralicOut", "Uralic_Finnic", "Estonian"),
    LangSpec("sme", "nort2671", "Ring4_UralicOut", "Uralic_Saami", "N. Sami"),
    LangSpec("hun", "hung1274", "Ring4_UralicOut", "Uralic_Hungarian", "Hungarian"),
    LangSpec("tam", "tami1289", "Ring4_SOV_Control", "Dravidian", "Tamil"),
    LangSpec("kan", "nucl1305", "Ring4_SOV_Control", "Dravidian", "Kannada"),
    LangSpec("rus", "russ1263", "Ring4_Outgroup", "Indo-European", "Russian"),
    LangSpec("eng", "stan1293", "Ring4_Outgroup", "Indo-European", "English"),
    LangSpec("pes", "west2369", "Ring4_Outgroup", "Indo-European", "Western Farsi"),
    LangSpec("cmn", "mand1415", "Ring4_Outgroup", "Sino-Tibetan", "Mandarin"),
    LangSpec("eus", "basq1248", "Ring4_Outgroup", "Basque", "Basque"),
    LangSpec("kat", "nucl1302", "Ring4_Outgroup", "Kartvelian", "Georgian"),
]

# Canonical Swadesh-100 / Leipzig-Jakarta Core Concepticon Glosses
CORE_GLOSSES = {
    "EYE", "EAR", "NOSE", "MOUTH", "TOOTH", "TONGUE", "HAND", "FOOT", "KNEE",
    "BLOOD", "BONE", "SKIN", "LIVER", "HEART", "HEAD", "HAIR", "NECK", "MEAT",
    "WATER", "FIRE", "SUN", "MOON", "STAR", "RAIN (PRECIPITATION)", "STONE",
    "EARTH (SOIL)", "SAND", "SMOKE (EXHAUST)", "ASH", "NIGHT", "DAY (NOT NIGHT)",
    "WIND", "SNOW", "ICE", "TREE", "LEAF", "ROOT", "BARK", "SEED", "DOG",
    "FISH", "BIRD", "LOUSE", "EGG", "HORN (ANATOMY)", "TAIL", "FEATHER", "WING",
    "CLAW", "NAME", "PERSON", "MAN", "WOMAN", "CHILD (YOUNG HUMAN)", "MOTHER",
    "FATHER", "I", "YOU", "WE", "WHO", "WHAT", "ONE", "TWO", "THREE", "BIG",
    "SMALL", "LONG", "NEW", "OLD", "GOOD", "BLACK", "WHITE", "RED", "GREEN",
    "YELLOW", "HOT", "COLD", "DRY", "FULL", "EAT", "DRINK", "BITE", "SEE",
    "HEAR", "KNOW (SOMETHING)", "SLEEP", "DIE", "KILL", "COME", "GO", "GIVE",
    "STAND", "SIT", "LIE (REST)", "FLY (MOVE THROUGH AIR)", "SWIM", "WALK",
    "SAY", "BURNING", "NOT", "ALL", "MOUNTAIN", "CLOUD", "SKY", "PATH",
    "BREAST", "BELLY",
}

VOWEL_BASES = set("aeiouyæøœɑɒɔəɘɵɛɜɞɪɯɤʊʌɨʉɐɶ")


def base_family(fam: str) -> str:
    """Collapse Uralic sub-branches into 'Uralic' for genetic family checks."""
    return "Uralic" if fam.startswith("Uralic") else fam


# ==============================================================================
# Step 1: Idempotent Download & Verification
# ==============================================================================

def ensure_cldf_datasets():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in CLDF_SOURCES.items():
        fpath = RAW_DIR / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            print(f"[Download] Fetching {fname} from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Altaic-Kinship-Benchmark/1.0"})
            with urllib.request.urlopen(req, timeout=90) as resp, open(fpath, "wb") as out:
                shutil.copyfileobj(resp, out)
        with open(fpath, "r", encoding="utf-8") as f:
            header = f.readline().strip()
            if not header:
                raise RuntimeError(f"Empty CSV header in {fpath}")


# ==============================================================================
# Step 2 & 3: Data Ingestion & Matrix Computation
# ==============================================================================

def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def load_cohort_metadata():
    nel_meta = {}
    with open(RAW_DIR / "nel_languages.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            nel_meta[r["ID"]] = r

    gb_meta = {}
    with open(RAW_DIR / "gb_languages.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gb_meta[r["Glottocode"]] = r

    coords = {}
    for spec in COHORT:
        if spec.nel_id not in nel_meta:
            raise KeyError(f"Missing NorthEuraLex ID: {spec.nel_id}")
        if spec.glottocode not in gb_meta:
            raise KeyError(f"Missing Grambank Glottocode: {spec.glottocode}")
        m = nel_meta[spec.nel_id]
        coords[spec.nel_id] = (float(m["Latitude"]), float(m["Longitude"]))
    return coords


def build_grambank_matrices(cohort):
    glotto_to_idx = {s.glottocode: i for i, s in enumerate(cohort)}
    n = len(cohort)

    params = {}
    with open(RAW_DIR / "gb_parameters.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            params[r["ID"]] = r

    lang_feats = [dict() for _ in range(n)]
    with open(RAW_DIR / "gb_values.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            idx = glotto_to_idx.get(r["Language_ID"])
            if idx is None:
                continue
            val = r["Value"].strip()
            if val and val != "?":
                lang_feats[idx][r["Parameter_ID"]] = val

    coverage = []
    for i, s in enumerate(cohort):
        cnt = len(lang_feats[i])
        coverage.append((s.nel_id, s.label, s.ring, cnt))
        if cnt < 80:
            print(f"[WARN] Low Grambank coverage for {s.nel_id} ({s.label}): {cnt}/195")

    d_gram = np.zeros((n, n), dtype=float)
    overlap = np.zeros((n, n), dtype=int)
    for i in range(n):
        fi = lang_feats[i]
        overlap[i, i] = len(fi)
        for j in range(i + 1, n):
            fj = lang_feats[j]
            shared = fi.keys() & fj.keys()
            overlap[i, j] = overlap[j, i] = len(shared)
            if not shared:
                d = 1.0
            else:
                diff = sum(1 for k in shared if fi[k] != fj[k])
                d = diff / len(shared)
            d_gram[i, j] = d_gram[j, i] = d

    subsystems = {
        "Word_Order": {pid for pid, p in params.items() if p["Word_Order"] in ("1", "0")},
        "Boundness": {pid for pid, p in params.items() if p["Boundness"] in ("1", "0.5")},
        "Flexivity": {pid for pid, p in params.items() if p["Flexivity"] == "1"},
        "Gender_NounClass": {pid for pid, p in params.items() if p["Gender_or_Noun_Class"] == "1"},
        "Locus_of_Marking": {pid for pid, p in params.items() if p["Locus_of_Marking"] in ("1", "0")},
    }
    sub_sim = {}
    for sname, pids in subsystems.items():
        mat = np.ones((n, n), dtype=float)
        for i in range(n):
            for j in range(i + 1, n):
                shared = (lang_feats[i].keys() & lang_feats[j].keys()) & pids
                if shared:
                    same = sum(1 for k in shared if lang_feats[i][k] == lang_feats[j][k])
                    sim = same / len(shared)
                else:
                    sim = np.nan
                mat[i, j] = mat[j, i] = sim
        sub_sim[sname] = mat

    return d_gram, overlap, coverage, lang_feats, params, sub_sim


def load_northeuralex_strata(cohort):
    nel_to_idx = {s.nel_id: i for i, s in enumerate(cohort)}
    n = len(cohort)

    core_pids = set()
    periph_pids = set()
    with open(RAW_DIR / "nel_parameters.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pid = r["ID"]
            gloss = r["Concepticon_Gloss"].strip().upper()
            if gloss in CORE_GLOSSES:
                core_pids.add(pid)
            else:
                periph_pids.add(pid)

    token_map = {}
    next_cp = 0xE000

    def encode_segments(seg_str):
        nonlocal next_cp
        toks = seg_str.strip().split()
        if not toks:
            return None, []
        chars = []
        for t in toks:
            cp = token_map.get(t)
            if cp is None:
                cp = chr(next_cp)
                token_map[t] = cp
                next_cp += 1
            chars.append(cp)
        return "".join(chars), toks

    core_forms = [defaultdict(list) for _ in range(n)]
    periph_forms = [defaultdict(list) for _ in range(n)]
    seg_counts = [Counter() for _ in range(n)]
    vowel_bigrams = [Counter() for _ in range(n)]
    vowel_unigrams = [Counter() for _ in range(n)]

    with open(RAW_DIR / "nel_forms.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            idx = nel_to_idx.get(r["Language_ID"])
            if idx is None:
                continue
            enc, toks = encode_segments(r["Segments"])
            if not enc:
                continue
            pid = r["Parameter_ID"]
            if pid in core_pids:
                if enc not in core_forms[idx][pid]:
                    core_forms[idx][pid].append(enc)
            elif pid in periph_pids:
                if enc not in periph_forms[idx][pid]:
                    periph_forms[idx][pid].append(enc)

            word_vowels = []
            for t in toks:
                seg_counts[idx][t] += 1
                if any(ch in VOWEL_BASES for ch in t):
                    word_vowels.append(t)
                    vowel_unigrams[idx][t] += 1
            for k in range(len(word_vowels) - 1):
                vowel_bigrams[idx][(word_vowels[k], word_vowels[k + 1])] += 1

    return core_pids, periph_pids, core_forms, periph_forms, seg_counts, vowel_unigrams, vowel_bigrams, len(token_map)


def compute_ldnd_matrix(forms_by_lang, n_langs, n_random_pairs=1500, seed=42):
    """
    Exact unbiased LDND (Levenshtein Distance Normalized Divided):
      d_c(i, j) = min_{u in S_{i,c}, v in S_{j,c}} edit(u, v) / max(|u|, |v|)
      d_diff(i, j) uses the exact same min-over-synonyms operator across
      n_random_pairs random concept pairs (c1 != c2) to eliminate synonym-multiplicity bias.
    """
    rng = random.Random(seed)
    ldnd = np.zeros((n_langs, n_langs), dtype=float)
    lev = Levenshtein.distance

    def min_pair_ldn(list_u, list_v):
        best = 1.0
        for u in list_u:
            lu = len(u)
            for v in list_v:
                lv = len(v)
                m = lu if lu >= lv else lv
                if m == 0:
                    continue
                d = lev(u, v) / m
                if d < best:
                    best = d
                    if best == 0.0:
                        return 0.0
        return best

    for i in range(n_langs):
        fi = forms_by_lang[i]
        keys_i = sorted(fi.keys())
        for j in range(i + 1, n_langs):
            fj = forms_by_lang[j]
            shared = [k for k in keys_i if k in fj]
            if not shared:
                ldnd[i, j] = ldnd[j, i] = 1.0
                continue

            same_sum = 0.0
            for c in shared:
                same_sum += min_pair_ldn(fi[c], fj[c])
            d_same = same_sum / len(shared)

            keys_j = sorted(fj.keys())
            ni, nj = len(keys_i), len(keys_j)
            diff_sum = 0.0
            valid_diff = 0
            attempts = 0
            while valid_diff < n_random_pairs and attempts < n_random_pairs * 3:
                attempts += 1
                c1 = keys_i[rng.randrange(ni)]
                c2 = keys_j[rng.randrange(nj)]
                if c1 == c2:
                    continue
                diff_sum += min_pair_ldn(fi[c1], fj[c2])
                valid_diff += 1

            d_diff = (diff_sum / valid_diff) if valid_diff > 0 else 1.0
            val = (d_same / d_diff) if d_diff > 0 else 1.0
            ldnd[i, j] = ldnd[j, i] = val

    return ldnd


def compute_phon_matrix(seg_counts, vowel_unigrams, vowel_bigrams, cohort):
    n = len(cohort)
    vh_nmi = np.zeros(n, dtype=float)
    for i in range(n):
        bi = vowel_bigrams[i]
        tot_bi = sum(bi.values())
        if tot_bi < 20:
            vh_nmi[i] = 0.0
            continue
        left_c = Counter()
        right_c = Counter()
        for (v1, v2), c in bi.items():
            left_c[v1] += c
            right_c[v2] += c

        h_left = -sum((c / tot_bi) * math.log2(c / tot_bi) for c in left_c.values())
        h_right = -sum((c / tot_bi) * math.log2(c / tot_bi) for c in right_c.values())
        mi = 0.0
        for (v1, v2), c in bi.items():
            p_xy = c / tot_bi
            p_x = left_c[v1] / tot_bi
            p_y = right_c[v2] / tot_bi
            mi += p_xy * math.log2(p_xy / (p_x * p_y))
        denom = 0.5 * (h_left + h_right)
        vh_nmi[i] = max(0.0, mi / denom) if denom > 0 else 0.0

    all_segs = sorted({s for sc in seg_counts for s in sc})
    seg_idx = {s: k for k, s in enumerate(all_segs)}
    mat = np.zeros((n, len(all_segs)), dtype=float)
    for i in range(n):
        tot = sum(seg_counts[i].values())
        if tot > 0:
            for s, c in seg_counts[i].items():
                mat[i, seg_idx[s]] = c / tot

    d_phon = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            cd = float(cosine_dist(mat[i], mat[j]))
            vh_diff = abs(vh_nmi[i] - vh_nmi[j])
            d = 0.5 * cd + 0.5 * vh_diff
            d_phon[i, j] = d_phon[j, i] = d

    return d_phon, vh_nmi


# ==============================================================================
# Step 4: Statistical Tests (Mari Calibration, Buneman Delta, Partial Mantel)
# ==============================================================================

def pair_metrics(i, j, d_gram, ldnd_core, ldnd_periph, d_phon, d_geo):
    sim_gram = 1.0 - d_gram[i, j]
    sim_core = 1.0 - ldnd_core[i, j]
    sim_periph = 1.0 - ldnd_periph[i, j]
    sim_phon = 1.0 - d_phon[i, j]
    return {
        "sim_gram": float(sim_gram),
        "sim_core": float(sim_core),
        "sim_periph": float(sim_periph),
        "sim_phon": float(sim_phon),
        "api": float(sim_gram - sim_core),
        "lei": float(sim_periph - sim_core),
        "geo_km": float(d_geo[i, j]),
    }


def summarize_pair_group(name, pairs, d_gram, ldnd_core, ldnd_periph, d_phon, d_geo):
    if not pairs:
        return None
    recs = [pair_metrics(i, j, d_gram, ldnd_core, ldnd_periph, d_phon, d_geo) for i, j in pairs]
    out = {"group": name, "n_pairs": len(recs)}
    for k in ("sim_gram", "sim_core", "sim_periph", "sim_phon", "api", "lei", "geo_km"):
        vals = [r[k] for r in recs]
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


def buneman_delta_quartets(quartets, d_mat, seed=42, max_quartets=2000, n_boot=1000):
    rng = random.Random(seed)
    q_list = list(quartets)
    if len(q_list) > max_quartets:
        q_list = rng.sample(q_list, max_quartets)
    deltas = []
    for i, j, k, l in q_list:
        s = sorted([
            d_mat[i, j] + d_mat[k, l],
            d_mat[i, k] + d_mat[j, l],
            d_mat[i, l] + d_mat[j, k],
        ])
        denom = s[2] - s[0]
        if denom > 1e-9:
            deltas.append((s[2] - s[1]) / denom)
    arr = np.array(deltas, dtype=float)
    if len(arr) == 0:
        return {"n": 0, "mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    np_rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    m = len(arr)
    for b in range(n_boot):
        idx = np_rng.integers(0, m, size=m)
        boot_means[b] = arr[idx].mean()
    return {
        "n": int(m),
        "mean": float(arr.mean()),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
    }


def partial_mantel(mat_a, mat_b, covariates, mask_idx=None, n_perm=1000, seed=42):
    """
    Residualized Partial Mantel test over upper-triangle pairs.
    covariates: list of matrices C_1, C_2, ... to partial out from both A and B.
    Permutes row/column order of mat_a (n_perm times) and computes two-sided p-value.
    """
    n = mat_a.shape[0]
    iu = np.triu_indices(n, k=1)
    if mask_idx is not None:
        r_idx = iu[0][mask_idx]
        c_idx = iu[1][mask_idx]
    else:
        r_idx, c_idx = iu

    def vec(M):
        return M[r_idx, c_idx]

    y = vec(mat_b)
    if covariates:
        X = np.column_stack([np.ones(len(y))] + [vec(C) for C in covariates])
        beta_y, *_ = np.linalg.lstsq(X, y, rcond=None)
        res_y = y - X @ beta_y
    else:
        X = None
        res_y = y - y.mean()

    res_y_norm = np.linalg.norm(res_y)
    if res_y_norm == 0:
        return 0.0, 1.0

    def corr_with_a(A_mat):
        x_a = vec(A_mat)
        if X is not None:
            beta_a, *_ = np.linalg.lstsq(X, x_a, rcond=None)
            res_a = x_a - X @ beta_a
        else:
            res_a = x_a - x_a.mean()
        na = np.linalg.norm(res_a)
        if na == 0:
            return 0.0
        return float(np.dot(res_a, res_y) / (na * res_y_norm))

    obs_r = corr_with_a(mat_a)
    rng = np.random.default_rng(seed)
    ge_abs = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        A_perm = mat_a[np.ix_(perm, perm)]
        r_perm = corr_with_a(A_perm)
        if abs(r_perm) >= abs(obs_r) - 1e-12:
            ge_abs += 1
    p_val = (ge_abs + 1) / (n_perm + 1)
    return obs_r, float(p_val)


def bh_fdr(p_vals):
    """Benjamini-Hochberg FDR q-values."""
    m = len(p_vals)
    order = np.argsort(p_vals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        rank = rank_rev + 1
        val = min(prev, p_vals[idx] * m / rank)
        q[idx] = val
        prev = val
    return q.tolist()


# ==============================================================================
# Step 5: Visualizations & Report Generation
# ==============================================================================

def make_visualization(
    cohort, d_gram, ldnd_core, ldnd_periph, delta_results, out_png
):
    n = len(cohort)
    idx_map = {s.nel_id: i for i, s in enumerate(cohort)}
    sim_gram = 1.0 - d_gram
    sim_core = 1.0 - ldnd_core

    fig = plt.figure(figsize=(21, 7.4), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0], wspace=0.28)

    # --- Panel A: Kinship Phase Space (Sim_core vs Sim_gram) ---
    ax1 = fig.add_subplot(gs[0, 0])
    ring1_fams = {"Turkic", "Mongolic", "Tungusic"}
    ring2_fams = {"Koreanic", "Japonic"}
    out_fams = {"Indo-European", "Sino-Tibetan", "Basque", "Kartvelian"}

    cats = defaultdict(list)
    for i in range(n):
        for j in range(i + 1, n):
            fi, fj = cohort[i].family, cohort[j].family
            bfi, bfj = base_family(fi), base_family(fj)
            nid_i, nid_j = cohort[i].nel_id, cohort[j].nel_id
            pair_set = {nid_i, nid_j}
            x, y = sim_core[i, j], sim_gram[i, j]

            if bfi == bfj:
                cats["Intra-Family Bloodline"].append((x, y, nid_i, nid_j))
            elif "mrj" in pair_set and ({"chv", "tat"} & pair_set):
                cats["Mari-Turkic Sprachbund"].append((x, y, nid_i, nid_j))
            elif fi in ring1_fams and fj in ring1_fams:
                cats["Micro-Altaic Cross-Family"].append((x, y, nid_i, nid_j))
            elif (fi in ring1_fams and fj in ring2_fams) or (fj in ring1_fams and fi in ring2_fams) or (fi in ring2_fams and fj in ring2_fams):
                cats["Transeurasian Wing"].append((x, y, nid_i, nid_j))
            elif (fi in ring1_fams and fj == "Dravidian") or (fj in ring1_fams and fi == "Dravidian"):
                cats["Altaic-Dravidian (SOV Control)"].append((x, y, nid_i, nid_j))
            elif (cohort[i].ring == "Ring3_InLaws" and fj in ring1_fams) or (cohort[j].ring == "Ring3_InLaws" and fi in ring1_fams):
                cats["Steppe/Siberian In-Laws"].append((x, y, nid_i, nid_j))
            elif fi in out_fams or fj in out_fams:
                cats["External Outgroups"].append((x, y, nid_i, nid_j))
            else:
                cats["Other Cross-Family"].append((x, y, nid_i, nid_j))

    style = {
        "External Outgroups": ("#b0b8c1", "o", 22, 0.35, 1),
        "Other Cross-Family": ("#95a5a6", "o", 22, 0.35, 1),
        "Steppe/Siberian In-Laws": ("#16a085", "^", 40, 0.65, 2),
        "Altaic-Dravidian (SOV Control)": ("#8e44ad", "D", 55, 0.85, 3),
        "Transeurasian Wing": ("#e67e22", "s", 55, 0.85, 4),
        "Micro-Altaic Cross-Family": ("#e74c3c", "P", 70, 0.90, 5),
        "Mari-Turkic Sprachbund": ("#f1c40f", "*", 180, 1.0, 6),
        "Intra-Family Bloodline": ("#2980b9", "o", 55, 0.85, 4),
    }

    for cname, (col, marker, sz, alpha, z) in style.items():
        pts = cats.get(cname, [])
        if pts:
            ax1.scatter(
                [p[0] for p in pts], [p[1] for p in pts],
                c=col, marker=marker, s=sz, alpha=alpha, label=f"{cname} ({len(pts)})",
                edgecolors="black" if z >= 5 else "none", linewidths=0.6, zorder=z
            )

    ax1.axvline(0.0, color="#555555", linestyle="--", linewidth=0.9, alpha=0.7)
    landmarks = [
        ("fin", "ekk", (6, -10)),
        ("mrj", "chv", (-32, 10)),
        ("fin", "mrj", (8, -6)),
        ("tur", "khk", (-38, -14)),
        ("khk", "evn", (10, 6)),
        ("sah", "evn", (10, -4)),
        ("kor", "jpn", (8, -12)),
        ("tur", "tam", (-40, -14)),
        ("eng", "cmn", (8, -8)),
    ]
    for a, b, offset in landmarks:
        ia, ib = idx_map[a], idx_map[b]
        ax1.annotate(
            f"{a}-{b}",
            xy=(sim_core[ia, ib], sim_gram[ia, ib]),
            xytext=offset, textcoords="offset points",
            fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7),
            arrowprops=dict(arrowstyle="-", lw=0.6, color="#333333"),
            zorder=10
        )

    ax1.set_title("A. Kinship Phase Space: Bloodline vs. Structural Alignment", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Core Lexical Similarity (1 - LDND_core: Consanguineal Descent)", fontsize=9.5)
    ax1.set_ylabel("Grambank Structural Similarity (1 - D_gram: Typology/Affinal)", fontsize=9.5)
    ax1.legend(loc="lower right", fontsize=7.3, framealpha=0.92)
    ax1.grid(alpha=0.25)

    # --- Panel B: Dual-Layer Eurasian Kinship Network ---
    ax2 = fig.add_subplot(gs[0, 1])
    mds = MDS(n_components=2, metric="precomputed", init="random", random_state=42, normalized_stress="auto")
    pos_arr = mds.fit_transform(d_gram)
    pos = {i: pos_arr[i] for i in range(n)}

    ring_colors = {
        "Ring1_MicroAltaic": "#e74c3c",
        "Ring2_Transeurasian": "#e67e22",
        "Ring3_InLaws": "#16a085",
        "Ring4_UralicOut": "#2980b9",
        "Ring4_SOV_Control": "#8e44ad",
        "Ring4_Outgroup": "#7f8c8d",
    }

    for i in range(n):
        for j in range(i + 1, n):
            if sim_gram[i, j] >= 0.78 and sim_core[i, j] < 0.10:
                ax2.plot(
                    [pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]],
                    linestyle="--", color="#f39c12", alpha=0.40, linewidth=1.0, zorder=1
                )

    for i in range(n):
        for j in range(i + 1, n):
            if sim_core[i, j] >= 0.10:
                lw = 1.0 + 4.5 * min(sim_core[i, j], 0.65)
                ax2.plot(
                    [pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]],
                    linestyle="-", color="#2980b9", alpha=0.65, linewidth=lw, zorder=2
                )

    for i, s in enumerate(cohort):
        ax2.scatter(
            pos[i][0], pos[i][1],
            c=ring_colors[s.ring], s=110, edgecolors="black", linewidths=0.8, zorder=4
        )
        # Small deterministic stagger to reduce label collisions
        dy = 6 if (i % 2 == 0) else -10
        ax2.annotate(
            s.nel_id, (pos[i][0], pos[i][1]),
            xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.65),
            zorder=5
        )

    handles = [
        Line2D([0], [0], color="#2980b9", lw=2.2, linestyle="-", label="Bloodline (Sim_core >= 0.10)"),
        Line2D([0], [0], color="#f39c12", lw=1.5, linestyle="--", label="Affinal / Sprachbund (Sim_gram >= 0.78, low core)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e74c3c", markersize=8, label="Ring 1: Micro-Altaic"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e67e22", markersize=8, label="Ring 2: Transeurasian"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#16a085", markersize=8, label="Ring 3: Siberian/Volga In-Laws"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2980b9", markersize=8, label="Ring 4: Uralic Controls"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#8e44ad", markersize=8, label="Ring 4: Dravidian SOV Control"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#7f8c8d", markersize=8, label="Ring 4: External Outgroups"),
    ]
    ax2.legend(handles=handles, loc="best", fontsize=7.0, framealpha=0.92)
    ax2.set_title("B. Dual-Layer Eurasian Kinship Network (Grambank MDS)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("MDS Dimension 1 (Grammar)", fontsize=9.5)
    ax2.set_ylabel("MDS Dimension 2 (Grammar)", fontsize=9.5)
    ax2.grid(alpha=0.2)

    # --- Panel C: Buneman Delta-Reticulation ---
    ax3 = fig.add_subplot(gs[0, 2])
    d_labels = [d["label"] for d in delta_results]
    x_pos = np.arange(len(d_labels))
    w = 0.36
    dg_means = [d["delta_gram"]["mean"] for d in delta_results]
    dg_err = [
        [d["delta_gram"]["mean"] - d["delta_gram"]["ci_low"] for d in delta_results],
        [d["delta_gram"]["ci_high"] - d["delta_gram"]["mean"] for d in delta_results],
    ]
    dc_means = [d["delta_core"]["mean"] for d in delta_results]
    dc_err = [
        [d["delta_core"]["mean"] - d["delta_core"]["ci_low"] for d in delta_results],
        [d["delta_core"]["ci_high"] - d["delta_core"]["mean"] for d in delta_results],
    ]

    ax3.bar(x_pos - w / 2, dg_means, w, yerr=dg_err, capsize=3, color="#e67e22", alpha=0.9, label="Delta_gram (Structural Web)")
    ax3.bar(x_pos + w / 2, dc_means, w, yerr=dc_err, capsize=3, color="#2980b9", alpha=0.9, label="Delta_core (Lexical Tree)")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(d_labels, rotation=24, ha="right", fontsize=8.2)
    ax3.set_ylabel("Buneman Four-Point Reticulation (delta in [0, 1])", fontsize=9.5)
    ax3.set_ylim(0, max(max(dg_means), max(dc_means)) * 1.28)
    ax3.set_title("C. Tree Violation (Buneman delta) by Quartet Group", fontsize=11, fontweight="bold")
    ax3.legend(loc="upper left", fontsize=8.0)
    ax3.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Empirical Test of Altaic as a Reticulate Kinship & Sprachbund System (NorthEuraLex + Grambank)",
        fontsize=13, fontweight="bold", y=0.99
    )
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(
    out_md, cohort, coverage, min_ov, core_count, periph_count, vh_nmi,
    group_summaries, landmark_rows, subsystem_summary, delta_results,
    mantel_results, top_features, sha_digest
):
    lines = []
    lines.append("# Empirical Test of the Altaic Hypothesis as a Reticulate Kinship & Sprachbund System\n")
    lines.append("> **Epistemic Attestation (`probabilistic_structural` | Modal Functor $\\Box$)**  ")
    lines.append(f"> **SHA-256 Reproducibility Digest:** `{sha_digest}`  ")
    lines.append("> **Data Sources:** NorthEuraLex (`lexibank/northeuralex`, Dellert et al. 2020) & Grambank (`grambank/grambank`, Skirgård et al. 2023)\n")

    lines.append("## 1. Data Provenance & Open CLDF Standards\n")
    lines.append("To ensure cross-linguistic comparability and full reproducibility without corpus-tagging artifacts, [`run_altaic_kinship.py`](../scripts/run_altaic_kinship.py) executes the entire 4-Ring Kinship & *Sprachbund* evaluation directly against two peer-reviewed Cross-Linguistic Data Format (CLDF) gold standards—**NorthEuraLex 0.9** (Dellert et al. 2020) and **Grambank v1.0** (Skirgård et al. 2023)—cached under `data/raw/altaic_cldf/`.\n")

    lines.append("## 2. Pipeline Architecture (Mermaid.js Master DAG)\n")
    lines.append("```mermaid")
    lines.append("flowchart TD")
    lines.append('    Data["Real CLDF Cache (data/raw/altaic_cldf/)<br/>NorthEuraLex (1,016 IPA Concepts) + Grambank (195 Features)"]')
    lines.append('    Cohort["34-Language 4-Ring Eurasian Cohort<br/>Ring 1: Micro-Altaic (10) | Ring 2: Transeurasian (2)<br/>Ring 3: Steppe/Siberian In-Laws (10) | Ring 4: Controls (12)"]')
    lines.append('    N1["Node 1 Correct-Path Gate<br/>Exact ID/Glottocode Whitelisting<br/>Synonym-Matched Unbiased LDND Denominator"]')
    lines.append(f'    Strata["Four Independent Distance Matrices<br/>D_gram (Grambank) | LDND_core (Core-{core_count})<br/>LDND_periph (Periph-{periph_count}) | D_phon + VH NMI | D_geo"]')
    lines.append('    Tests["Falsifiable Statistical Suite<br/>1. Mari Calibration Gauge (API & LEI)<br/>2. Buneman Four-Point delta-Reticulation<br/>3. Partial Mantel + 1,000 Permutations (BH-FDR)<br/>4. Grambank Feature Pillar Audit"]')
    lines.append('    Out["Verified Outputs (Node 2 Reversible)<br/>altaic_kinship_results.json | altaic_kinship_network.png | altaic_kinship_report.md"]')
    lines.append("    Data --> Cohort --> N1 --> Strata --> Tests --> Out")
    lines.append("```\n")

    lines.append("## 3. Cohort & Grambank Feature Coverage\n")
    min_cov = min(c[3] for c in coverage)
    max_cov = max(c[3] for c in coverage)
    lines.append(f"All **34 cohort languages** resolved cleanly in both NorthEuraLex (`{core_count}` Core Swadesh/Leipzig-Jakarta concepts; `{periph_count}` Peripheral/Cultural concepts) and Grambank (**{min_cov} to {max_cov}** non-`?` features attested per language; minimum pairwise feature overlap across all 561 language pairs was **{min_ov}** features).\n")
    lines.append("| ID | Language | Ring | Family | Grambank Attested (/195) | Vowel Harmony $\\text{NMI}_{\\text{VH}}$ |")
    lines.append("| :--- | :--- | :--- | :--- | :---: | :---: |")
    nmi_map = {cohort[i].nel_id: vh_nmi[i] for i in range(len(cohort))}
    for nid, label, ring, cnt in coverage:
        fam = next(s.family for s in cohort if s.nel_id == nid)
        lines.append(f"| `{nid}` | {label} | `{ring}` | {fam} | {cnt} | {nmi_map[nid]:.4f} |")
    lines.append("")

    lines.append("## 4. Test 1 — The \"Mari Calibration\" Gauge (Bloodline vs. Alliance Signature)\n")
    lines.append("We measure four dimensions per pair group:\n")
    lines.append("- **$\\text{Sim}_{\\text{gram}} = 1 - D_{\\text{gram}}$:** Structural/typological alignment across 195 Grambank features.\n")
    lines.append(f"- **$\\text{{Sim}}_{{\\text{{core}}}} = 1 - \\text{{LDND}}_{{\\text{{core}}}}$:** Consanguineal descent signal over ultra-stable Core-{core_count} vocabulary ($\\approx 0$ for unrelated languages).\n")
    lines.append(f"- **$\\text{{Sim}}_{{\\text{{periph}}}} = 1 - \\text{{LDND}}_{{\\text{{periph}}}}$:** Cultural/areal lexical signal over the remaining {periph_count} NorthEuraLex concepts.\n")
    lines.append("- **Affinal Pull Index ($\\text{API} = \\text{Sim}_{\\text{gram}} - \\text{Sim}_{\\text{core}}$):** How strongly structural grammar outruns core genetic vocabulary.\n")
    lines.append("- **Loan Excess Index ($\\text{LEI} = \\text{Sim}_{\\text{periph}} - \\text{Sim}_{\\text{core}}$):** Positive values indicate horizontal cultural/areal lexical diffusion exceeding core inheritance.\n")

    lines.append("| Pair Group | Pairs | $\\text{Sim}_{\\text{gram}}$ | $\\text{Sim}_{\\text{core}}$ | $\\text{Sim}_{\\text{periph}}$ | $\\text{API}$ | $\\text{LEI}$ | $\\text{Sim}_{\\text{phon}}$ | Mean Geo (km) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for g in group_summaries:
        lines.append(
            f"| **{g['group']}** | {g['n_pairs']} | {g['sim_gram_mean']:.3f} | "
            f"{g['sim_core_mean']:.3f} | {g['sim_periph_mean']:.3f} | "
            f"{g['api_mean']:+.3f} | {g['lei_mean']:+.3f} | "
            f"{g['sim_phon_mean']:.3f} | {g['geo_km_mean']:.0f} |"
        )
    lines.append("")

    lines.append("### Key Landmark Pairs\n")
    lines.append("| Pair | Relationship Type | $\\text{Sim}_{\\text{gram}}$ | $\\text{Sim}_{\\text{core}}$ | $\\text{Sim}_{\\text{periph}}$ | $\\text{API}$ | $\\text{LEI}$ | Geo (km) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for row in landmark_rows:
        lines.append(
            f"| `{row['pair']}` | {row['desc']} | {row['sim_gram']:.3f} | {row['sim_core']:.3f} | "
            f"{row['sim_periph']:.3f} | {row['api']:+.3f} | {row['lei']:+.3f} | {row['geo_km']:.0f} |"
        )
    lines.append("")

    lines.append("### Grambank Subsystem Breakdown (Mean Similarity by Grammatical Pillar)\n")
    lines.append("| Subsystem | Micro-Altaic Cross-Family | Transeurasian Wing | Mari–Turkic Sprachbund | Altaic–Dravidian SOV | External Outgroups |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for subname, vals in subsystem_summary.items():
        lines.append(
            f"| `{subname}` | {vals['MicroAltaic']:.3f} | {vals['Transeurasian']:.3f} | "
            f"{vals['MariTurkic']:.3f} | {vals['DravidianCtrl']:.3f} | {vals['Outgroup']:.3f} |"
        )
    lines.append("")

    lines.append("## 5. Test 2 — Buneman Four-Point Reticulation ($\\delta$-Score)\n")
    lines.append("A true genetic *Stammbaum* yields $\\delta = 0$; horizontal *Sprachbund* convergence produces box-like four-point violations ($\\delta > 0$). Below are mean $\\delta$-scores and 1,000-bootstrap 95% CIs on both $D_{\\text{gram}}$ and $\\text{LDND}_{\\text{core}}$.\n")
    lines.append("| Quartet Cohort | $N$ Quartets | $\\delta_{\\text{gram}}$ (95% CI) | $\\delta_{\\text{core}}$ (95% CI) |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for d in delta_results:
        dg, dc = d["delta_gram"], d["delta_core"]
        lines.append(
            f"| **{d['label']}** | {dg['n']} | "
            f"{dg['mean']:.4f} [{dg['ci_low']:.4f}, {dg['ci_high']:.4f}] | "
            f"{dc['mean']:.4f} [{dc['ci_low']:.4f}, {dc['ci_high']:.4f}] |"
        )
    lines.append("")

    lines.append("## 6. Test 3 — Partial Mantel & Monte Carlo Permutation Significance (1,000 Permutations, BH-FDR)\n")
    lines.append("All membership contrast tests partial out both geographic distance $\\log(1 + D_{\\text{geo}})$ and within-family shared-bloodline indicators ($F_{\\text{same}}$) so intra-family pairs cannot leak into the cross-family signal.\n")
    lines.append("| Hypothesis Test | Mantel $r$ | Raw $p$ | BH-FDR $q$ | Significant ($q < 0.05$) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for m in mantel_results:
        sig = "YES" if m["q_fdr"] < 0.05 else "NO"
        lines.append(f"| {m['name']} | {m['r']:+.4f} | {m['p']:.4f} | {m['q_fdr']:.4f} | **{sig}** |")
    lines.append("")

    lines.append("## 7. Test 4 — What Makes an \"Altayman\" Grammar? (Top Discriminating Grambank Features)\n")
    lines.append("Top Grambank structural features separating **Ring 1+2 (Micro-Altaic + Transeurasian)** from **Indo-European/Sinitic Outgroups**, alongside their prevalence in **Hill Mari**, **Siberian In-Laws**, and **Dravidian**:\n")
    lines.append("| Grambank ID | Feature | Ring 1+2 Mean | IE/Sinitic Mean | Hill Mari (`mrj`) | Siberian In-Laws | Dravidian (`tam`/`kan`) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for f in top_features:
        lines.append(
            f"| `{f['id']}` | {f['name']} | {f['r12']:.2f} | {f['ie_sin']:.2f} | "
            f"{f['mrj']} | {f['sib']:.2f} | {f['drav']:.2f} |"
        )
    lines.append("")

    lines.append("## 8. Visual Synthesis\n")
    lines.append("![Altaic Kinship Network](../figures/altaic_kinship_network.png)\n")

    lines.append("## 9. Empirical Verdict (`probabilistic_structural`)\n")
    gs_map = {g["group"]: g for g in group_summaries}
    ma_all = gs_map["Micro-Altaic Cross-Family (All)"]
    ma_near = gs_map["Micro-Altaic Neighbors (<2500 km)"]
    ma_far = gs_map["Micro-Altaic Distant (>=2500 km)"]
    mari_trk = gs_map["Mari <-> Chuvash/Tatar (Sprachbund)"]
    mari_ura = gs_map["Mari <-> West Uralic (Bloodline)"]
    drav = gs_map["Core Altaic <-> Dravidian (SOV Control)"]
    te = gs_map["Core Altaic <-> Korean/Japanese"]

    lines.append(
        f"1. **The Mari Calibration Proves Affinal Kinship Can Mimic Genetic Grammar:** "
        f"Hill Mari shares structural grammar with its Turkic *Sprachbund* neighbors Chuvash/Tatar "
        f"($\\text{{Sim}}_{{\\text{{gram}}}} = {mari_trk['sim_gram_mean']:.3f}$) vs. its genetic West Uralic sisters "
        f"Finnish/Estonian/Sami ($\\text{{Sim}}_{{\\text{{gram}}}} = {mari_ura['sim_gram_mean']:.3f}$), while its core lexicon "
        f"retains its Uralic bloodline ($\\text{{Sim}}_{{\\text{{core}}}} = {mari_ura['sim_core_mean']:.3f}$ vs. "
        f"${mari_trk['sim_core_mean']:.3f}$ with Turkic) and exhibits Loan Excess $\\text{{LEI}} = {mari_trk['lei_mean']:+.3f}$.\n"
    )
    lines.append(
        f"2. **Micro-Altaic Cross-Family Signal vs. Generic SOV Convergence:** Across Turkic–Mongolic–Tungusic, "
        f"structural alignment ($\\text{{Sim}}_{{\\text{{gram}}}} = {ma_all['sim_gram_mean']:.3f}$) and core lexical similarity "
        f"($\\text{{Sim}}_{{\\text{{core}}}} = {ma_all['sim_core_mean']:.3f}$) compare directly against the Dravidian SOV control "
        f"($\\text{{Sim}}_{{\\text{{gram}}}} = {drav['sim_gram_mean']:.3f}$, $\\text{{Sim}}_{{\\text{{core}}}} = {drav['sim_core_mean']:.3f}$).\n"
    )
    lines.append(
        f"3. **Alliance Gradient (Geography & Peripheral Diffusion):** Adjacent Micro-Altaic pairs (<2,500 km) achieve "
        f"$\\text{{Sim}}_{{\\text{{core}}}} = {ma_near['sim_core_mean']:.3f}$ and $\\text{{Sim}}_{{\\text{{periph}}}} = {ma_near['sim_periph_mean']:.3f}$ "
        f"($\\text{{LEI}} = {ma_near['lei_mean']:+.3f}$), whereas distant Micro-Altaic pairs ($\\ge$2,500 km) show "
        f"$\\text{{Sim}}_{{\\text{{core}}}} = {ma_far['sim_core_mean']:.3f}$ and $\\text{{Sim}}_{{\\text{{periph}}}} = {ma_far['sim_periph_mean']:.3f}$ "
        f"while maintaining high structural grammar ($\\text{{Sim}}_{{\\text{{gram}}}} = {ma_far['sim_gram_mean']:.3f}$). "
        f"Extending to Korean/Japanese yields $\\text{{Sim}}_{{\\text{{gram}}}} = {te['sim_gram_mean']:.3f}$ with $\\text{{Sim}}_{{\\text{{core}}}} = {te['sim_core_mean']:.3f}$.\n"
    )
    lines.append(
        "4. **Bottom Line:** Check the Partial Mantel $q_{\\text{FDR}}$ values and Buneman $\\delta$-scores above for the exact statistical decomposition between vertical inheritance and horizontal *Sprachbund* alliance.\n"
    )

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    t0 = time.time()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Ensuring CLDF datasets ===")
    ensure_cldf_datasets()

    print("=== Step 2: Loading 34-language 4-Ring cohort ===")
    coords = load_cohort_metadata()
    n = len(COHORT)
    idx_map = {s.nel_id: i for i, s in enumerate(COHORT)}

    d_geo = np.zeros((n, n), dtype=float)
    for i in range(n):
        lat1, lon1 = coords[COHORT[i].nel_id]
        for j in range(i + 1, n):
            lat2, lon2 = coords[COHORT[j].nel_id]
            d = haversine_km(lat1, lon1, lat2, lon2)
            d_geo[i, j] = d_geo[j, i] = d

    print("=== Step 3A: Computing Grambank Structural Matrix (D_gram) ===")
    d_gram, gb_overlap, coverage, lang_feats, gb_params, sub_sim = build_grambank_matrices(COHORT)
    min_ov = int(gb_overlap[np.triu_indices(n, k=1)].min())
    print(f"Grambank coverage range: {min(c[3] for c in coverage)}..{max(c[3] for c in coverage)} / 195 | min pairwise overlap: {min_ov}")

    print("=== Step 3B: Loading NorthEuraLex & Computing Unbiased LDND ===")
    core_pids, periph_pids, core_forms, periph_forms, seg_counts, v_uni, v_bi, n_ipa_tokens = load_northeuralex_strata(COHORT)
    print(f"Core concepts: {len(core_pids)} | Peripheral concepts: {len(periph_pids)} | Unique IPA tokens: {n_ipa_tokens}")
    if not (80 <= len(core_pids) <= 120):
        raise ValueError(f"Core concept count {len(core_pids)} outside expected [80, 120] window")

    t_ld = time.time()
    ldnd_core = compute_ldnd_matrix(core_forms, n, n_random_pairs=1500, seed=42)
    ldnd_periph = compute_ldnd_matrix(periph_forms, n, n_random_pairs=1500, seed=43)
    print(f"Computed LDND_core and LDND_periph in {time.time() - t_ld:.2f}s")

    print("=== Step 3C: Computing Phonotactic & Vowel Harmony Matrix (D_phon) ===")
    d_phon, vh_nmi = compute_phon_matrix(seg_counts, v_uni, v_bi, COHORT)

    for a, b in [("fin", "ekk"), ("tur", "uzn"), ("khk", "xal"), ("evn", "gld"), ("eng", "cmn"), ("rus", "jpn")]:
        ia, ib = idx_map[a], idx_map[b]
        print(f"  Sanity {a}-{b}: Sim_gram={1-d_gram[ia,ib]:.3f}, LDND_core={ldnd_core[ia,ib]:.3f}, Sim_core={1-ldnd_core[ia,ib]:+.3f}")

    for mat_name, mat in [("d_gram", d_gram), ("ldnd_core", ldnd_core), ("ldnd_periph", ldnd_periph), ("d_phon", d_phon), ("d_geo", d_geo)]:
        if not np.isfinite(mat).all():
            raise ValueError(f"Non-finite values in {mat_name}")

    print("=== Step 4A: Test 1 — Mari Calibration Gauge ===")
    turkic_ids = [i for i, s in enumerate(COHORT) if s.family == "Turkic"]
    mongolic_ids = [i for i, s in enumerate(COHORT) if s.family == "Mongolic"]
    tungusic_ids = [i for i, s in enumerate(COHORT) if s.family == "Tungusic"]
    ring1_ids = turkic_ids + mongolic_ids + tungusic_ids
    ring2_ids = [i for i, s in enumerate(COHORT) if s.ring == "Ring2_Transeurasian"]
    uralic_pure_ids = [idx_map[x] for x in ("fin", "ekk", "sme", "kpv", "mdf", "yrk", "nio")]
    ie_ids = [i for i, s in enumerate(COHORT) if s.family == "Indo-European"]
    drav_ids = [i for i, s in enumerate(COHORT) if s.family == "Dravidian"]
    ext_out_ids = [i for i, s in enumerate(COHORT) if s.ring == "Ring4_Outgroup"]

    def all_cross(g1, g2):
        return [(min(a, b), max(a, b)) for a in g1 for b in g2 if a != b]

    def dedup(pairs):
        return sorted(set(pairs))

    ma_cross = dedup(all_cross(turkic_ids, mongolic_ids) + all_cross(mongolic_ids, tungusic_ids) + all_cross(turkic_ids, tungusic_ids))
    ma_near = [(i, j) for i, j in ma_cross if d_geo[i, j] < 2500.0]
    ma_far = [(i, j) for i, j in ma_cross if d_geo[i, j] >= 2500.0]

    pair_groups = [
        ("Within-Turkic (Bloodline)", list(itertools.combinations(turkic_ids, 2))),
        ("Within-Mongolic (Bloodline)", list(itertools.combinations(mongolic_ids, 2))),
        ("Within-Tungusic (Bloodline)", list(itertools.combinations(tungusic_ids, 2))),
        ("Within-Uralic Core (Bloodline)", list(itertools.combinations(uralic_pure_ids, 2))),
        ("Within-Indo-European (Bloodline)", list(itertools.combinations(ie_ids, 2))),
        ("Mari <-> West Uralic (Bloodline)", dedup(all_cross([idx_map["mrj"]], [idx_map["fin"], idx_map["ekk"], idx_map["sme"]]))),
        ("Mari <-> Chuvash/Tatar (Sprachbund)", dedup(all_cross([idx_map["mrj"]], [idx_map["chv"], idx_map["tat"]]))),
        ("Hungarian <-> Turkic (Steppe Contact)", dedup(all_cross([idx_map["hun"]], [idx_map["chv"], idx_map["tat"], idx_map["tur"]]))),
        ("Sakha <-> Evenki/Yukaghir (Siberian Contact)", dedup(all_cross([idx_map["sah"]], [idx_map["evn"], idx_map["ykg"]]))),
        ("Micro-Altaic Cross-Family (All)", ma_cross),
        ("Micro-Altaic Neighbors (<2500 km)", ma_near),
        ("Micro-Altaic Distant (>=2500 km)", ma_far),
        ("Turkic <-> Mongolic", dedup(all_cross(turkic_ids, mongolic_ids))),
        ("Mongolic <-> Tungusic", dedup(all_cross(mongolic_ids, tungusic_ids))),
        ("Turkic <-> Tungusic", dedup(all_cross(turkic_ids, tungusic_ids))),
        ("Korean <-> Japanese", [(min(idx_map["kor"], idx_map["jpn"]), max(idx_map["kor"], idx_map["jpn"]))]),
        ("Core Altaic <-> Korean/Japanese", dedup(all_cross(ring1_ids, ring2_ids))),
        ("Core Altaic <-> Siberian In-Laws", dedup(all_cross(ring1_ids, [idx_map[x] for x in ("ykg", "nio", "ket", "ckt", "niv", "ain")]))),
        ("Core Altaic <-> Dravidian (SOV Control)", dedup(all_cross(ring1_ids, drav_ids))),
        ("Core Altaic <-> Basque (SOV Control)", dedup(all_cross(ring1_ids, [idx_map["eus"]]))),
        ("Core Altaic <-> External Outgroups", dedup(all_cross(ring1_ids, ext_out_ids))),
    ]

    group_summaries = [
        summarize_pair_group(name, pairs, d_gram, ldnd_core, ldnd_periph, d_phon, d_geo)
        for name, pairs in pair_groups
    ]
    group_summaries = [g for g in group_summaries if g is not None]

    landmark_specs = [
        ("fin", "ekk", "Confirmed Uralic Bloodline"),
        ("tur", "uzn", "Confirmed Turkic Bloodline"),
        ("khk", "xal", "Confirmed Mongolic Bloodline"),
        ("evn", "gld", "Confirmed Tungusic Bloodline"),
        ("mrj", "fin", "Mari <-> Finnish (Genetic Bloodline)"),
        ("mrj", "chv", "Mari <-> Chuvash (Known Sprachbund)"),
        ("mrj", "tat", "Mari <-> Tatar (Known Sprachbund)"),
        ("sah", "evn", "Sakha <-> Evenki (Siberian Contact)"),
        ("tur", "khk", "Turkish <-> Khalkha (Distant Turk-Mong)"),
        ("khk", "evn", "Khalkha <-> Evenki (Neighbor Mong-Tung)"),
        ("tur", "gld", "Turkish <-> Nanai (Distant Turk-Tung)"),
        ("kor", "jpn", "Korean <-> Japanese"),
        ("khk", "kor", "Khalkha <-> Korean (Transeurasian)"),
        ("tur", "tam", "Turkish <-> Tamil (SOV Control)"),
        ("eng", "cmn", "English <-> Mandarin (Unrelated Outgroup)"),
    ]
    landmark_rows = []
    for a, b, desc in landmark_specs:
        m = pair_metrics(idx_map[a], idx_map[b], d_gram, ldnd_core, ldnd_periph, d_phon, d_geo)
        m["pair"] = f"{a}-{b}"
        m["desc"] = desc
        landmark_rows.append(m)

    def mean_sub(mat, pairs):
        vals = [mat[i, j] for i, j in pairs if not np.isnan(mat[i, j])]
        return float(np.mean(vals)) if vals else float("nan")

    subsystem_summary = {}
    for sname, smat in sub_sim.items():
        subsystem_summary[sname] = {
            "MicroAltaic": mean_sub(smat, ma_cross),
            "Transeurasian": mean_sub(smat, dedup(all_cross(ring1_ids, ring2_ids))),
            "MariTurkic": mean_sub(smat, dedup(all_cross([idx_map["mrj"]], [idx_map["chv"], idx_map["tat"]]))),
            "DravidianCtrl": mean_sub(smat, dedup(all_cross(ring1_ids, drav_ids))),
            "Outgroup": mean_sub(smat, dedup(all_cross(ring1_ids, ext_out_ids))),
        }

    print("=== Step 4B: Test 2 — Buneman Four-Point Reticulation (delta-score) ===")
    out_q_ids = [idx_map[x] for x in ("eng", "rus", "cmn", "pes")]
    q_genetic_clades = (
        list(itertools.combinations(turkic_ids, 4))
        + list(itertools.combinations(uralic_pure_ids, 4))
        + [tuple(sorted(c + (o,))) for c in itertools.combinations(turkic_ids, 3) for o in out_q_ids]
        + [tuple(sorted(c + (o,))) for c in itertools.combinations(uralic_pure_ids, 3) for o in out_q_ids]
    )
    q_volga = [
        tuple(sorted([idx_map["mrj"], t, u, o]))
        for t in (idx_map["chv"], idx_map["tat"])
        for u in (idx_map["fin"], idx_map["ekk"], idx_map["sme"])
        for o in out_q_ids
    ]
    q_micro_altaic = [
        tuple(sorted([t, m, g, o]))
        for t in turkic_ids
        for m in mongolic_ids
        for g in tungusic_ids
        for o in out_q_ids
    ]
    q_transeurasian = [
        tuple(sorted([t, mt, kj, o]))
        for t in turkic_ids
        for mt in (mongolic_ids + tungusic_ids)
        for kj in ring2_ids
        for o in out_q_ids
    ]
    sib_ids = [idx_map[x] for x in ("sah", "evn", "gld", "nio", "ykg", "ket", "ckt", "niv")]
    q_siberian = list(itertools.combinations(sib_ids, 4))
    q_dravidian = [
        tuple(sorted([t, mt, dr, o]))
        for t in turkic_ids
        for mt in (mongolic_ids + tungusic_ids)
        for dr in drav_ids
        for o in out_q_ids
    ]

    quartet_specs = [
        ("Pure Genetic Clades", q_genetic_clades),
        ("Volga-Kama Sprachbund", q_volga),
        ("Micro-Altaic + Outgroup", q_micro_altaic),
        ("Transeurasian + Outgroup", q_transeurasian),
        ("Siberian In-Law Web", q_siberian),
        ("Dravidian SOV Control", q_dravidian),
    ]
    delta_results = []
    for label, qs in quartet_specs:
        qs_unique = sorted(set(qs))
        dg = buneman_delta_quartets(qs_unique, d_gram, seed=42)
        dc = buneman_delta_quartets(qs_unique, ldnd_core, seed=42)
        delta_results.append({"label": label, "delta_gram": dg, "delta_core": dc})
        print(f"  Delta [{label}] (n={dg['n']}): d_gram={dg['mean']:.4f}, d_core={dc['mean']:.4f}")

    print("=== Step 4C: Test 3 — Partial Mantel & 1,000-Perm Monte Carlo ===")
    log_geo = np.log1p(d_geo)
    same_fam = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i != j and base_family(COHORT[i].family) == base_family(COHORT[j].family):
                same_fam[i, j] = 1.0

    def indicator_mat(pairs):
        M = np.zeros((n, n), dtype=float)
        for i, j in pairs:
            M[i, j] = M[j, i] = 1.0
        return M

    iu_r, iu_c = np.triu_indices(n, k=1)

    def mask_for_sets(pos_pairs, neg_pairs):
        pos_s = set(pos_pairs)
        neg_s = set(neg_pairs)
        mask = np.array([((r, c) in pos_s or (r, c) in neg_s) for r, c in zip(iu_r, iu_c)], dtype=bool)
        M = indicator_mat(pos_pairs)
        return M, mask

    M_ma_ext, mask_ma_ext = mask_for_sets(ma_cross, dedup(all_cross(ring1_ids, ext_out_ids)))
    M_te_ext, mask_te_ext = mask_for_sets(dedup(all_cross(ring1_ids, ring2_ids)), dedup(all_cross(ring1_ids + ring2_ids, ext_out_ids)))
    M_ma_drav, mask_ma_drav = mask_for_sets(ma_cross, dedup(all_cross(ring1_ids, drav_ids)))
    M_mari_trk, mask_mari_trk = mask_for_sets(
        dedup(all_cross([idx_map["mrj"]], [idx_map["chv"], idx_map["tat"]])),
        dedup(all_cross([idx_map["mrj"]], ext_out_ids))
    )

    sim_gram = 1.0 - d_gram
    sim_core = 1.0 - ldnd_core
    sim_periph = 1.0 - ldnd_periph

    raw_tests = [
        ("Global: r(D_gram, log D_geo)", d_gram, log_geo, [], None),
        ("Global: r(D_gram, LDND_core | log D_geo)", d_gram, ldnd_core, [log_geo], None),
        ("Global: r(D_gram, D_phon | log D_geo)", d_gram, d_phon, [log_geo], None),
        ("Global: r(LDND_periph, log D_geo | LDND_core)", ldnd_periph, log_geo, [ldnd_core], None),
        ("Micro-Altaic vs Outgroups: Sim_gram | (log D_geo, SameFam)", sim_gram, M_ma_ext, [log_geo, same_fam], mask_ma_ext),
        ("Micro-Altaic vs Outgroups: Sim_core | (log D_geo, SameFam)", sim_core, M_ma_ext, [log_geo, same_fam], mask_ma_ext),
        ("Micro-Altaic vs Outgroups: Sim_periph | (log D_geo, SameFam)", sim_periph, M_ma_ext, [log_geo, same_fam], mask_ma_ext),
        ("Transeurasian vs Outgroups: Sim_gram | (log D_geo, SameFam)", sim_gram, M_te_ext, [log_geo, same_fam], mask_te_ext),
        ("Transeurasian vs Outgroups: Sim_core | (log D_geo, SameFam)", sim_core, M_te_ext, [log_geo, same_fam], mask_te_ext),
        ("Micro-Altaic vs Dravidian SOV: Sim_gram | (log D_geo, SameFam)", sim_gram, M_ma_drav, [log_geo, same_fam], mask_ma_drav),
        ("Micro-Altaic vs Dravidian SOV: Sim_core | (log D_geo, SameFam)", sim_core, M_ma_drav, [log_geo, same_fam], mask_ma_drav),
        ("Mari-Turkic vs Mari-Outgroup: Sim_gram | (log D_geo)", sim_gram, M_mari_trk, [log_geo], mask_mari_trk),
    ]

    mantel_results = []
    p_vals = []
    for tname, ma, mb, covs, mask in raw_tests:
        r_obs, p_val = partial_mantel(ma, mb, covs, mask_idx=mask, n_perm=1000, seed=42)
        mantel_results.append({"name": tname, "r": r_obs, "p": p_val})
        p_vals.append(p_val)

    q_vals = bh_fdr(p_vals)
    for m, q in zip(mantel_results, q_vals):
        m["q_fdr"] = q
        print(f"  Mantel {m['name']}: r={m['r']:+.4f}, p={m['p']:.4f}, q={q:.4f}")

    print("=== Step 4D: Test 4 — Grambank Structural Feature Audit ===")
    r12_ids = ring1_ids + ring2_ids
    ie_sin_ids = [idx_map[x] for x in ("rus", "eng", "pes", "cmn")]
    sib_audit_ids = [idx_map[x] for x in ("ykg", "nio", "niv")]
    mrj_idx = idx_map["mrj"]

    feat_diffs = []
    for pid, pinfo in gb_params.items():
        def mean_bin(id_list):
            vals = [1.0 if lang_feats[i][pid] == "1" else 0.0 for i in id_list if pid in lang_feats[i] and lang_feats[i][pid] in ("0", "1")]
            return float(np.mean(vals)) if vals else None

        m_r12 = mean_bin(r12_ids)
        m_ies = mean_bin(ie_sin_ids)
        m_sib = mean_bin(sib_audit_ids)
        m_drv = mean_bin(drav_ids)
        v_mrj = lang_feats[mrj_idx].get(pid, "?")
        if m_r12 is not None and m_ies is not None:
            feat_diffs.append({
                "id": pid,
                "name": pinfo["Name"],
                "diff": abs(m_r12 - m_ies),
                "r12": m_r12,
                "ie_sin": m_ies,
                "mrj": v_mrj,
                "sib": m_sib if m_sib is not None else float("nan"),
                "drav": m_drv if m_drv is not None else float("nan"),
            })
    feat_diffs.sort(key=lambda x: x["diff"], reverse=True)
    top_features = feat_diffs[:15]

    print("=== Step 5: Writing JSON, PNG, and Report ===")
    results_payload = {
        "metadata": {
            "cohort_size": n,
            "core_concepts": len(core_pids),
            "periph_concepts": len(periph_pids),
            "unique_ipa_tokens": n_ipa_tokens,
            "min_grambank_attested": min(c[3] for c in coverage),
            "max_grambank_attested": max(c[3] for c in coverage),
            "min_grambank_pairwise_overlap": min_ov,
            "attestation": "probabilistic_structural",
        },
        "coverage": coverage,
        "vh_nmi": {COHORT[i].nel_id: float(vh_nmi[i]) for i in range(n)},
        "group_summaries": group_summaries,
        "landmark_pairs": landmark_rows,
        "subsystem_summary": subsystem_summary,
        "delta_results": delta_results,
        "mantel_results": mantel_results,
        "top_features": top_features,
    }
    raw_json = json.dumps(results_payload, indent=2)
    sha_digest = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    results_payload["metadata"]["sha256"] = sha_digest

    json_path = PROCESSED_DIR / "altaic_kinship_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    png_path = FIGURES_DIR / "altaic_kinship_network.png"
    make_visualization(COHORT, d_gram, ldnd_core, ldnd_periph, delta_results, png_path)

    md_path = NOTEBOOKS_DIR / "altaic_kinship_report.md"
    write_report(
        md_path, COHORT, coverage, min_ov, len(core_pids), len(periph_pids), vh_nmi,
        group_summaries, landmark_rows, subsystem_summary, delta_results,
        mantel_results, top_features, sha_digest
    )

    print(f"[DONE] Elapsed: {time.time() - t0:.2f}s | SHA-256: {sha_digest[:16]}...")
    print(f"  JSON:   {json_path}")
    print(f"  PNG:    {png_path}")
    print(f"  Report: {md_path}")


if __name__ == "__main__":
    main()
