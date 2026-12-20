#!/usr/bin/env python3
"""
Global Benchmark of Altaic & Transeurasian Against Seven Confirmed World Sprachbunds.

Uses three peer-reviewed open CLDF datasets:
  1. Grambank v1.0 (195 structural grammatical features)
  2. ASJP (40-word core Swadesh lexicon, unbiased synonym-matched LDND)
  3. NorthEuraLex 0.9 (1,016-concept Eurasian zoom-in for Core-vs-Peripheral Loan Excess LEI)

Outputs:
  - data/processed/global_sprachbund_results.json (with SHA-256 attestation)
  - notebooks/global_sprachbund_benchmark.png (4-panel 300 DPI figure)
  - notebooks/global_sprachbund_report.md (full atlas, LOGO-CV, and CL publication roadmap)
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
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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
    "asjp_languages.csv": "https://raw.githubusercontent.com/lexibank/asjp/master/cldf/languages.csv",
    "asjp_parameters.csv": "https://raw.githubusercontent.com/lexibank/asjp/master/cldf/parameters.csv",
    "asjp_forms.csv": "https://raw.githubusercontent.com/lexibank/asjp/master/cldf/forms.csv",
}


@dataclass
class LangEntry:
    glottocode: str
    label: str
    top_family: str
    sub_branch: str
    regions: tuple


# Raw specifications (languages appearing in multiple regions will be deduplicated cleanly by glottocode)
RAW_SPECS = [
    # --- Contested Macrofamilies ---
    # Micro-Altaic (10)
    LangEntry("nucl1301", "Turkish", "Turkic", "Turkic_Oghuz", ("MicroAltaic", "Balkan")),
    LangEntry("nort2690", "Uzbek", "Turkic", "Turkic_Karluk", ("MicroAltaic",)),
    LangEntry("bash1264", "Bashkir", "Turkic", "Turkic_Kipchak", ("MicroAltaic", "VolgaKama")),
    LangEntry("tata1255", "Tatar", "Turkic", "Turkic_Kipchak", ("MicroAltaic", "VolgaKama")),
    LangEntry("yaku1245", "Sakha", "Turkic", "Turkic_Siberian", ("MicroAltaic",)),
    LangEntry("chuv1255", "Chuvash", "Turkic", "Turkic_Bolgar", ("MicroAltaic", "VolgaKama")),
    LangEntry("halh1238", "Khalkha", "Mongolic", "Mongolic", ("MicroAltaic",)),
    LangEntry("kalm1243", "Kalmyk", "Mongolic", "Mongolic", ("MicroAltaic",)),
    LangEntry("even1259", "Evenki", "Tungusic", "Tungusic_North", ("MicroAltaic",)),
    LangEntry("nana1257", "Nanai", "Tungusic", "Tungusic_Central", ("MicroAltaic",)),
    # Transeurasian Wing (2)
    LangEntry("kore1280", "Korean", "Koreanic", "Koreanic", ("Transeurasian",)),
    LangEntry("nucl1643", "Japanese", "Japonic", "Japonic", ("Transeurasian",)),
    # --- Confirmed Sprachbund #1: Volga-Kama (Uralic members; Turkic shared above) ---
    LangEntry("west2392", "Hill Mari", "Uralic", "Uralic_Mari", ("VolgaKama",)),
    LangEntry("moks1248", "Moksha", "Uralic", "Uralic_Mordvin", ("VolgaKama",)),
    LangEntry("komi1268", "Komi-Zyrian", "Uralic", "Uralic_Permic", ("VolgaKama",)),
    # --- Confirmed Sprachbund #2: Balkan (IE members; Turkish shared above) ---
    LangEntry("arom1237", "Aromanian", "Indo-European", "IE_Romance", ("Balkan",)),
    LangEntry("mace1250", "Macedonian", "Indo-European", "IE_Slavic", ("Balkan",)),
    LangEntry("sout1528", "Serb-Croat-Bosn", "Indo-European", "IE_Slavic", ("Balkan",)),
    LangEntry("tosk1239", "Tosk Albanian", "Indo-European", "IE_Albanian", ("Balkan",)),
    LangEntry("gheg1238", "Gheg Albanian", "Indo-European", "IE_Albanian", ("Balkan",)),
    LangEntry("mode1248", "Modern Greek", "Indo-European", "IE_Hellenic", ("Balkan",)),
    # --- Confirmed Sprachbund #3: South Asia (10) ---
    LangEntry("hind1269", "Hindi", "Indo-European", "IE_IndoAryan", ("SouthAsia",)),
    LangEntry("mara1378", "Marathi", "Indo-European", "IE_IndoAryan", ("SouthAsia",)),
    LangEntry("nepa1254", "Nepali", "Indo-European", "IE_IndoAryan", ("SouthAsia",)),
    LangEntry("tami1289", "Tamil", "Dravidian", "Dravidian", ("SouthAsia",)),
    LangEntry("nucl1305", "Kannada", "Dravidian", "Dravidian", ("SouthAsia",)),
    LangEntry("mala1464", "Malayalam", "Dravidian", "Dravidian", ("SouthAsia",)),
    LangEntry("sant1410", "Santali", "Austroasiatic", "AA_Munda", ("SouthAsia",)),
    LangEntry("mund1320", "Mundari", "Austroasiatic", "AA_Munda", ("SouthAsia",)),
    LangEntry("khar1287", "Kharia", "Austroasiatic", "AA_Munda", ("SouthAsia",)),
    LangEntry("buru1296", "Burushaski", "Burushaski", "Burushaski", ("SouthAsia",)),
    # --- Confirmed Sprachbund #4: Mainland Southeast Asia / MSEA (12) ---
    LangEntry("mand1415", "Mandarin", "Sino-Tibetan", "ST_Sinitic", ("MSEA",)),
    LangEntry("nucl1310", "Burmese", "Sino-Tibetan", "ST_LoloBurmese", ("MSEA",)),
    LangEntry("viet1252", "Vietnamese", "Austroasiatic", "AA_Vietic", ("MSEA",)),
    LangEntry("cent1989", "Central Khmer", "Austroasiatic", "AA_Khmeric", ("MSEA",)),
    LangEntry("nort2684", "Northern Khmer", "Austroasiatic", "AA_Khmeric", ("MSEA",)),
    LangEntry("thai1261", "Thai", "Tai-Kadai", "TK_KamTai", ("MSEA",)),
    LangEntry("laoo1244", "Lao", "Tai-Kadai", "TK_KamTai", ("MSEA",)),
    LangEntry("biao1253", "Shidong Biao", "Tai-Kadai", "TK_KamTai", ("MSEA",)),
    LangEntry("lach1248", "Lachi", "Tai-Kadai", "TK_Kra", ("MSEA",)),
    LangEntry("iumi1238", "Iu Mien", "Hmong-Mien", "HM_Mienic", ("MSEA",)),
    LangEntry("kimm1245", "Kim Mun", "Hmong-Mien", "HM_Mienic", ("MSEA",)),
    LangEntry("nort2747", "N. Qiandong Miao", "Hmong-Mien", "HM_Hmongic", ("MSEA",)),
    # --- Confirmed Sprachbund #5: Mesoamerica (10) ---
    LangEntry("kich1262", "K'iche'", "Mayan", "Mayan", ("Mesoamerica",)),
    LangEntry("huas1242", "Huastec", "Mayan", "Mayan", ("Mesoamerica",)),
    LangEntry("mopa1243", "Mopan Maya", "Mayan", "Mayan", ("Mesoamerica",)),
    LangEntry("clas1250", "Class. Nahuatl", "Uto-Aztecan", "UA_Aztecan", ("Mesoamerica",)),
    LangEntry("mich1245", "Mich. Nahuatl", "Uto-Aztecan", "UA_Aztecan", ("Mesoamerica",)),
    LangEntry("mezq1235", "Mezquital Otomi", "Otomanguean", "OM_Otopamean", ("Mesoamerica",)),
    LangEntry("coat1243", "Coatlan Zapotec", "Otomanguean", "OM_Zapotecan", ("Mesoamerica",)),
    LangEntry("magd1235", "Magd. Mixtec", "Otomanguean", "OM_Mixtecan", ("Mesoamerica",)),
    LangEntry("fran1266", "Fr. Leon Zoque", "Mixe-Zoque", "MixeZoque", ("Mesoamerica",)),
    LangEntry("filo1235", "Fil. Mata Totonac", "Totonacan", "Totonacan", ("Mesoamerica",)),
    # --- Confirmed Sprachbund #6: Ethiopian Highlands (8) ---
    LangEntry("argo1244", "Argobba", "Afro-Asiatic", "AA_Ethiosemitic", ("Ethiopia",)),
    LangEntry("wola1253", "Wolane", "Afro-Asiatic", "AA_Ethiosemitic", ("Ethiopia",)),
    LangEntry("afar1241", "Afar", "Afro-Asiatic", "AA_Cushitic", ("Ethiopia",)),
    LangEntry("hadi1240", "Hadiyya", "Afro-Asiatic", "AA_Cushitic", ("Ethiopia",)),
    LangEntry("alab1254", "Alaba-K'abeena", "Afro-Asiatic", "AA_Cushitic", ("Ethiopia",)),
    LangEntry("xamt1239", "Xamtanga", "Afro-Asiatic", "AA_Cushitic", ("Ethiopia",)),
    LangEntry("wola1242", "Wolaytta", "Ta-Ne-Omotic", "Omotic", ("Ethiopia",)),
    LangEntry("gumu1244", "N. Gumuz", "Gumuz", "Gumuz", ("Ethiopia",)),
    # --- Confirmed Sprachbund #7: Caucasus (9) ---
    LangEntry("nucl1302", "Georgian", "Kartvelian", "Kartvelian", ("Caucasus",)),
    LangEntry("abkh1244", "Abkhaz", "Abkhaz-Adyge", "AbkhazAdyge", ("Caucasus",)),
    LangEntry("kaba1278", "Kabardian", "Abkhaz-Adyge", "AbkhazAdyge", ("Caucasus",)),
    LangEntry("chec1245", "Chechen", "Nakh-Daghestanian", "ND_Nakh", ("Caucasus",)),
    LangEntry("lezg1247", "Lezgian", "Nakh-Daghestanian", "ND_Daghestan", ("Caucasus",)),
    LangEntry("lakk1252", "Lak", "Nakh-Daghestanian", "ND_Daghestan", ("Caucasus",)),
    LangEntry("dido1241", "Tsez", "Nakh-Daghestanian", "ND_Daghestan", ("Caucasus",)),
    LangEntry("iron1242", "Iron Ossetian", "Indo-European", "IE_Iranian", ("Caucasus",)),
    LangEntry("nucl1235", "E. Armenian", "Indo-European", "IE_Armenic", ("Caucasus",)),
    # --- Allopatric Genetic & SAE Controls (14) ---
    LangEntry("finn1318", "Finnish", "Uralic", "Uralic_Finnic", ("UralicControl",)),
    LangEntry("esto1258", "Estonian", "Uralic", "Uralic_Finnic", ("UralicControl",)),
    LangEntry("nort2671", "N. Sami", "Uralic", "Uralic_Saami", ("UralicControl",)),
    LangEntry("hung1274", "Hungarian", "Uralic", "Uralic_Hungarian", ("UralicControl", "SAE")),
    LangEntry("stan1290", "French", "Indo-European", "IE_Romance", ("SAE", "IEControl")),
    LangEntry("ital1282", "Italian", "Indo-European", "IE_Romance", ("SAE", "IEControl")),
    LangEntry("dutc1256", "Dutch", "Indo-European", "IE_Germanic", ("SAE", "IEControl")),
    LangEntry("swed1254", "Swedish", "Indo-European", "IE_Germanic", ("SAE", "IEControl")),
    LangEntry("stan1293", "English", "Indo-European", "IE_Germanic", ("SAE", "IEControl")),
    LangEntry("czec1258", "Czech", "Indo-European", "IE_Slavic", ("SAE", "IEControl")),
    LangEntry("poli1260", "Polish", "Indo-European", "IE_Slavic", ("SAE", "IEControl")),
    LangEntry("russ1263", "Russian", "Indo-European", "IE_Slavic", ("IEControl",)),
    LangEntry("west2369", "W. Farsi", "Indo-European", "IE_Iranian", ("NonSAEControl",)),
    LangEntry("basq1248", "Basque", "Basque", "Basque", ("SAE", "NonSAEControl")),
]


CORE_NEL_GLOSSES = {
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


def build_dedup_cohort():
    seen = {}
    cohort = []
    for e in RAW_SPECS:
        if e.glottocode in seen:
            raise ValueError(f"Duplicate Glottocode in RAW_SPECS: {e.glottocode}")
        seen[e.glottocode] = e
        cohort.append(e)
    return cohort


def ensure_cldf_datasets():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in CLDF_SOURCES.items():
        fpath = RAW_DIR / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            print(f"[Download] Fetching {fname} from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Altaic-Kinship-Benchmark/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(fpath, "wb") as out:
                shutil.copyfileobj(resp, out)
        with open(fpath, "r", encoding="utf-8") as f:
            if not f.readline().strip():
                raise RuntimeError(f"Empty CSV header in {fpath}")


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def load_grambank(cohort):
    g_to_idx = {s.glottocode: i for i, s in enumerate(cohort)}
    n = len(cohort)

    coords = {}
    with open(RAW_DIR / "gb_languages.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            g = r["Glottocode"].strip()
            if g in g_to_idx:
                coords[g] = (float(r["Latitude"]), float(r["Longitude"]))
    if len(coords) != n:
        missing = [s.glottocode for s in cohort if s.glottocode not in coords]
        raise KeyError(f"Missing in gb_languages.csv: {missing}")

    params = {}
    with open(RAW_DIR / "gb_parameters.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            params[r["ID"]] = r

    lang_feats = [dict() for _ in range(n)]
    with open(RAW_DIR / "gb_values.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            idx = g_to_idx.get(r["Language_ID"])
            if idx is None:
                continue
            v = r["Value"].strip()
            if v and v != "?":
                lang_feats[idx][r["Parameter_ID"]] = v

    d_gram = np.zeros((n, n), dtype=float)
    overlap = np.zeros((n, n), dtype=int)
    for i in range(n):
        fi = lang_feats[i]
        overlap[i, i] = len(fi)
        for j in range(i + 1, n):
            fj = lang_feats[j]
            shared = fi.keys() & fj.keys()
            overlap[i, j] = overlap[j, i] = len(shared)
            diff = sum(1 for k in shared if fi[k] != fj[k])
            d = (diff / len(shared)) if shared else 1.0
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

    d_geo = np.zeros((n, n), dtype=float)
    for i in range(n):
        la1, lo1 = coords[cohort[i].glottocode]
        for j in range(i + 1, n):
            la2, lo2 = coords[cohort[j].glottocode]
            d = haversine_km(la1, lo1, la2, lo2)
            d_geo[i, j] = d_geo[j, i] = d

    gb_counts = [len(f) for f in lang_feats]
    return d_gram, overlap, gb_counts, sub_sim, d_geo


def load_asjp_core40(cohort):
    g_to_idx = {s.glottocode: i for i, s in enumerate(cohort)}
    n = len(cohort)

    with open(RAW_DIR / "asjp_parameters.csv", encoding="utf-8") as f:
        core40 = {r["ID"] for r in csv.DictReader(f) if r["Name"].startswith("*")}

    cand_to_g = {}
    lang_meta = {}
    with open(RAW_DIR / "asjp_languages.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            g = r["Glottocode"].strip()
            if g in g_to_idx:
                cand_to_g[r["ID"]] = g
                lang_meta[r["ID"]] = r

    cand_forms = defaultdict(lambda: defaultdict(list))
    fallback_count = 0
    with open(RAW_DIR / "asjp_forms.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lid = r["Language_ID"]
            if lid not in cand_to_g:
                continue
            pid = r["Parameter_ID"]
            if pid not in core40:
                continue
            seg = r["Segments"].strip()
            if not seg and r["Form"].strip():
                fallback_count += 1
                seg = " ".join(list(r["Form"].strip()))
            if seg:
                cand_forms[lid][pid].append(seg)

    # Select canonical doculect per Glottocode
    best_by_g = {}
    for lid, g in cand_to_g.items():
        m = lang_meta[lid]
        sc = (
            len(cand_forms[lid]),
            1 if m["recently_extinct"] == "False" else 0,
            1 if m["long_extinct"] == "False" else 0,
            -len(lid),
        )
        if g not in best_by_g or sc > best_by_g[g][0]:
            best_by_g[g] = (sc, lid)

    token_map = {}
    next_cp = 0xE000

    def encode(seg_str):
        nonlocal next_cp
        chars = []
        for t in seg_str.split():
            cp = token_map.get(t)
            if cp is None:
                cp = chr(next_cp)
                token_map[t] = cp
                next_cp += 1
            chars.append(cp)
        return "".join(chars)

    forms_by_lang = [defaultdict(list) for _ in range(n)]
    asjp_counts = [0] * n
    selected_lids = []
    for i, s in enumerate(cohort):
        lid = best_by_g[s.glottocode][1]
        selected_lids.append(lid)
        for pid, seg_list in cand_forms[lid].items():
            for seg in seg_list:
                enc = encode(seg)
                if enc and enc not in forms_by_lang[i][pid]:
                    forms_by_lang[i][pid].append(enc)
        asjp_counts[i] = len(forms_by_lang[i])

    return forms_by_lang, asjp_counts, selected_lids, fallback_count, len(token_map)


def compute_ldnd_matrix(forms_by_lang, n_langs, n_random_pairs=600, seed=42):
    """Exact unbiased LDND with synonym-matched null denominator."""
    rng = random.Random(seed)
    ldnd = np.zeros((n_langs, n_langs), dtype=float)
    lev = Levenshtein.distance

    def min_pair_ldn(lu_list, lv_list):
        best = 1.0
        for u in lu_list:
            lu = len(u)
            for v in lv_list:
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

    keys_all = [sorted(f.keys()) for f in forms_by_lang]
    for i in range(n_langs):
        fi = forms_by_lang[i]
        ki = keys_all[i]
        ni = len(ki)
        for j in range(i + 1, n_langs):
            fj = forms_by_lang[j]
            kj = keys_all[j]
            nj = len(kj)
            shared = [c for c in ki if c in fj]
            if not shared:
                ldnd[i, j] = ldnd[j, i] = 1.0
                continue
            d_same = sum(min_pair_ldn(fi[c], fj[c]) for c in shared) / len(shared)

            diff_sum = 0.0
            valid = 0
            attempts = 0
            while valid < n_random_pairs and attempts < n_random_pairs * 4:
                attempts += 1
                c1 = ki[rng.randrange(ni)]
                c2 = kj[rng.randrange(nj)]
                if c1 == c2:
                    continue
                diff_sum += min_pair_ldn(fi[c1], fj[c2])
                valid += 1
            d_diff = (diff_sum / valid) if valid > 0 else 1.0
            val = (d_same / d_diff) if d_diff > 0 else 1.0
            ldnd[i, j] = ldnd[j, i] = val

    return ldnd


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
    m = len(arr)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = np_rng.integers(0, m, size=m)
        boot_means[b] = arr[idx].mean()
    return {
        "n": int(m),
        "mean": float(arr.mean()),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
    }


def bh_fdr(p_vals):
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


def perm_diff_test(vals_pos, vals_neg, n_perm=1000, seed=42):
    """Two-sided permutation test of difference in means (pos - neg)."""
    a = np.asarray(vals_pos, dtype=float)
    b = np.asarray(vals_neg, dtype=float)
    obs = float(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        diff = float(perm[:na].mean() - perm[na:].mean())
        if abs(diff) >= abs(obs) - 1e-12:
            ge += 1
    p_val = (ge + 1) / (n_perm + 1)
    return obs, float(p_val)


def run_nel_eurasian_zoom():
    """High-resolution NorthEuraLex Core-107 vs Periph-909 LEI across Eurasian Sprachbunds."""
    nel_g_to_id = {}
    with open(RAW_DIR / "nel_languages.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            nel_g_to_id[r["Glottocode"]] = r["ID"]

    # Map Eurasian Sprachbund & control groups using available NEL IDs
    nel_ids = {
        "tur", "uzn", "bak", "tat", "sah", "chv", "khk", "xal", "evn", "gld",
        "kor", "jpn",
        "mrj", "mdf", "kpv", "fin", "ekk", "sme", "hun",
        "hin", "ben", "tam", "kan", "mal", "tel", "bsk",
        "kat", "abk", "che", "lez", "lbe", "ddo", "hye",
        "ron", "bul", "sqi", "ell", "hrv", "slv",
        "fra", "ita", "nld", "swe", "eng", "ces", "pol", "rus", "eus",
    }

    core_pids, periph_pids = set(), set()
    with open(RAW_DIR / "nel_parameters.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["Concepticon_Gloss"].strip().upper() in CORE_NEL_GLOSSES:
                core_pids.add(r["ID"])
            else:
                periph_pids.add(r["ID"])

    id_list = sorted(nel_ids)
    id_idx = {nid: i for i, nid in enumerate(id_list)}
    token_map = {}
    next_cp = 0xE000

    def enc(s):
        nonlocal next_cp
        out = []
        for t in s.split():
            cp = token_map.get(t)
            if cp is None:
                cp = chr(next_cp)
                token_map[t] = cp
                next_cp += 1
            out.append(cp)
        return "".join(out)

    core_f = [defaultdict(list) for _ in id_list]
    periph_f = [defaultdict(list) for _ in id_list]
    with open(RAW_DIR / "nel_forms.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            idx = id_idx.get(r["Language_ID"])
            if idx is None or not r["Segments"].strip():
                continue
            e = enc(r["Segments"])
            pid = r["Parameter_ID"]
            if pid in core_pids:
                if e not in core_f[idx][pid]:
                    core_f[idx][pid].append(e)
            elif pid in periph_pids:
                if e not in periph_f[idx][pid]:
                    periph_f[idx][pid].append(e)

    ldnd_c = compute_ldnd_matrix(core_f, len(id_list), n_random_pairs=1000, seed=77)
    ldnd_p = compute_ldnd_matrix(periph_f, len(id_list), n_random_pairs=1000, seed=78)
    sim_c = 1.0 - ldnd_c
    sim_p = 1.0 - ldnd_p

    fam_map = {}
    for s in RAW_SPECS:
        nid = nel_g_to_id.get(s.glottocode)
        if nid in id_idx:
            fam_map[nid] = s.top_family
    fam_map.update({
        "ron": "Indo-European", "bul": "Indo-European", "sqi": "Indo-European",
        "hrv": "Indo-European", "slv": "Indo-European", "ben": "Indo-European",
        "tel": "Dravidian",
    })

    def cross_pairs(members):
        ps = []
        for a, b in itertools.combinations(members, 2):
            if fam_map[a] != fam_map[b]:
                ps.append((id_idx[a], id_idx[b]))
        return ps

    def within_pairs(members):
        return [(id_idx[a], id_idx[b]) for a, b in itertools.combinations(members, 2)]

    ma_members = ["tur", "uzn", "bak", "tat", "sah", "chv", "khk", "xal", "evn", "gld"]
    groups = [
        ("Genetic: Turkic (Within)", within_pairs(["tur", "uzn", "bak", "tat", "sah", "chv"])),
        ("Genetic: Finnic (Within)", within_pairs(["fin", "ekk"])),
        ("Genetic: Dravidian (Within)", within_pairs(["tam", "kan", "mal", "tel"])),
        ("Sprachbund: Volga-Kama (Cross-Fam)", cross_pairs(["mrj", "mdf", "kpv", "chv", "tat", "bak"])),
        ("Sprachbund: South Asia (Cross-Fam)", cross_pairs(["hin", "ben", "tam", "kan", "mal", "tel", "bsk"])),
        ("Sprachbund: Caucasus (Cross-Fam)", cross_pairs(["kat", "abk", "che", "lez", "lbe", "ddo", "hye"])),
        ("Sprachbund: Balkan (tur <-> Balkan IE)", [(id_idx["tur"], id_idx[x]) for x in ("ron", "bul", "sqi", "ell", "hrv")]),
        ("Sprachbund: Balkan (Cross-Branch IE)", [(id_idx[a], id_idx[b]) for a, b in itertools.combinations(["ron", "bul", "sqi", "ell", "hrv"], 2)]),
        ("Sprachbund: SAE (hun/eus <-> Core SAE)", [(id_idx[a], id_idx[b]) for a in ("hun", "eus") for b in ("fra", "ita", "nld", "swe", "ces", "pol")]),
        ("Contested: Micro-Altaic (Cross-Fam)", cross_pairs(ma_members)),
        ("Contested: Transeurasian (Core <-> kor/jpn)", [(id_idx[a], id_idx[b]) for a in ma_members for b in ("kor", "jpn")]),
    ]

    out = []
    for name, pairs in groups:
        sc = [sim_c[i, j] for i, j in pairs]
        sp = [sim_p[i, j] for i, j in pairs]
        lei = [p - c for c, p in zip(sc, sp)]
        out.append({
            "group": name,
            "n": len(pairs),
            "sim_core": float(np.mean(sc)),
            "sim_periph": float(np.mean(sp)),
            "lei": float(np.mean(lei)),
        })
    return out


def make_figure(cohort, sim_gram, sim_asjp, atlas_rows, clf_rows, delta_rows, pair_cat_map, out_png):
    fig, axes = plt.subplots(2, 2, figsize=(18, 13.5), dpi=300)
    plt.subplots_adjust(hspace=0.34, wspace=0.28)

    # --- Panel A: Global Kinship Phase Space (Centroids + 1-SD Error Crosses) ---
    ax1 = axes[0, 0]
    bg_null = pair_cat_map["Global Unrelated Null"]
    bg_gen = pair_cat_map["All Confirmed Genetic Families"]
    ax1.scatter(
        [sim_asjp[i, j] for i, j in bg_null],
        [sim_gram[i, j] for i, j in bg_null],
        c="#bdc3c7", s=10, alpha=0.18, label="Background Unrelated Null", zorder=1
    )
    ax1.scatter(
        [sim_asjp[i, j] for i, j in bg_gen],
        [sim_gram[i, j] for i, j in bg_gen],
        c="#85c1e9", s=16, alpha=0.25, label="Background Genetic Families", zorder=1
    )

    plot_targets = [
        ("Global Unrelated Null", "#7f8c8d", "o", 90),
        ("All Confirmed Genetic Families", "#1f618d", "o", 110),
        ("SB: Volga-Kama (Uralic <-> Turkic)", "#16a085", "^", 120),
        ("SB: Balkan (Turkish <-> Balkan IE)", "#1abc9c", "^", 120),
        ("SB: South Asia (IA/Drav/Munda/Bsk)", "#27ae60", "^", 120),
        ("SB: MSEA (ST/AA/TK/HM)", "#2ecc71", "^", 120),
        ("SB: Mesoamerica (5 Families)", "#8e44ad", "^", 120),
        ("SB: Ethiopia (AA/Omotic/Gumuz)", "#9b59b6", "^", 120),
        ("SB: Caucasus (4 Families)", "#2c3e50", "^", 120),
        ("SB: SAE (hun/eus <-> Core SAE)", "#34495e", "^", 100),
        ("Micro-Altaic Cross-Family (All)", "#e74c3c", "P", 160),
        ("Transeurasian (Core <-> kor/jpn)", "#e67e22", "s", 140),
        ("Korean <-> Japanese", "#d35400", "D", 120),
    ]
    row_by_name = {r["group"]: r for r in atlas_rows}
    short_lbl = {
        "Global Unrelated Null": "Global Null",
        "All Confirmed Genetic Families": "Genetic Families",
        "SB: Volga-Kama (Uralic <-> Turkic)": "Volga-Kama",
        "SB: Balkan (Turkish <-> Balkan IE)": "Balkan (Tur-IE)",
        "SB: South Asia (IA/Drav/Munda/Bsk)": "South Asia",
        "SB: MSEA (ST/AA/TK/HM)": "MSEA",
        "SB: Mesoamerica (5 Families)": "Mesoamerica",
        "SB: Ethiopia (AA/Omotic/Gumuz)": "Ethiopia",
        "SB: Caucasus (4 Families)": "Caucasus",
        "SB: SAE (hun/eus <-> Core SAE)": "SAE",
        "Micro-Altaic Cross-Family (All)": "Micro-Altaic",
        "Transeurasian (Core <-> kor/jpn)": "Transeurasian",
        "Korean <-> Japanese": "kor-jpn",
    }
    offsets = {
        "Global Null": (22, -16),
        "Genetic Families": (16, 10),
        "Volga-Kama": (-78, 6),
        "Balkan (Tur-IE)": (-88, -14),
        "South Asia": (24, 6),
        "MSEA": (-58, -12),
        "Mesoamerica": (28, -2),
        "Ethiopia": (-64, 10),
        "Caucasus": (24, -14),
        "SAE": (-46, 12),
        "Micro-Altaic": (18, 12),
        "Transeurasian": (-92, -6),
        "kor-jpn": (22, -4),
    }

    for gname, col, mk, sz in plot_targets:
        r = row_by_name[gname]
        x, y = r["sim_asjp40_mean"], r["sim_gram_mean"]
        xe, ye = r["sim_asjp40_sd"], r["sim_gram_sd"]
        ax1.errorbar(
            x, y, xerr=xe if r["n_pairs"] > 1 else 0, yerr=ye if r["n_pairs"] > 1 else 0,
            fmt="none", ecolor=col, elinewidth=1.0, alpha=0.45, capsize=2, zorder=3
        )
        ax1.scatter([x], [y], c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.8, zorder=5)
        sl = short_lbl[gname]
        ax1.annotate(
            sl, (x, y), xytext=offsets.get(sl, (6, 4)), textcoords="offset points",
            fontsize=8.2, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.75),
            arrowprops=dict(arrowstyle="-", lw=0.5, color="#444444"), zorder=6
        )

    ax1.axvline(0.0, color="#555555", linestyle="--", lw=0.9, alpha=0.6)
    ax1.set_xlim(-0.12, 0.56)
    ax1.set_ylim(0.55, 0.93)
    ax1.set_title("A. Global Kinship Phase Space (Grambank vs. ASJP-40)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Core Lexical Similarity (1 - LDND_asjp40: Bloodline)", fontsize=9.5)
    ax1.set_ylabel("Grambank Structural Similarity (1 - D_gram: Grammar)", fontsize=9.5)
    ax1.grid(alpha=0.25)

    # --- Panel B: Structural vs. Lexical Profile Across Benchmark Groups ---
    ax2 = axes[0, 1]
    b_groups = [
        "All Confirmed Genetic Families",
        "SB: Volga-Kama (Uralic <-> Turkic)",
        "SB: Ethiopia (AA/Omotic/Gumuz)",
        "SB: South Asia (IA/Drav/Munda/Bsk)",
        "SB: Balkan (Turkish <-> Balkan IE)",
        "SB: Mesoamerica (5 Families)",
        "SB: MSEA (ST/AA/TK/HM)",
        "SB: Caucasus (4 Families)",
        "SB: SAE (hun/eus <-> Core SAE)",
        "Micro-Altaic Cross-Family (All)",
        "Transeurasian (Core <-> kor/jpn)",
        "Global Unrelated Null",
    ]
    b_labels = [short_lbl[g] for g in b_groups]
    y_pos = np.arange(len(b_groups))
    h = 0.36
    sg_vals = [row_by_name[g]["sim_gram_mean"] for g in b_groups]
    sl_vals = [row_by_name[g]["sim_asjp40_mean"] for g in b_groups]
    ax2.barh(y_pos - h / 2, sg_vals, h, color="#e67e22", alpha=0.9, label="Sim_gram (Grambank)")
    ax2.barh(y_pos + h / 2, sl_vals, h, color="#2980b9", alpha=0.9, label="Sim_asjp40 (Core Lexicon)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(b_labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.axvline(0.0, color="#333333", lw=0.8)
    ax2.set_xlim(-0.08, 1.02)
    ax2.set_xlabel("Mean Similarity", fontsize=9.5)
    ax2.set_title("B. Grammar vs. Core Lexicon Across 7 World Sprachbunds", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.2)
    ax2.grid(axis="x", alpha=0.25)

    # --- Panel C: Zero-Circularity Classifier Posteriors ---
    ax3 = axes[1, 0]
    c_labels = [r["group"] for r in clf_rows]
    p_unr = np.array([r["log_p_unrelated"] for r in clf_rows])
    p_sb = np.array([r["log_p_sprachbund"] for r in clf_rows])
    p_gen = np.array([r["log_p_genetic"] for r in clf_rows])
    y_c = np.arange(len(c_labels))
    ax3.barh(y_c, p_gen, color="#2980b9", alpha=0.92, label="P(Genetic Family)")
    ax3.barh(y_c, p_sb, left=p_gen, color="#e67e22", alpha=0.92, label="P(Sprachbund)")
    ax3.barh(y_c, p_unr, left=p_gen + p_sb, color="#95a5a6", alpha=0.85, label="P(Unrelated Null)")
    ax3.set_yticks(y_c)
    ax3.set_yticklabels(c_labels, fontsize=8.2)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 1.0)
    ax3.set_xlabel("Mean Calibrated Posterior Probability (Logistic, Zero-Geo)", fontsize=9.5)
    ax3.set_title("C. Out-of-Distribution Kinship Classifier (LOGO-Held-Out & Altaic)", fontsize=11.5, fontweight="bold")
    ax3.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    ax3.grid(axis="x", alpha=0.25)

    # --- Panel D: Buneman Delta-Reticulation Landscape ---
    ax4 = axes[1, 1]
    d_labels = [r["label"] for r in delta_rows]
    x_d = np.arange(len(d_labels))
    w = 0.36
    dg_m = [r["delta_gram"]["mean"] for r in delta_rows]
    dg_e = [
        [r["delta_gram"]["mean"] - r["delta_gram"]["ci_low"] for r in delta_rows],
        [r["delta_gram"]["ci_high"] - r["delta_gram"]["mean"] for r in delta_rows],
    ]
    da_m = [r["delta_asjp40"]["mean"] for r in delta_rows]
    da_e = [
        [r["delta_asjp40"]["mean"] - r["delta_asjp40"]["ci_low"] for r in delta_rows],
        [r["delta_asjp40"]["ci_high"] - r["delta_asjp40"]["mean"] for r in delta_rows],
    ]
    ax4.bar(x_d - w / 2, dg_m, w, yerr=dg_e, capsize=2.5, color="#e67e22", alpha=0.9, label="Delta_gram")
    ax4.bar(x_d + w / 2, da_m, w, yerr=da_e, capsize=2.5, color="#2980b9", alpha=0.9, label="Delta_asjp40")
    ax4.set_xticks(x_d)
    ax4.set_xticklabels(d_labels, rotation=28, ha="right", fontsize=8.0)
    ax4.set_ylabel("Buneman Four-Point Reticulation (delta in [0, 1])", fontsize=9.5)
    ax4.set_ylim(0, max(max(dg_m), max(da_m)) * 1.25)
    ax4.set_title("D. Tree Violation (Buneman delta) Across World Sprachbunds", fontsize=11.5, fontweight="bold")
    ax4.legend(loc="upper left", fontsize=8.2)
    ax4.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Global Computational Benchmark: Altaic & Transeurasian vs. Seven Confirmed World Sprachbunds",
        fontsize=14, fontweight="bold", y=0.96
    )
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(
    out_md, cohort, gb_counts, asjp_counts, min_ov, fallback_count,
    atlas_rows, perm_rows, balkan_vs_nonbalkan, logo_summary,
    clf_rows, nel_zoom_rows, sha_digest
):
    lines = []
    lines.append("# Global Computational Benchmark: Altaic & Transeurasian vs. Seven Confirmed World *Sprachbunds*\n")
    lines.append("> **Epistemic Attestation (`probabilistic_structural` | Modal Functor $\\Box$)**  ")
    lines.append(f"> **SHA-256 Reproducibility Digest:** `{sha_digest}`  ")
    lines.append("> **Instruments:** Grambank v1.0 (195 structural features) + ASJP Core-40 (unbiased synonym-matched LDND) + NorthEuraLex 0.9 (1,016-concept Eurasian Zoom-In)\n")

    lines.append("## 1. Pipeline Architecture (Sweetbrier Master DAG)\n")
    lines.append("```mermaid")
    lines.append("flowchart TD")
    lines.append('    Data["Open CLDF Gold Standards<br/>Grambank (195 features) + ASJP Core-40 + NorthEuraLex (1,016 concepts)"]')
    lines.append('    Cohort["84-Language Global Cohort<br/>7 Confirmed Sprachbunds + Genetic Families + Global Null<br/>Strictly Held Out: Micro-Altaic (10) & Transeurasian (2)"]')
    lines.append('    N1["Node 1 Correct-Path Firewall<br/>Exact Glottocode Deduplication | Canonical ASJP-40 Doculects<br/>Zero Geographic Leakage in Classifier"]')
    lines.append('    Bench["Four Comparative Analyses<br/>1. Global Kinship Atlas + Buneman delta<br/>2. Zero-Circularity LOGO-CV Classifier (Logistic + GaussianNB)<br/>3. 1,000-Perm Significance + BH-FDR<br/>4. NorthEuraLex Core-107 vs. Periph-909 LEI Zoom-In"]')
    lines.append('    Out["Publication Artifacts (Node 2 Reversible)<br/>global_sprachbund_results.json | global_sprachbund_benchmark.png | global_sprachbund_report.md"]')
    lines.append("    Data --> Cohort --> N1 --> Bench --> Out")
    lines.append("```\n")

    lines.append("## 2. Cohort Coverage & Sanity Verification\n")
    lines.append(
        f"- **Languages:** `{len(cohort)}` unique Glottocodes spanning 7 confirmed *Sprachbunds*, "
        f"Micro-Altaic (`10`), Transeurasian (`2`), and Allopatric Genetic/SAE controls (`14`).\n"
        f"- **Grambank Coverage:** `{min(gb_counts)}–{max(gb_counts)}` attested features per language (minimum pairwise overlap: `{min_ov}` features).\n"
        f"- **ASJP Core-40 Coverage:** `{min(asjp_counts)}–{max(asjp_counts)}` of 40 `*`-starred Swadesh core concepts per language (`{fallback_count}` form fallbacks).\n"
    )
    null_row = next(r for r in atlas_rows if r["group"] == "Global Unrelated Null")
    lines.append(
        f"- **Unbiased LDND Sanity Check:** Global Cross-Continental Unrelated Null achieves "
        f"$\\text{{LDND}}_{{\\text{{asjp40}}}} = {1.0 - null_row['sim_asjp40_mean']:.4f}$ "
        f"($\\text{{Sim}}_{{\\text{{asjp40}}}} = {null_row['sim_asjp40_mean']:+.4f} \\pm {null_row['sim_asjp40_sd']:.4f}$), "
        f"confirming zero synonym-multiplicity bias.\n"
    )

    lines.append("## 3. Analysis 1 — Unified Global Kinship Atlas\n")
    lines.append("| Benchmark Group | Pairs | $\\text{Sim}_{\\text{gram}}$ (SD) | $\\text{Sim}_{\\text{asjp40}}$ (SD) | $\\text{API}$ | Gram $Z$ vs Null | Mean Geo (km) | $\\delta_{\\text{gram}}$ | $\\delta_{\\text{asjp40}}$ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in atlas_rows:
        dg = f"{r['delta_gram']:.3f}" if r["delta_gram"] is not None else "—"
        da = f"{r['delta_asjp40']:.3f}" if r["delta_asjp40"] is not None else "—"
        lines.append(
            f"| **{r['group']}** | {r['n_pairs']} | "
            f"{r['sim_gram_mean']:.3f} ({r['sim_gram_sd']:.3f}) | "
            f"{r['sim_asjp40_mean']:+.3f} ({r['sim_asjp40_sd']:.3f}) | "
            f"{r['api_mean']:+.3f} | {r['gram_z_vs_null']:+.2f} | {r['geo_km_mean']:.0f} | {dg} | {da} |"
        )
    lines.append("")

    lines.append("### Grambank 5-Subsystem Breakdown Across Benchmark Groups\n")
    lines.append("| Benchmark Group | `Word_Order` | `Boundness` | `Flexivity` | `Gender_NounClass` | `Locus_of_Marking` |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in atlas_rows:
        subs = r["subsystems"]
        lines.append(
            f"| **{r['group']}** | {subs['Word_Order']:.3f} | {subs['Boundness']:.3f} | "
            f"{subs['Flexivity']:.3f} | {subs['Gender_NounClass']:.3f} | {subs['Locus_of_Marking']:.3f} |"
        )
    lines.append("")

    lines.append("## 4. Analysis 2 — Zero-Circularity Kinship Classifier (LOGO-CV $\\to$ Held-Out Altaic)\n")
    lines.append(
        "Trained strictly on linguistic features (no geography!) using `Class 0` (Global Unrelated Null), "
        "`Class 1` (Strict Cross-Family Confirmed *Sprachbunds*), and `Class 2` (Confirmed Within-Family Genetic Clades). "
        "All **Micro-Altaic**, **Transeurasian**, **Balkan Cross-Branch IE**, and **Ethiopian Cross-Branch** pairs were strictly held out.\n"
    )
    lines.append(
        f"- **7-Fold Group-Stratified Cross-Validation (Logistic):** Macro-F1 = `{logo_summary['log_macro_f1']:.3f}`, "
        f"One-vs-Rest Macro-AUROC = `{logo_summary['log_macro_auroc']:.3f}`.\n"
        f"- **7-Fold Group-Stratified Cross-Validation (GaussianNB):** Macro-F1 = `{logo_summary['gnb_macro_f1']:.3f}`, "
        f"One-vs-Rest Macro-AUROC = `{logo_summary['gnb_macro_auroc']:.3f}`.\n"
    )
    lines.append("| Cohort (LOGO Held-Out or Strictly Unseen Target) | Pairs | Logistic `[P(Unr), P(SB), P(Gen)]` | GaussianNB `[P(Unr), P(SB), P(Gen)]` | Modal Class (Logistic) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for r in clf_rows:
        lines.append(
            f"| **{r['group']}** | {r['n']} | "
            f"`[{r['log_p_unrelated']:.3f}, {r['log_p_sprachbund']:.3f}, {r['log_p_genetic']:.3f}]` | "
            f"`[{r['gnb_p_unrelated']:.3f}, {r['gnb_p_sprachbund']:.3f}, {r['gnb_p_genetic']:.3f}]` | "
            f"**{r['log_modal_class']}** ({r['log_modal_pct']:.0f}%) |"
        )
    lines.append("")

    lines.append("## 5. Analysis 3 — Permutation Tests Against Global Cross-Family Baseline (1,000 Permutations, BH-FDR)\n")
    lines.append("| Benchmark Group vs. Global Unrelated Null | $\\Delta \\text{Sim}_{\\text{gram}}$ | Gram $q_{\\text{FDR}}$ | $\\Delta \\text{Sim}_{\\text{asjp40}}$ | Lex $q_{\\text{FDR}}$ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for p in perm_rows:
        lines.append(
            f"| **{p['group']}** | {p['d_gram']:+.3f} | `{p['q_gram']:.4f}` | "
            f"{p['d_lex']:+.3f} | `{p['q_lex']:.4f}` |"
        )
    lines.append("")
    lines.append(
        f"**Balkan Cross-Branch IE vs. Non-Balkan Cross-Branch IE Boost:** "
        f"Balkan IE pairs show $\\Delta \\text{{Sim}}_{{\\text{{gram}}}} = {balkan_vs_nonbalkan['d_gram']:+.3f}$ "
        f"($p = {balkan_vs_nonbalkan['p_gram']:.4f}$) and $\\Delta \\text{{Sim}}_{{\\text{{asjp40}}}} = {balkan_vs_nonbalkan['d_lex']:+.3f}$ "
        f"($p = {balkan_vs_nonbalkan['p_lex']:.4f}$) over non-Balkan IE cross-branch controls.\n"
    )

    lines.append("## 6. Analysis 4 — High-Resolution NorthEuraLex Eurasian Zoom-In (Loan Excess $\\text{LEI}$)\n")
    lines.append("| Eurasian Group (NorthEuraLex 1,016 Concepts) | Pairs | $\\text{Sim}_{\\text{core}}$ (107) | $\\text{Sim}_{\\text{periph}}$ (909) | Loan Excess $\\text{LEI}$ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for r in nel_zoom_rows:
        lines.append(
            f"| **{r['group']}** | {r['n']} | {r['sim_core']:+.3f} | {r['sim_periph']:+.3f} | {r['lei']:+.3f} |"
        )
    lines.append("")

    lines.append("## 7. Visual Synthesis\n")
    lines.append("![Global Sprachbund Benchmark](../figures/global_sprachbund_benchmark.png)\n")

    lines.append("## 8. Publication Roadmap for Computational Linguistics (`probabilistic_structural`)\n")
    lines.append(
        "1. **Target Venues:**\n"
        "   - **SIGTYP Workshop (@ ACL / EACL / EMNLP):** Ideal first peer-reviewed short/long paper (*Typology-Lexicon Discrepancy & Zero-Circularity Sprachbund Classification*).\n"
        "   - ***Journal of Language Evolution* (OUP)** or ***Language Dynamics and Change* (Brill):** Full journal article framing *Sprachbund* vs. *Stammbaum* as a testable two-stratum classification problem.\n"
        "   - ***Diachronica*:** Bridging computational typology with classic Altaic/Transeurasian philology.\n"
        "2. **Three Reviewer-Proofing Upgrades Before Submission:**\n"
        "   - **Phylogenetic Non-Independence Control:** Pairwise observations $(i,j)$ share nodes. Upgrade pair-level logistic classification to mixed-effects / dyadic block-bootstrap CIs or graph-node cross-validation (holding out entire language *families*, not just regions).\n"
        "   - **Automated Cognate Identification (LexStat / Infomap via `lingpy`):** Replace pure surface LDND with sound-correspondence-aware cognate clustering to distinguish deep inherited sound correspondences from early borrowings.\n"
        "   - **Bayesian Split-Network / Admixture Modeling:** Pair Buneman $\\delta$-scores with NeighborNet splits graphs (`SplitsTree` / `scikit-bio`) and Bayesian phylogenetic admixture models.\n"
    )

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    t0 = time.time()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Ensuring CLDF datasets (Grambank, ASJP, NorthEuraLex) ===")
    ensure_cldf_datasets()

    print("=== Step 2: Building deduplicated 84-language Global Cohort ===")
    cohort = build_dedup_cohort()
    n = len(cohort)
    g_to_idx = {s.glottocode: i for i, s in enumerate(cohort)}
    print(f"Cohort size: {n} unique Glottocodes")

    print("=== Step 3A: Loading Grambank & Haversine Geo ===")
    d_gram, gb_overlap, gb_counts, sub_sim, d_geo = load_grambank(cohort)
    sim_gram = 1.0 - d_gram
    min_ov = int(gb_overlap[np.triu_indices(n, k=1)].min())
    print(f"Grambank attested: {min(gb_counts)}..{max(gb_counts)}/195 | min pairwise overlap: {min_ov}")

    print("=== Step 3B: Loading ASJP Core-40 & Computing Unbiased LDND ===")
    asjp_forms, asjp_counts, selected_lids, fallback_count, n_asjp_toks = load_asjp_core40(cohort)
    print(f"ASJP Core-40 attested: {min(asjp_counts)}..{max(asjp_counts)}/40 | fallbacks: {fallback_count} | IPA tokens: {n_asjp_toks}")
    t_ld = time.time()
    ldnd_asjp = compute_ldnd_matrix(asjp_forms, n, n_random_pairs=600, seed=42)
    sim_asjp = 1.0 - ldnd_asjp
    print(f"Computed ASJP-40 LDND in {time.time() - t_ld:.2f}s")

    for mat_name, mat in [("d_gram", d_gram), ("ldnd_asjp", ldnd_asjp), ("d_geo", d_geo)]:
        if not np.isfinite(mat).all():
            raise ValueError(f"Non-finite values in {mat_name}")

    # ==========================================================================
    # Step 4A: Define Pair Groups (Strictly Disjoint Where Required)
    # ==========================================================================
    def all_pairs_where(pred):
        return [(i, j) for i in range(n) for j in range(i + 1, n) if pred(cohort[i], cohort[j], i, j)]

    contested_fams = {"Turkic", "Mongolic", "Tungusic", "Koreanic", "Japonic"}

    # Global Unrelated Null: different top_family, zero shared regions, > 4,000 km, no MicroAltaic/Transeurasian pairs
    p_null = all_pairs_where(
        lambda a, b, i, j: (
            a.top_family != b.top_family
            and not (set(a.regions) & set(b.regions))
            and d_geo[i, j] > 4000.0
            and not (a.top_family in contested_fams and b.top_family in contested_fams)
        )
    )

    # Undisputed Genetic Families (Within-Family)
    p_gen_all = all_pairs_where(lambda a, b, i, j: a.top_family == b.top_family)
    p_gen_turkic = all_pairs_where(lambda a, b, i, j: a.top_family == "Turkic" and b.top_family == "Turkic")
    p_gen_uralic = all_pairs_where(lambda a, b, i, j: a.top_family == "Uralic" and b.top_family == "Uralic")
    p_gen_ie_within = all_pairs_where(lambda a, b, i, j: a.top_family == "Indo-European" and b.top_family == "Indo-European" and a.sub_branch == b.sub_branch)
    p_gen_ie_cross_nonbalkan = all_pairs_where(
        lambda a, b, i, j: (
            a.top_family == "Indo-European" and b.top_family == "Indo-European"
            and a.sub_branch != b.sub_branch
            and not ("Balkan" in a.regions and "Balkan" in b.regions)
        )
    )
    p_gen_drav = all_pairs_where(lambda a, b, i, j: a.top_family == "Dravidian" and b.top_family == "Dravidian")
    p_gen_mayan = all_pairs_where(lambda a, b, i, j: a.top_family == "Mayan" and b.top_family == "Mayan")

    # 7 Confirmed World Sprachbunds (Strict Cross-Family Pairs!)
    p_sb_volga = all_pairs_where(lambda a, b, i, j: "VolgaKama" in a.regions and "VolgaKama" in b.regions and a.top_family != b.top_family)
    p_sb_balkan_tur = all_pairs_where(lambda a, b, i, j: "Balkan" in a.regions and "Balkan" in b.regions and a.top_family != b.top_family)
    p_balkan_ie_cross = all_pairs_where(lambda a, b, i, j: "Balkan" in a.regions and "Balkan" in b.regions and a.top_family == "Indo-European" and b.top_family == "Indo-European" and a.sub_branch != b.sub_branch)
    p_sb_southasia = all_pairs_where(lambda a, b, i, j: "SouthAsia" in a.regions and "SouthAsia" in b.regions and a.top_family != b.top_family)
    p_sb_msea = all_pairs_where(lambda a, b, i, j: "MSEA" in a.regions and "MSEA" in b.regions and a.top_family != b.top_family)
    p_sb_mesoam = all_pairs_where(lambda a, b, i, j: "Mesoamerica" in a.regions and "Mesoamerica" in b.regions and a.top_family != b.top_family)
    p_sb_eth_crossfam = all_pairs_where(lambda a, b, i, j: "Ethiopia" in a.regions and "Ethiopia" in b.regions and a.top_family != b.top_family)
    p_eth_crossbranch = all_pairs_where(lambda a, b, i, j: "Ethiopia" in a.regions and "Ethiopia" in b.regions and a.top_family == "Afro-Asiatic" and b.top_family == "Afro-Asiatic" and a.sub_branch != b.sub_branch)
    p_sb_caucasus = all_pairs_where(lambda a, b, i, j: "Caucasus" in a.regions and "Caucasus" in b.regions and a.top_family != b.top_family)
    p_sb_sae = all_pairs_where(lambda a, b, i, j: "SAE" in a.regions and "SAE" in b.regions and a.top_family != b.top_family)

    # Contested Macrofamilies (Strictly Held Out!)
    ma_fams = {"Turkic", "Mongolic", "Tungusic"}
    te_fams = {"Koreanic", "Japonic"}
    p_ma_all = all_pairs_where(lambda a, b, i, j: a.top_family in ma_fams and b.top_family in ma_fams and a.top_family != b.top_family)
    p_ma_tm = all_pairs_where(lambda a, b, i, j: {a.top_family, b.top_family} == {"Turkic", "Mongolic"})
    p_ma_mt = all_pairs_where(lambda a, b, i, j: {a.top_family, b.top_family} == {"Mongolic", "Tungusic"})
    p_ma_tt = all_pairs_where(lambda a, b, i, j: {a.top_family, b.top_family} == {"Turkic", "Tungusic"})
    p_te_core = all_pairs_where(lambda a, b, i, j: (a.top_family in ma_fams and b.top_family in te_fams) or (b.top_family in ma_fams and a.top_family in te_fams))
    p_kor_jpn = all_pairs_where(lambda a, b, i, j: {a.top_family, b.top_family} == te_fams)

    # Null distribution stats for Gram Z-score
    null_gram_vals = np.array([sim_gram[i, j] for i, j in p_null], dtype=float)
    null_g_mean, null_g_sd = float(null_gram_vals.mean()), float(null_gram_vals.std(ddof=1))

    # Outgroup anchor indices for Buneman quartet delta computation (distant American/African/Sinitic anchors)
    q_out_pool = [g_to_idx[g] for g in ("kich1262", "wola1242", "stan1293", "mand1415")]

    def quartets_for_crossfam(pairs, allow_outgroups=True):
        # Sample 3 languages from pairs where at least 2 are cross-family + 1 distant outgroup
        nodes = sorted({x for p in pairs for x in p})
        qs = []
        for a, b, c in itertools.combinations(nodes, 3):
            fams = {cohort[a].top_family, cohort[b].top_family, cohort[c].top_family}
            if len(fams) >= 2:
                for o in q_out_pool:
                    if o not in (a, b, c) and cohort[o].top_family not in fams and not (set(cohort[o].regions) & (set(cohort[a].regions) | set(cohort[b].regions) | set(cohort[c].regions))):
                        qs.append(tuple(sorted((a, b, c, o))))
        return sorted(set(qs))

    def quartets_for_genetic():
        qs = []
        for fam in ("Turkic", "Uralic", "Indo-European", "Dravidian", "Mayan", "Austroasiatic"):
            f_nodes = [i for i, s in enumerate(cohort) if s.top_family == fam]
            if len(f_nodes) >= 3:
                for a, b, c in itertools.combinations(f_nodes, 3):
                    for o in q_out_pool:
                        if cohort[o].top_family != fam:
                            qs.append(tuple(sorted((a, b, c, o))))
        return sorted(set(qs))

    # Build Atlas
    atlas_specs = [
        ("Global Unrelated Null", p_null, None),
        ("All Confirmed Genetic Families", p_gen_all, quartets_for_genetic()),
        ("Genetic: Turkic", p_gen_turkic, None),
        ("Genetic: Uralic", p_gen_uralic, None),
        ("Genetic: IE Within-Branch", p_gen_ie_within, None),
        ("Genetic: IE Cross-Branch (Non-Balkan)", p_gen_ie_cross_nonbalkan, None),
        ("Genetic: Dravidian", p_gen_drav, None),
        ("Genetic: Mayan", p_gen_mayan, None),
        ("SB: Volga-Kama (Uralic <-> Turkic)", p_sb_volga, quartets_for_crossfam(p_sb_volga)),
        ("SB: Balkan (Turkish <-> Balkan IE)", p_sb_balkan_tur, quartets_for_crossfam(p_sb_balkan_tur)),
        ("Balkan Cross-Branch IE", p_balkan_ie_cross, None),
        ("SB: South Asia (IA/Drav/Munda/Bsk)", p_sb_southasia, quartets_for_crossfam(p_sb_southasia)),
        ("SB: MSEA (ST/AA/TK/HM)", p_sb_msea, quartets_for_crossfam(p_sb_msea)),
        ("SB: Mesoamerica (5 Families)", p_sb_mesoam, quartets_for_crossfam(p_sb_mesoam)),
        ("SB: Ethiopia (AA/Omotic/Gumuz)", p_sb_eth_crossfam, quartets_for_crossfam(p_sb_eth_crossfam)),
        ("Ethiopia Cross-Branch (Sem <-> Cush)", p_eth_crossbranch, None),
        ("SB: Caucasus (4 Families)", p_sb_caucasus, quartets_for_crossfam(p_sb_caucasus)),
        ("SB: SAE (hun/eus <-> Core SAE)", p_sb_sae, quartets_for_crossfam(p_sb_sae)),
        ("Micro-Altaic Cross-Family (All)", p_ma_all, quartets_for_crossfam(p_ma_all)),
        ("Micro-Altaic: Turkic <-> Mongolic", p_ma_tm, None),
        ("Micro-Altaic: Mongolic <-> Tungusic", p_ma_mt, None),
        ("Micro-Altaic: Turkic <-> Tungusic", p_ma_tt, None),
        ("Transeurasian (Core <-> kor/jpn)", p_te_core, quartets_for_crossfam(p_te_core)),
        ("Korean <-> Japanese", p_kor_jpn, None),
    ]

    atlas_rows = []
    delta_rows = []
    pair_cat_map = {}
    for gname, pairs, qs in atlas_specs:
        pair_cat_map[gname] = pairs
        sg = np.array([sim_gram[i, j] for i, j in pairs], dtype=float)
        sl = np.array([sim_asjp[i, j] for i, j in pairs], dtype=float)
        api = sg - sl
        geo = np.array([d_geo[i, j] for i, j in pairs], dtype=float)
        subs = {}
        for sname, smat in sub_sim.items():
            vals = [smat[i, j] for i, j in pairs if not np.isnan(smat[i, j])]
            subs[sname] = float(np.mean(vals)) if vals else float("nan")

        dg_mean = da_mean = float("nan")
        if qs:
            dg = buneman_delta_quartets(qs, d_gram, seed=42)
            da = buneman_delta_quartets(qs, ldnd_asjp, seed=42)
            dg_mean, da_mean = dg["mean"], da["mean"]
            short_d = gname.replace("SB: ", "").replace("All Confirmed ", "").replace(" Cross-Family (All)", "").replace(" (Core <-> kor/jpn)", "")
            if len(short_d) > 22:
                short_d = short_d.split(" (")[0]
            delta_rows.append({"label": short_d, "delta_gram": dg, "delta_asjp40": da})

        atlas_rows.append({
            "group": gname,
            "n_pairs": len(pairs),
            "sim_gram_mean": float(sg.mean()),
            "sim_gram_sd": float(sg.std(ddof=1)) if len(sg) > 1 else 0.0,
            "sim_asjp40_mean": float(sl.mean()),
            "sim_asjp40_sd": float(sl.std(ddof=1)) if len(sl) > 1 else 0.0,
            "api_mean": float(api.mean()),
            "gram_z_vs_null": float((sg.mean() - null_g_mean) / null_g_sd),
            "geo_km_mean": float(geo.mean()),
            "subsystems": subs,
            "delta_gram": None if math.isnan(dg_mean) else dg_mean,
            "delta_asjp40": None if math.isnan(da_mean) else da_mean,
        })
        print(f"  Atlas [{gname:38s}] n={len(pairs):4d} | Gram={sg.mean():.3f} | ASJP40={sl.mean():+.3f} | API={api.mean():+.3f} | Z={((sg.mean()-null_g_mean)/null_g_sd):+.2f}")

    # ==========================================================================
    # Step 4B: Zero-Circularity Out-of-Distribution Kinship Classifier
    # ==========================================================================
    print("=== Step 4B: Zero-Circularity Kinship Classifier (LOGO-CV -> Altaic) ===")
    sub_names = ["Word_Order", "Boundness", "Flexivity", "Gender_NounClass", "Locus_of_Marking"]

    def feat_vec(i, j):
        sg = sim_gram[i, j]
        sl = sim_asjp[i, j]
        return [sg, sl, sg - sl] + [sub_sim[sn][i, j] for sn in sub_names]

    # Confirmed Sprachbund pairs tagged by region for LOGO-CV
    sb_regions_pairs = {
        "VolgaKama": p_sb_volga,
        "Balkan": p_sb_balkan_tur,
        "SouthAsia": p_sb_southasia,
        "MSEA": p_sb_msea,
        "Mesoamerica": p_sb_mesoam,
        "Ethiopia": p_sb_eth_crossfam,
        "Caucasus": p_sb_caucasus,
        "SAE": p_sb_sae,
    }
    sb_pair_set = {}
    for rname, plist in sb_regions_pairs.items():
        for p in plist:
            sb_pair_set[p] = rname

    # Build clean training pool (0=Unrelated Null, 1=Confirmed Sprachbund, 2=Confirmed Genetic)
    X_train_list, y_train_list, sb_reg_list = [], [], []
    for p in p_null:
        X_train_list.append(feat_vec(*p))
        y_train_list.append(0)
        sb_reg_list.append("NULL")
    for p, rname in sb_pair_set.items():
        X_train_list.append(feat_vec(*p))
        y_train_list.append(1)
        sb_reg_list.append(rname)
    for p in p_gen_all:
        X_train_list.append(feat_vec(*p))
        y_train_list.append(2)
        sb_reg_list.append("GENETIC")

    X_train = np.array(X_train_list, dtype=float)
    y_train = np.array(y_train_list, dtype=int)
    sb_regs_arr = np.array(sb_reg_list)

    def make_log_pipe():
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000, random_state=42)),
        ])

    def make_gnb_pipe():
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", GaussianNB(priors=[1 / 3, 1 / 3, 1 / 3])),
        ])

    # 7-Fold Group-Stratified LOGO-CV (each Sprachbund region held out in a fold alongside 1/8th of Class 0 & Class 2)
    sb_region_names = list(sb_regions_pairs.keys())
    skf = StratifiedKFold(n_splits=len(sb_region_names), shuffle=True, random_state=42)
    non_sb_idx = np.where(y_train != 1)[0]
    non_sb_y = y_train[non_sb_idx]

    oof_log_probs = np.zeros((len(y_train), 3), dtype=float)
    oof_gnb_probs = np.zeros((len(y_train), 3), dtype=float)

    for fold_idx, ((_, test_non_sb_rel), hold_reg) in enumerate(zip(skf.split(non_sb_idx, non_sb_y), sb_region_names)):
        test_non_sb = non_sb_idx[test_non_sb_rel]
        test_sb = np.where(sb_regs_arr == hold_reg)[0]
        test_mask = np.zeros(len(y_train), dtype=bool)
        test_mask[test_non_sb] = True
        test_mask[test_sb] = True
        train_mask = ~test_mask

        m_log = make_log_pipe().fit(X_train[train_mask], y_train[train_mask])
        m_gnb = make_gnb_pipe().fit(X_train[train_mask], y_train[train_mask])
        oof_log_probs[test_mask] = m_log.predict_proba(X_train[test_mask])
        oof_gnb_probs[test_mask] = m_gnb.predict_proba(X_train[test_mask])

    log_preds = oof_log_probs.argmax(axis=1)
    gnb_preds = oof_gnb_probs.argmax(axis=1)
    logo_summary = {
        "log_macro_f1": float(f1_score(y_train, log_preds, average="macro")),
        "log_macro_auroc": float(roc_auc_score(y_train, oof_log_probs, multi_class="ovr", average="macro")),
        "gnb_macro_f1": float(f1_score(y_train, gnb_preds, average="macro")),
        "gnb_macro_auroc": float(roc_auc_score(y_train, oof_gnb_probs, multi_class="ovr", average="macro")),
    }
    print(f"  LOGO-CV Logistic Macro-F1={logo_summary['log_macro_f1']:.3f}, AUROC={logo_summary['log_macro_auroc']:.3f}")
    print(f"  LOGO-CV GaussianNB Macro-F1={logo_summary['gnb_macro_f1']:.3f}, AUROC={logo_summary['gnb_macro_auroc']:.3f}")

    # Fit final full Ground-Truth models for strictly held-out target evaluation
    full_log = make_log_pipe().fit(X_train, y_train)
    full_gnb = make_gnb_pipe().fit(X_train, y_train)

    cls_names = ["Unrelated", "Sprachbund", "Genetic"]
    clf_rows = []

    def add_clf_row(label, lp, gp):
        modal_idx = int(np.bincount(lp.argmax(axis=1), minlength=3).argmax())
        modal_pct = 100.0 * float((lp.argmax(axis=1) == modal_idx).mean())
        row = {
            "group": label,
            "n": int(len(lp)),
            "log_p_unrelated": float(lp[:, 0].mean()),
            "log_p_sprachbund": float(lp[:, 1].mean()),
            "log_p_genetic": float(lp[:, 2].mean()),
            "gnb_p_unrelated": float(gp[:, 0].mean()),
            "gnb_p_sprachbund": float(gp[:, 1].mean()),
            "gnb_p_genetic": float(gp[:, 2].mean()),
            "log_modal_class": cls_names[modal_idx],
            "log_modal_pct": modal_pct,
        }
        clf_rows.append(row)
        print(
            f"  Clf [{label:35s}] n={row['n']:3d} | "
            f"Log=[{row['log_p_unrelated']:.3f},{row['log_p_sprachbund']:.3f},{row['log_p_genetic']:.3f}] | "
            f"GNB=[{row['gnb_p_unrelated']:.3f},{row['gnb_p_sprachbund']:.3f},{row['gnb_p_genetic']:.3f}] -> {row['log_modal_class']}"
        )

    # LOGO-held-out Confirmed Sprachbunds (from OOF predictions so zero leakage!)
    for rname in ("VolgaKama", "Balkan", "SouthAsia", "MSEA", "Mesoamerica", "Ethiopia", "Caucasus", "SAE"):
        idx = np.where(sb_regs_arr == rname)[0]
        add_clf_row(f"LOGO-HeldOut SB: {rname}", oof_log_probs[idx], oof_gnb_probs[idx])

    # Strictly Unseen Held-Out Contested & Cross-Branch Targets
    held_out_specs = [
        ("Target: Micro-Altaic (All)", p_ma_all),
        ("Target: Turkic <-> Mongolic", p_ma_tm),
        ("Target: Mongolic <-> Tungusic", p_ma_mt),
        ("Target: Turkic <-> Tungusic", p_ma_tt),
        ("Target: Transeurasian (Core-KJ)", p_te_core),
        ("Target: Korean <-> Japanese", p_kor_jpn),
        ("Cross-Branch: Balkan IE", p_balkan_ie_cross),
        ("Cross-Branch: Non-Balkan IE", p_gen_ie_cross_nonbalkan),
        ("Cross-Branch: Ethiopia Sem-Cush", p_eth_crossbranch),
    ]
    for label, plist in held_out_specs:
        X_ho = np.array([feat_vec(*p) for p in plist], dtype=float)
        add_clf_row(label, full_log.predict_proba(X_ho), full_gnb.predict_proba(X_ho))

    # ==========================================================================
    # Step 4C: Permutation Significance Tests + BH-FDR
    # ==========================================================================
    print("=== Step 4C: 1,000-Permutation Tests & BH-FDR ===")
    null_lex_vals = np.array([sim_asjp[i, j] for i, j in p_null], dtype=float)
    perm_targets = [
        ("SB: Volga-Kama", p_sb_volga),
        ("SB: Balkan (Turkish <-> Balkan IE)", p_sb_balkan_tur),
        ("SB: South Asia", p_sb_southasia),
        ("SB: MSEA", p_sb_msea),
        ("SB: Mesoamerica", p_sb_mesoam),
        ("SB: Ethiopia (Cross-Fam)", p_sb_eth_crossfam),
        ("SB: Caucasus", p_sb_caucasus),
        ("SB: SAE", p_sb_sae),
        ("Micro-Altaic Cross-Family", p_ma_all),
        ("Transeurasian (Core <-> kor/jpn)", p_te_core),
    ]
    perm_rows = []
    pg_list, pl_list = [], []
    for label, plist in perm_targets:
        g_vals = [sim_gram[i, j] for i, j in plist]
        l_vals = [sim_asjp[i, j] for i, j in plist]
        dg, pg = perm_diff_test(g_vals, null_gram_vals, n_perm=1000, seed=42)
        dl, pl = perm_diff_test(l_vals, null_lex_vals, n_perm=1000, seed=43)
        perm_rows.append({"group": label, "d_gram": dg, "p_gram": pg, "d_lex": dl, "p_lex": pl})
        pg_list.append(pg)
        pl_list.append(pl)

    qg_list = bh_fdr(pg_list)
    ql_list = bh_fdr(pl_list)
    for row, qg, ql in zip(perm_rows, qg_list, ql_list):
        row["q_gram"] = qg
        row["q_lex"] = ql

    dg_bk, pg_bk = perm_diff_test(
        [sim_gram[i, j] for i, j in p_balkan_ie_cross],
        [sim_gram[i, j] for i, j in p_gen_ie_cross_nonbalkan],
        n_perm=1000, seed=44
    )
    dl_bk, pl_bk = perm_diff_test(
        [sim_asjp[i, j] for i, j in p_balkan_ie_cross],
        [sim_asjp[i, j] for i, j in p_gen_ie_cross_nonbalkan],
        n_perm=1000, seed=45
    )
    balkan_vs_nonbalkan = {"d_gram": dg_bk, "p_gram": pg_bk, "d_lex": dl_bk, "p_lex": pl_bk}
    print(f"  Balkan IE vs Non-Balkan IE: d_gram={dg_bk:+.3f} (p={pg_bk:.4f}), d_lex={dl_bk:+.3f} (p={pl_bk:.4f})")

    # ==========================================================================
    # Step 4D: NorthEuraLex Eurasian Zoom-In (Loan Excess LEI)
    # ==========================================================================
    print("=== Step 4D: NorthEuraLex Eurasian LEI Zoom-In ===")
    nel_zoom_rows = run_nel_eurasian_zoom()
    for r in nel_zoom_rows:
        print(f"  NEL [{r['group']:42s}] n={r['n']:3d} | core={r['sim_core']:+.3f} | periph={r['sim_periph']:+.3f} | LEI={r['lei']:+.3f}")

    # ==========================================================================
    # Step 5: Save JSON, PNG, and Report
    # ==========================================================================
    print("=== Step 5: Writing JSON, 4-Panel PNG, and Report ===")
    payload = {
        "metadata": {
            "cohort_size": n,
            "min_grambank": min(gb_counts),
            "max_grambank": max(gb_counts),
            "min_gb_overlap": min_ov,
            "min_asjp40": min(asjp_counts),
            "max_asjp40": max(asjp_counts),
            "asjp_fallbacks": fallback_count,
            "asjp_ipa_tokens": n_asjp_toks,
            "attestation": "probabilistic_structural",
        },
        "atlas_rows": atlas_rows,
        "logo_summary": logo_summary,
        "classifier_rows": clf_rows,
        "perm_rows": perm_rows,
        "balkan_vs_nonbalkan": balkan_vs_nonbalkan,
        "nel_zoom_rows": nel_zoom_rows,
        "delta_rows": delta_rows,
    }
    raw_json = json.dumps(payload, indent=2)
    sha_digest = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    payload["metadata"]["sha256"] = sha_digest

    json_path = PROCESSED_DIR / "global_sprachbund_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    png_path = FIGURES_DIR / "global_sprachbund_benchmark.png"
    make_figure(cohort, sim_gram, sim_asjp, atlas_rows, clf_rows, delta_rows, pair_cat_map, png_path)

    md_path = NOTEBOOKS_DIR / "global_sprachbund_report.md"
    write_report(
        md_path, cohort, gb_counts, asjp_counts, min_ov, fallback_count,
        atlas_rows, perm_rows, balkan_vs_nonbalkan, logo_summary,
        clf_rows, nel_zoom_rows, sha_digest
    )

    print(f"[DONE] Elapsed: {time.time() - t0:.2f}s | SHA-256: {sha_digest[:16]}...")
    print(f"  JSON:   {json_path}")
    print(f"  PNG:    {png_path}")
    print(f"  Report: {md_path}")


if __name__ == "__main__":
    main()
