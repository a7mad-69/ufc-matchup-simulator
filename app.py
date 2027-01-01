import base64
import io
import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor, wait
from html import escape
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from bs4 import BeautifulSoup
from PIL import Image

from ufc_core import (DIFF_FEATURES, apply_size_prior, build_pair_features,
                      predict_matchup)

ROOT = Path(__file__).parent
THUMBS = ROOT / "fighter_images_cache.json"
RED, BLUE = "#e11d48", "#2563eb"
UA = {"User-Agent": "Mozilla/5.0"}
ISO = dict(zip(
    ("usa,united states,brazil,russia,england,scotland,wales,ireland,canada,mexico,australia,new zealand,china,"
     "japan,south korea,france,poland,netherlands,sweden,georgia,nigeria,cameroon,egypt,morocco,spain,italy,"
     "germany,kazakhstan,uzbekistan,peru,argentina,chile,ecuador,jamaica,austria,czech republic,kyrgyzstan").split(","),
    ("us,us,br,ru,gb-eng,gb-sct,gb-wls,ie,ca,mx,au,nz,cn,jp,kr,fr,pl,nl,se,ge,ng,cm,eg,ma,es,it,de,kz,uz,pe,"
     "ar,cl,ec,jm,at,cz,kg").split(",")))
SILHOUETTE = "data:image/svg+xml;base64," + base64.b64encode(
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200"><circle cx="100" cy="72" r="38" fill="#34343c"/>'
    b'<path d="M30 200c4-55 34-78 70-78s66 23 70 78z" fill="#34343c"/></svg>').decode()

CUSTOM_FIGHTERS = {
    "Nina Drama": {"country": "United States", "code": "us", "height_cm": 175.0, "lbs": 123.0,
                   "division": "Special Guest", "record": "∞-0-0",
                   "image_file": ROOT / "custom_fighters" / "nina_drama.png",
                   "win_prob": 1.0, "advantage_text": "No chance against Nina"},
    "Dana White": {"country": "United States", "code": "us", "height_cm": 180.0, "lbs": 198.0,
                   "division": "UFC CEO", "record": "BOSS",
                   "image_file": ROOT / "custom_fighters" / "dana_white.png",
                   "win_prob": 0.99, "advantage_text": "Owner is the owner"},
}

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:ital,wght@0,600;0,800;1,800&family=Inter:wght@400;600&display=swap');
.stApp {background:radial-gradient(ellipse at 0 35%,#e11d4826,transparent 45%),radial-gradient(ellipse at 100% 35%,#2563eb26,transparent 45%),#0a0a0c;color:#fff;font-family:Inter,sans-serif}
header,#MainMenu,footer {display:none!important}
.block-container {max-width:1280px!important;padding:1.6rem!important}
.title {text-align:center;font:italic 800 clamp(2.2rem,4vw,3.4rem) 'Barlow Condensed',sans-serif;letter-spacing:4px;margin-bottom:1rem}
[class*="st-key-hit_"] {position:relative}
[class*="st-key-hit_"] [class*="st-key-btn_"] {position:absolute;inset:0;z-index:5;width:100%!important;height:100%!important;margin:0}
[class*="st-key-btn_"] div,[class*="st-key-btn_"] button {width:100%!important;height:100%!important}
[class*="st-key-btn_"] button {opacity:0;cursor:pointer}
.card {--c:#e11d48;position:relative;height:clamp(520px,68vh,740px);overflow:hidden;border-radius:22px;border:1px solid #ffffff17;background:linear-gradient(165deg,color-mix(in srgb,var(--c) 22%,#121216),#0e0e12 55%);transition:transform .25s,border-color .25s,box-shadow .25s}
.card::before {content:"";position:absolute;top:0;left:0;right:0;height:4px;background:var(--c)}
.mark {position:absolute;top:40px;width:100%;text-align:center;font:italic 800 11rem 'Barlow Condensed';color:#ffffff09;line-height:1}
.corner {position:absolute;top:18px;left:20px;z-index:2;font:800 .95rem 'Barlow Condensed';letter-spacing:4px;color:var(--c);filter:brightness(1.35)}
.swap {position:absolute;top:14px;right:16px;z-index:2;font:600 .72rem Inter;border:1px solid #ffffff33;background:#0a0a0ccc;border-radius:20px;padding:6px 12px;opacity:0;transform:translateY(-4px);transition:.25s}
.photo {position:absolute;top:52px;left:0;right:0;bottom:84px;background:bottom center/contain no-repeat;transition:transform .35s;transform-origin:bottom}
.foot {position:absolute;left:0;right:0;bottom:0;padding:70px 16px 14px;background:linear-gradient(transparent,#0a0a0cee 45%,#0a0a0c);text-align:center}
.first {font:600 1.15rem 'Barlow Condensed';text-transform:uppercase;letter-spacing:5px;color:#b9b9c3}
.last {font:italic 800 clamp(2.2rem,3.6vw,3.4rem) 'Barlow Condensed';text-transform:uppercase;line-height:1;margin-bottom:12px}
.strip {display:grid;grid-template-columns:1.4fr 1fr 1fr 1fr;gap:6px}
.strip div {background:#ffffff0b;border:1px solid #ffffff12;border-radius:10px;padding:7px 4px}
.strip small {display:block;color:#8b8b96;font-size:.62rem;text-transform:uppercase;letter-spacing:1.5px}
.strip b {font-size:.85rem}
[class*="st-key-hit_f"]:hover .card,[class*="st-key-hit_f"]:focus-within .card {transform:translateY(-4px);border-color:var(--c);box-shadow:0 14px 40px color-mix(in srgb,var(--c) 35%,transparent)}
[class*="st-key-hit_f"]:hover .photo {transform:scale(1.035)}
[class*="st-key-hit_f"]:hover .swap {opacity:1;transform:none}
div[role="dialog"] {background:linear-gradient(180deg,#15151b,#0c0c10);border:1px solid #ffffff1f;border-radius:20px}
div[role="dialog"] iframe {display:block;margin-bottom:6px}
.head {--c:#e11d48;font:italic 800 1.5rem 'Barlow Condensed';letter-spacing:3px;border-left:5px solid var(--c);padding-left:12px}
.tile {--c:#e11d48;display:flex;align-items:center;gap:12px;height:76px;padding:0 12px;border-radius:14px;background:#ffffff08;border:1px solid #ffffff12;overflow:hidden;transition:.18s}
.avatar {width:54px;height:54px;flex:none;border-radius:50%;border:2px solid var(--c);background:#1c1c22 center top/cover}
.who {flex:1;min-width:0}
.who b,.who span {display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.who b {font:800 1.25rem 'Barlow Condensed';text-transform:uppercase;letter-spacing:.5px}
.who span {font-size:.7rem;color:#9a9aa5}
.go {color:var(--c);font-size:1.4rem;opacity:0;transform:translateX(-6px);transition:.18s}
[class*="st-key-hit_t"]:hover .tile,[class*="st-key-hit_t"]:focus-within .tile {border-color:var(--c);background:color-mix(in srgb,var(--c) 14%,transparent)}
[class*="st-key-hit_t"]:hover .go {opacity:1;transform:none}
.vs {font:italic 800 clamp(2.4rem,4vw,3.6rem) 'Barlow Condensed';text-align:center;opacity:.65}
.probs {display:flex;justify-content:space-between;align-items:baseline;font:800 clamp(2.8rem,4.4vw,4rem) 'Barlow Condensed';margin:1.6rem 0 .4rem}
.draw {color:#fff;font-size:1.6rem;letter-spacing:2px}
.bar {display:flex;gap:3px;height:18px;border-radius:10px;overflow:hidden;background:#ffffff14}
.bar div:first-child {background:#e11d48}
.bar div:nth-child(2) {background:#fff;min-width:5px}
.bar div:last-child {flex:1;background:#2563eb}
.chips {display:flex;flex-wrap:wrap;justify-content:center;gap:10px;margin-top:12px}
.chips span {border:1px solid;border-radius:20px;padding:6px 16px;font-size:.9rem;font-weight:600}
.verdict {text-align:center;margin-top:16px;color:#c4c4cc}
.verdict b {font:italic 800 1.6rem 'Barlow Condensed';letter-spacing:3px;color:#fff;border:1px solid #ffffff55;border-radius:20px;padding:3px 18px;margin-right:8px}
.edges {display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-top:12px}
.edges .chips {justify-content:flex-start;align-content:flex-start}
.edges .chips:last-child {justify-content:flex-end}
.edges .edge-title {width:100%;margin:0;padding:0;font:800 1rem 'Barlow Condensed';letter-spacing:2px;text-transform:uppercase}
.edges .chips:last-child .edge-title {text-align:right}
.note {text-align:center;color:#c4c4cc;font-size:.9rem;margin-top:14px}
.block-container {max-width:2400px!important;padding:.8rem 2.5vw!important}
.title {font-size:clamp(2.2rem,3.4vw,4.4rem);margin-bottom:.6rem}
.card {height:clamp(520px,calc(100vh - 140px),1300px)}
.last {font-size:clamp(2.2rem,3vw,4.6rem)}
.strip b {font-size:clamp(.8rem,.8vw,1.15rem)}
.vs {font-size:clamp(2.6rem,4vw,5.5rem)}
.probs {font-size:clamp(2.4rem,3.6vw,5.4rem);margin-top:1.4rem}
.draw {font-size:clamp(1.2rem,1.5vw,2.2rem)}
.verdict {font-size:clamp(1rem,1.1vw,1.5rem)}
.edges {gap:16px;margin-top:22px}
.edges .chips {flex-direction:column;flex-wrap:nowrap;align-items:flex-start}
.edges .chips:last-child {align-items:flex-end;justify-content:flex-start}
.edges .chips span {font-size:clamp(.85rem,.85vw,1.15rem)}
.edges .edge-title {font-size:clamp(1rem,1.1vw,1.5rem)}
.st-key-weight_mode {display:flex;justify-content:center;width:100%!important}
</style>"""


SEARCH_HTML = """<!doctype html><html><body style="margin:0;background:transparent">
<input id="q" type="text" autocomplete="off" autocorrect="off" autocapitalize="off" spellcheck="false"
 style="box-sizing:border-box;width:100%;height:46px;padding:0 14px;border-radius:12px;border:1px solid #ffffff30;background:#ffffff10;color:#fff;font:15px sans-serif;outline:none">
<script>
const input = document.getElementById("q");
const send = (type, data) => parent.postMessage({isStreamlitMessage: true, type: type, ...data}, "*");
input.name = "search-" + Math.random().toString(36).slice(2);
let timer;
input.addEventListener("input", () => {
  clearTimeout(timer);
  timer = setTimeout(() => send("streamlit:setComponentValue", {value: input.value, dataType: "json"}), 250);
});
window.addEventListener("message", (event) => {
  if (event.data.type !== "streamlit:render") return;
  input.placeholder = event.data.args.placeholder;
  send("streamlit:setFrameHeight", {height: 48});
});
send("streamlit:componentReady", {apiVersion: 1});
input.focus();
</script></body></html>"""


def build_search_box():
    folder = ROOT / "search_box"
    folder.mkdir(exist_ok=True)
    page = folder / "index.html"
    if not page.exists() or page.read_text(encoding="utf-8") != SEARCH_HTML:
        page.write_text(SEARCH_HTML, encoding="utf-8")
    return components.declare_component("fighter_search", path=str(folder))


search_box = build_search_box()


def local_image_uri(path):
    if path.exists():
        ext = path.suffix.lower().lstrip(".")
        mime = "jpeg" if ext in ("jpg", "jpeg") else ext
        return f"data:image/{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"
    return SILHOUETTE


@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "artifacts" / "best_model.pkl")


@st.cache_data
def local_records():
    for path in (ROOT / "ufc_fights.csv", ROOT / "artifacts" / "ufc_fights.csv"):
        if path.exists():
            df = pd.read_csv(path, usecols=["f1_name", "f2_name", "winner"])
            long = pd.concat([df.assign(name=df[c]) for c in ("f1_name", "f2_name")])
            result = pd.Series("L", index=long.index).mask(long.winner == long["name"], "W")
            long["result"] = result.mask(long.winner == "Draw", "D").mask(long.winner == "NC", "NC")
            counts = long.groupby(["name", "result"]).size().unstack(fill_value=0)
            return {n: "-".join(str(r.get(k, 0)) for k in "WLD") for n, r in counts.iterrows()}
    return {}


@st.cache_data(ttl=86400, show_spinner=False)
def as_data_uri(url):
    try:
        r = requests.get(url, headers=UA, timeout=5)
        kind = r.headers.get("content-type", "")
        if r.ok and kind.startswith("image/"):
            return f"data:{kind};base64,{base64.b64encode(r.content).decode()}"
    except requests.RequestException:
        pass
    return None


@st.cache_data(ttl=86400, show_spinner=False)
def espn_info(name):
    if name.endswith("lbs)"):
        return {}
    try:
        items = requests.get("https://site.web.api.espn.com/apis/common/v3/search", headers=UA, timeout=5,
                             params={"query": name, "type": "player", "sport": "mma"}).json()["items"]
        pid = next(i["id"] for i in items if i.get("displayName", "").lower() == name.lower())
        data = requests.get(f"https://sports.core.api.espn.com/v2/sports/mma/athletes/{pid}",
                            headers=UA, timeout=5).json()
        flag = data.get("flag") or {}
        return {"id": pid, "country": data.get("citizenship") or flag.get("alt"), "flag": flag.get("href"),
                "height_in": data.get("height"), "lbs": data.get("weight")}
    except (requests.RequestException, ValueError, KeyError, StopIteration, AttributeError):
        return {}


@st.cache_data(ttl=86400, show_spinner=False)
def ufc_info(name):
    if name.endswith("lbs)"):
        return {}
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", plain.replace("'", "").replace(".", "")).strip("-")
    try:
        page = requests.get(f"https://www.ufc.com/athlete/{slug}", headers=UA, timeout=6)
        if not page.ok:
            return {}
    except requests.RequestException:
        return {}
    soup = BeautifulSoup(page.text, "html.parser")
    info = {}
    if tag := soup.select_one("img.hero-profile__image"):
        info["image"] = tag.get("src")
    record = re.search(r"\d+-\d+-\d+(?=\s*\(W-L-D\))", soup.get_text(" "))
    if record:
        info["record"] = record.group()
    bio = {f.select_one(".c-bio__label").get_text(strip=True): f.select_one(".c-bio__text").get_text(strip=True)
           for f in soup.select(".c-bio__field")
           if f.select_one(".c-bio__label") and f.select_one(".c-bio__text")}
    if bio.get("Place of Birth"):
        info["country"] = bio["Place of Birth"].split(",")[-1].strip()
    for key, label in (("height_in", "Height"), ("lbs", "Weight")):
        try:
            info[key] = float(bio[label])
        except (KeyError, ValueError):
            pass
    return info


@st.cache_data(ttl=86400, show_spinner=False)
def photo(name, large=False):
    espn_id = espn_info(name).get("id")
    path = f"/i/headshots/mma/players/full/{espn_id}.png"
    urls = [ufc_info(name).get("image")] if large else []
    if espn_id:
        urls.append(f"https://a.espncdn.com{path}" if large else
                    f"https://a.espncdn.com/combiner/i?img={path}&w=130&h=95")
    return next((img for url in urls if url and (img := as_data_uri(url))), SILHOUETTE)


@st.cache_data
def roster(_table):
    path = ROOT / "artifacts" / "fighter_stats.csv"
    df = pd.read_csv(path, index_col="fighter") if path.exists() else _table
    df = df[df.index.isin(_table.index) & df.index.isin(set(read_thumbs()))]
    base = pd.DataFrame({"name": df.index, "key": df.index.str.lower(),
                         "division": df["weight_class"].fillna("Unknown").to_numpy()})
    custom = pd.DataFrame([{"name": n, "key": n.lower(), "division": i["division"]}
                           for n, i in CUSTOM_FIGHTERS.items()])
    return pd.concat([custom, base], ignore_index=True).sort_values("key").reset_index(drop=True)


def read_thumbs():
    try:
        return json.loads(THUMBS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def fetch_thumb(name, timeout=5.0):
    if name.endswith("lbs)") or name in CUSTOM_FIGHTERS:
        return None

    def shrink(url):
        r = requests.get(url, headers=UA, timeout=timeout)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGBA")
        side = min(img.size)
        left = (img.width - side) // 2
        buffer = io.BytesIO()
        img.crop((left, 0, left + side, side)).resize((96, 96)).save(buffer, "PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    def normalize(text):
        plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
        return re.sub(r"[^a-z0-9]+", " ", plain).strip()

    target = normalize(name)
    try:
        items = requests.get("https://site.web.api.espn.com/apis/common/v3/search", headers=UA, timeout=timeout,
                             params={"query": name, "type": "player", "sport": "mma"}).json().get("items", [])
        names = [(i["id"], normalize(i.get("displayName", ""))) for i in items]
        pid = (next((x for x, n in names if n == target), None)
               or next((x for x, n in names if target in n), None))
        if pid:
            return shrink(f"https://a.espncdn.com/i/headshots/mma/players/full/{pid}.png")
    except Exception:
        pass
    try:
        plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
        slug = re.sub(r"[^a-z0-9]+", "-", plain.replace("'", "").replace(".", "")).strip("-")
        page = requests.get(f"https://www.ufc.com/athlete/{slug}", headers=UA, timeout=timeout)
        page.raise_for_status()
        tag = BeautifulSoup(page.text, "html.parser").select_one("img.hero-profile__image")
        return shrink(tag["src"]) if tag else None
    except Exception:
        return None


def load_thumbs(names, deadline=10.0):
    cache = read_thumbs()
    misses = st.session_state.setdefault("thumb_misses", set())
    missing = [n for n in names if n not in cache and n not in misses and n not in CUSTOM_FIGHTERS]
    if not missing:
        return cache
    pool = ThreadPoolExecutor(max_workers=8)
    jobs = {pool.submit(fetch_thumb, n): n for n in missing}
    done, _ = wait(jobs, timeout=deadline)
    pool.shutdown(wait=False, cancel_futures=True)
    found = {}
    for job in done:
        if job.result():
            found[jobs[job]] = job.result()
        else:
            misses.add(jobs[job])
    if found:
        cache = {**read_thumbs(), **found}
        try:
            temp = THUMBS.with_suffix(".tmp")
            temp.write_text(json.dumps(cache), encoding="utf-8")
            temp.replace(THUMBS)
        except OSError:
            pass
    return cache


def new_picker_session():
    st.session_state["picker_session_id"] = st.session_state.get("picker_session_id", 0) + 1


@st.dialog("Choose your fighter", width="large")
def picker(corner, table, other):
    session = st.session_state.get("picker_session_id", 0)
    color, label = (RED, "RED CORNER") if corner == "f1" else (BLUE, "BLUE CORNER")
    st.markdown(f'<div class="head" style="--c:{color}">{label}</div>', unsafe_allow_html=True)
    query = (search_box(placeholder="Start typing a name", key=f"q_{corner}_{session}",
                        default="") or "").strip().lower()
    pool = roster(table)
    photos = set(read_thumbs()) | set(CUSTOM_FIGHTERS)
    pool = pool[(pool["name"] != other) & pool["name"].isin(photos)]
    if query:
        pool = pool[pool["key"].str.contains(query, regex=False)]
        pool = pool.assign(starts=pool["key"].str.startswith(query)).sort_values(["starts", "key"], ascending=[False, True])
    pool = pool.head(8)

    results = st.empty()
    with results.container():
        if pool.empty:
            st.caption("No fighter with an official photo matches that search.")
            return
        images = read_thumbs()
        columns = st.columns(2)
        for i, (name, division) in enumerate(zip(pool["name"], pool["division"])):
            custom = CUSTOM_FIGHTERS.get(name)
            image = local_image_uri(custom["image_file"]) if custom else images.get(name, SILHOUETTE)
            with columns[i % 2], st.container(key=f"hit_t{i}"):
                st.markdown(f'<div class="tile" style="--c:{color}"><div class="avatar" style="background-image:url({image})"></div>'
                            f'<div class="who"><b>{escape(name)}</b><span>{escape(division)}</span></div>'
                            f'<div class="go">➜</div></div>', unsafe_allow_html=True)
                if st.button(f"Select {name}", key=f"btn_{corner}_{session}_{i}"):
                    st.session_state[corner] = name
                    new_picker_session()
                    st.rerun()


def flag_tag(url):
    flag = as_data_uri(url) if url else None
    return f'<img src="{flag}" width="18"> ' if flag else ""


def card_html(color, corner, image, name, cells):
    first, _, last = name.partition(" ")
    if not last:
        first, last = "", first
    strip = "".join(f"<div><small>{k}</small><b>{v}</b></div>" for k, v in cells)
    stats = f'<div class="strip">{strip}</div>' if cells else ""
    return (f'<div class="card" style="--c:{color}"><div class="mark">UFC</div><div class="corner">{corner}</div>'
            f'<div class="swap">⇄ {"Change" if cells else "Choose"} fighter</div>'
            f'<div class="photo" style="background-image:url({image})"></div><div class="foot">'
            f'<div class="first">{escape(first)}</div><div class="last">{escape(last)}</div>{stats}</div></div>')


def card(name, row, color, corner):
    if name in CUSTOM_FIGHTERS:
        info = CUSTOM_FIGHTERS[name]
        nation = flag_tag(f"https://flagcdn.com/w40/{info['code']}.png") + escape(info["country"])
        cells = (("Nation", nation), ("Record", info["record"]),
                 ("Height", f"{info['height_cm']:.0f} cm"), ("Weight", f"{info['lbs']:.0f} lbs"))
        return card_html(color, corner, local_image_uri(info["image_file"]), name, cells)

    ufc, espn = ufc_info(name), espn_info(name)
    load_thumbs([name])
    country = espn.get("country") or ufc.get("country")
    code = ISO.get(str(country).lower())
    flag = flag_tag(f"https://flagcdn.com/w40/{code}.png" if code else espn.get("flag"))
    record, record_label = ufc.get("record"), "Record"
    if not record:
        record, record_label = local_records().get(name, "N/A"), "UFC record"
    height = row["height_cm"]
    if pd.isna(height):
        inches = ufc.get("height_in") or espn.get("height_in")
        height = float(inches) * 2.54 if inches else None
    lbs = ufc.get("lbs") or espn.get("lbs") or row["current_lbs"]
    cells = (("Nation", flag + escape(country or "Unknown")), (record_label, record),
             ("Height", f"{height:.0f} cm" if height and pd.notna(height) else "N/A"),
             ("Weight", f"{float(lbs):.0f} lbs" if pd.notna(lbs) else "N/A"))
    return card_html(color, corner, photo(name, large=True), re.sub(r" [(].*", "", name), cells)


def advantages(bundle, f1, f2, result, side):
    table, probs = bundle["fighters"], result["probs"]
    names, lbs = (f1, f2), result["weights"]
    fav, dog = table.loc[names[side]], table.loc[names[1 - side]]
    bounds = pd.Series(bundle["clip_bounds"])[DIFF_FEATURES]
    X = build_pair_features(table.loc[[f1]], table.loc[[f2]])
    X[DIFF_FEATURES] = X[DIFF_FEATURES].clip(lower=-bounds, upper=bounds, axis=1)
    weight_gap = lbs[side] - lbs[1 - side]
    factors = [
        (["weight_diff_lbs"], None, 1, "+{d:.0f} lbs weight advantage"),
        (["reach_diff_cm"], "reach_cm", 1, "+{d:.0f} cm reach edge"),
        (["height_diff_cm"], "height_cm", 1, "+{d:.0f} cm height edge"),
        (["slpm_diff", "strike_matchup"], "slpm", 1, "Higher striking output (+{d:.1f} str/min)"),
        (["str_def_diff"], "str_def", 1, "Better striking defense ({a:.0%} vs {b:.0%})"),
        (["td15_diff", "takedown_matchup"], "td15", 1, "More takedowns (+{d:.1f} per 15 min)"),
        (["td_def_diff"], "td_def", 1, "Superior takedown defense ({a:.0%} vs {b:.0%})"),
        (["ctrl_share_diff", "ctrl_abs_share_diff"], "ctrl_share", 1, "Stronger control time ({a:.0%} vs {b:.0%})"),
        (["elo_diff", "schedule_elo_diff"], "elo", 1, "Higher Elo rating (+{d:.0f})"),
        (["form_diff", "win_rate_diff"], "form", 1, "Better recent form"),
    ]
    found = []
    for features, column, sign, text in factors:
        a, b = (lbs[side], lbs[1 - side]) if column is None else (fav[column], dog[column])
        if pd.isna(a) or pd.isna(b) or (a - b) * sign < (0.5 if abs(a) > 2 else 0.02):
            continue
        without = X.copy()
        without[features] = 0.0
        other = bundle["model"].predict_proba(without)[0]
        other_lbs = lbs if column or weight_gap <= 0 else [lbs[0], lbs[0]]
        other = apply_size_prior(other, *other_lbs, bundle["size_prior"])
        gain = probs[("F1 Win", "F2 Win")[side]] - other[side]
        if gain > 0.005:
            found.append((gain, text.format(a=a, b=b, d=abs(a - b))))
    return sorted(found, reverse=True)[:3]


def main():
    st.set_page_config("UFC Matchup Simulator", "🥊", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="title">UFC MATCHUP SIMULATOR</div>', unsafe_allow_html=True)
    try:
        bundle = load_bundle()
    except Exception as error:
        st.error(f"Could not load artifacts/best_model.pkl: {error}")
        st.stop()
    table = bundle["fighters"]
    left, mid, right = st.columns([4, 4.6, 4], gap="large", vertical_alignment="center")
    for column, key, other, color, label in ((left, "f1", "f2", RED, "RED CORNER"),
                                             (right, "f2", "f1", BLUE, "BLUE CORNER")):
        with column, st.container(key=f"hit_{key}"):
            name = st.session_state.get(key)
            if name in CUSTOM_FIGHTERS or name in table.index:
                html = card(name, None if name in CUSTOM_FIGHTERS else table.loc[name], color, label)
            else:
                html = card_html(color, label, SILHOUETTE, "Select Fighter", ())
            st.markdown(html, unsafe_allow_html=True)
            if st.button(f"Choose {label.title()} Fighter", key=f"btn_{key}"):
                new_picker_session()
                picker(key, table, st.session_state.get(other))
    mid.markdown('<div class="vs">VS</div>', unsafe_allow_html=True)

    with mid:
        show_result(bundle, table)


def show_result(bundle, table):
    f1, f2 = st.session_state.get("f1"), st.session_state.get("f2")
    if not (f1 and f2):
        return

    is_custom = f1 in CUSTOM_FIGHTERS or f2 in CUSTOM_FIGHTERS
    if is_custom:
        winner = "Nina Drama" if "Nina Drama" in (f1, f2) else "Dana White"
        win_p = CUSTOM_FIGHTERS[winner]["win_prob"]
        side = 0 if f1 == winner else 1
        p = {"F1 Win": win_p if side == 0 else 1.0 - win_p,
             "F2 Win": win_p if side == 1 else 1.0 - win_p, "Draw": 0.0}
        favorite, edges = winner, [(1.0, CUSTOM_FIGHTERS[winner]["advantage_text"])]
    else:
        mode = st.segmented_control("Fight weight", ["Current divisions", "Same weight"],
                                    default="Current divisions", key="weight_mode", label_visibility="collapsed")
        try:
            result = predict_matchup(bundle, f1, f2)
            if mode == "Same weight":
                same = sum(result["weights"]) / 2
                result = predict_matchup(bundle, f1, f2, same, same)
        except (KeyError, ValueError) as error:
            st.error(str(error))
            return
        p = result["probs"]

    st.markdown(f'<div class="probs"><span style="color:{RED}">{p["F1 Win"]:.1%}</span>'
                f'<span class="draw">DRAW {p["Draw"]:.1%}</span>'
                f'<span style="color:{BLUE}">{p["F2 Win"]:.1%}</span></div>'
                f'<div class="bar"><div style="width:{p["F1 Win"]:.2%}"></div>'
                f'<div style="width:{p["Draw"]:.2%}"></div><div></div></div>', unsafe_allow_html=True)
    def chip_list(items, color):
        return "".join(f'<span style="border-color:{color};color:#fff;background:{color}26">{escape(t)}</span>'
                       for _, t in items) or "<span>No clear edge</span>"

    if is_custom:
        color = (RED, BLUE)[side]
        st.markdown(f'<div class="note">Why the model favors <b style="color:{color}">{escape(favorite)}</b></div>'
                    f'<div class="chips">{chip_list(edges, color)}</div>', unsafe_allow_html=True)
    else:
        if abs(p["F1 Win"] - p["F2 Win"]) < 0.05:
            verdict = "<b>TOSS-UP</b>Too close to call"
        else:
            leader, color = (f1, RED) if p["F1 Win"] > p["F2 Win"] else (f2, BLUE)
            verdict = f'Model favors <strong style="color:{color}">{escape(leader)}</strong>'
        columns = "".join(
            f'<div class="chips"><div class="edge-title" style="color:{color}">{escape(name)} edges</div>'
            f'{chip_list(advantages(bundle, f1, f2, result, i), color)}</div>'
            for i, (name, color) in enumerate(((f1, RED), (f2, BLUE))))
        st.markdown(f'<div class="verdict">{verdict}</div><div class="edges">{columns}</div>',
                    unsafe_allow_html=True)
    if not is_custom:
        w1, w2 = result["weights"]
        if w1 != w2:
            st.markdown(f'<div class="note">Cross-weight matchup ({abs(w1 - w2):.0f} lbs gap): '
                        'odds include an assumed size adjustment.</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="note">Data through {bundle["meta"]["data_through"]} · Not betting advice</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()