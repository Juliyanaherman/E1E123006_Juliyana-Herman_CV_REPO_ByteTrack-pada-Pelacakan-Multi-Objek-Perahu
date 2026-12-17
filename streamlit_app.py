import base64, json, tempfile, time, uuid
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

import engine
from core.bytetrack_core import DEFAULT_TRK

st.set_page_config(page_title="BOAT TRACKING", page_icon="⛵", layout="wide", initial_sidebar_state="collapsed")
WORK = Path(tempfile.gettempdir()) / "boat_tracking"; WORK.mkdir(exist_ok=True)
MAX_MB = 200
PAGES = ["Beranda", "Deteksi & Tracking", "Analisis", "Model", "Tentang"]

# ------------------------------------------------------------------ gaya (dark maritime, mengikuti referensi ShipNova)
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{--amber:#F6B21A;--cyan:#22d3ee;--ink:#eaf2ff;--mut:#9db0cf;--glass:rgba(18,38,78,.55);--bd:rgba(120,170,255,.20)}
html,body,[class*="css"],.stApp{font-family:'Plus Jakarta Sans',sans-serif}
.stApp{background:radial-gradient(900px 520px at 88% -4%,rgba(30,100,220,.45),transparent 70%),radial-gradient(700px 460px at -5% 38%,rgba(10,120,190,.30),transparent 70%),radial-gradient(900px 500px at 70% 100%,rgba(246,178,26,.10),transparent 70%),#050d1f;color:var(--ink)}
#MainMenu,footer,header[data-testid=stHeader]{visibility:hidden;height:0}
.block-container{max-width:100%!important;padding:1.3rem clamp(1rem,4vw,4.5rem) 4rem!important}
h1,h2,h3,h4,p,label,span,div{color:inherit}
/* navigasi */
.nav{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}
.logo{font-weight:800;font-size:22px;display:flex;gap:10px;align-items:center;color:#fff}.logo b{color:var(--amber)}
.logo i{width:34px;height:34px;border-radius:10px;background:linear-gradient(135deg,var(--amber),#ff8a00);display:grid;place-items:center;font-style:normal;box-shadow:0 0 22px rgba(246,178,26,.55)}
.nav small{color:var(--mut);font-size:12px;border:1px solid var(--bd);border-radius:99px;padding:5px 12px;background:var(--glass)}
div[role=radiogroup]{gap:8px;flex-wrap:wrap}
div[role=radiogroup] label{background:var(--glass);border:1px solid var(--bd);border-radius:99px;padding:8px 20px;transition:.25s;cursor:pointer;backdrop-filter:blur(8px)}
div[role=radiogroup] label>div:first-child,label[data-baseweb=radio]>div:first-child,label[data-baseweb=radio]>span:first-child,[data-testid=stRadio] label>div:first-child:not([data-testid=stMarkdownContainer]){display:none!important}
div[role=radiogroup] label p{font-size:13px;font-weight:600;color:var(--mut);margin:0}
div[role=radiogroup] label:hover{border-color:var(--amber)}
div[role=radiogroup] label:has(input:checked){background:linear-gradient(135deg,var(--amber),#ffcf4a);border-color:transparent;box-shadow:0 0 24px rgba(246,178,26,.45)}
div[role=radiogroup] label:has(input:checked) p{color:#0b1530}
button[data-testid="stBaseButton-pills"],button[data-testid="stBaseButton-pillsActive"]{border-radius:99px;padding:8px 22px;font-weight:600;font-size:13px;border:1px solid var(--bd);background:var(--glass);color:var(--mut);backdrop-filter:blur(8px);transition:.25s}
button[data-testid="stBaseButton-pills"]:hover{border-color:var(--amber);color:#fff}
button[data-testid="stBaseButton-pillsActive"]{background:linear-gradient(135deg,var(--amber),#ffcf4a)!important;color:#0b1530!important;border-color:transparent;box-shadow:0 0 24px rgba(246,178,26,.45)}
button[data-testid="stBaseButton-pillsActive"] p{color:#0b1530!important}
.art{-webkit-mask-image:radial-gradient(ellipse 62% 70% at 50% 46%,#000 60%,transparent 100%);mask-image:radial-gradient(ellipse 62% 70% at 50% 46%,#000 60%,transparent 100%)}
/* hero */
.hero{display:grid;grid-template-columns:1.05fr 1fr;gap:10px;align-items:center;margin-top:12px}
.badge{display:inline-flex;gap:8px;align-items:center;background:var(--glass);border:1px solid var(--bd);border-radius:99px;padding:8px 16px;font-size:13px;color:var(--ink)}
.badge:before{content:"";width:8px;height:8px;border-radius:50%;background:var(--cyan);box-shadow:0 0 10px var(--cyan)}
.hero h1{font-size:clamp(40px,6.2vw,78px);line-height:1.02;font-weight:800;letter-spacing:-.035em;margin:18px 0 14px;color:#fff}
.hl{color:var(--amber)}
.hero p.lead{color:var(--mut);font-size:17px;max-width:470px;margin:0 0 6px}
.art{filter:drop-shadow(0 0 40px rgba(34,130,255,.35))}.art svg{width:100%;height:auto;display:block}
.stats{display:flex;gap:26px;flex-wrap:wrap;margin:22px 0 8px}
.stats div{display:flex;gap:12px;align-items:center;padding-right:26px;border-right:1px solid var(--bd)}.stats div:last-child{border:0}
.stats .ic{width:38px;height:38px;border-radius:12px;background:rgba(246,178,26,.14);display:grid;place-items:center;color:var(--amber);font-size:18px}
.stats b{display:block;font-size:20px;color:#fff;line-height:1.1}.stats span{font-size:12px;color:var(--mut)}
/* seksi & kartu */
.eyebrow{color:var(--amber);font-size:12px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;display:flex;gap:10px;align-items:center;margin-top:46px}.eyebrow:before{content:"";width:34px;height:2px;background:var(--amber)}
h2.sec{font-size:clamp(26px,4vw,40px);font-weight:800;letter-spacing:-.025em;line-height:1.12;margin:10px 0 20px;color:#fff}
.card{background:var(--glass);border:1px solid var(--bd);border-radius:22px;padding:22px;height:100%;backdrop-filter:blur(14px);transition:.3s;position:relative;overflow:hidden}
.card:before{content:"";position:absolute;inset:0;background:radial-gradient(260px 120px at 85% 0,rgba(34,211,238,.16),transparent 70%);pointer-events:none}
.card:hover{transform:translateY(-5px);border-color:rgba(246,178,26,.55);box-shadow:0 14px 40px rgba(246,178,26,.12)}
.card .ico{width:46px;height:46px;border-radius:14px;background:rgba(246,178,26,.14);display:grid;place-items:center;font-size:22px;margin-bottom:16px}
.card h4{margin:0 0 6px;font-size:18px;color:#fff}.card p{color:var(--mut);font-size:14px;margin:0}
.card .arrow{position:absolute;right:18px;bottom:18px;width:34px;height:34px;border-radius:50%;background:rgba(34,211,238,.16);display:grid;place-items:center;color:var(--cyan)}
.card .num{font-size:38px;font-weight:800;color:var(--amber);line-height:1.1;text-shadow:0 0 24px rgba(246,178,26,.35)}.card .lbl{color:var(--mut);font-size:13px;margin-top:4px}
.card .pill{display:inline-block;background:rgba(34,211,238,.14);color:var(--cyan);border-radius:99px;padding:4px 12px;font-size:12px;font-weight:600;margin-bottom:22px}
.statbar{background:linear-gradient(120deg,rgba(23,105,170,.55),rgba(18,38,78,.6));border:1px solid var(--bd);border-radius:24px;display:grid;grid-template-columns:repeat(4,1fr);padding:28px;text-align:center;margin:26px 0;backdrop-filter:blur(12px)}
.statbar b{font-size:34px;display:block;color:var(--amber)}.statbar span{font-size:12px;color:var(--mut)}
.cta{display:flex;justify-content:space-between;align-items:center;gap:20px;flex-wrap:wrap;background:linear-gradient(120deg,rgba(18,38,78,.85),rgba(14,60,110,.7));border:1px solid var(--bd);border-radius:26px;padding:30px 34px;margin-top:56px;box-shadow:0 0 60px rgba(30,100,220,.18)}
.cta h3{margin:0;font-size:28px;font-weight:800;color:#fff}.cta p{margin:4px 0 0;color:var(--mut)}.cta .ic{font-size:40px}
/* widget Streamlit */
.stButton>button,.stDownloadButton>button{border-radius:99px;padding:.65rem 1.6rem;font-weight:700;border:1px solid var(--bd);background:var(--glass);color:#fff;transition:.25s}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--amber);color:var(--amber)}
.stButton>button[kind=primary]{background:linear-gradient(135deg,var(--amber),#ffcf4a);color:#0b1530;border:0;box-shadow:0 0 28px rgba(246,178,26,.4)}
.stButton>button[kind=primary]:hover{color:#0b1530;transform:translateY(-2px);box-shadow:0 0 38px rgba(246,178,26,.65)}
.stButton>button[kind=primary] p{color:#0b1530}
[data-testid=stFileUploaderDropzone]{border:2px dashed rgba(246,178,26,.5);border-radius:22px;background:var(--glass);padding:34px}
[data-testid=stMetric]{background:var(--glass);border:1px solid var(--bd);border-radius:18px;padding:14px 18px}
[data-testid=stMetricValue]{color:var(--amber)}
.stProgress>div>div>div>div{background:linear-gradient(90deg,var(--amber),var(--cyan))}
[data-testid=stDataFrame]{border:1px solid var(--bd);border-radius:16px;overflow:hidden}
/* ===== ukuran teks diperbesar ===== */
.logo{font-size:30px}.logo i{width:46px;height:46px;font-size:24px;border-radius:14px}.nav small{font-size:15px;padding:9px 18px}
button[data-testid="stBaseButton-pills"],button[data-testid="stBaseButton-pillsActive"]{padding:13px 32px!important;min-height:52px}
button[data-testid="stBaseButton-pills"] p,button[data-testid="stBaseButton-pillsActive"] p{font-size:17px!important;font-weight:700!important}
div[role=radiogroup] label{padding:12px 28px}div[role=radiogroup] label p{font-size:17px}
.badge{font-size:16px;padding:11px 22px}.hero h1{font-size:clamp(46px,6.4vw,104px)}.hero p.lead{font-size:clamp(18px,1.5vw,24px);max-width:640px;line-height:1.6}
.hero{align-items:center;min-height:0}.art{max-width:880px;margin-left:auto}.art svg{max-height:560px}
.stats{gap:34px;margin:30px 0 10px}.stats .ic{width:56px;height:56px;font-size:24px;border-radius:16px}.stats b{font-size:28px}.stats span{font-size:15px}
.eyebrow{font-size:15px}h2.sec{font-size:clamp(32px,3.8vw,56px)}
.card{padding:28px}.card .ico{width:58px;height:58px;font-size:28px;border-radius:18px}.card h4{font-size:24px}.card p{font-size:17px;line-height:1.55}
.card .arrow{width:42px;height:42px;font-size:18px}.card .num{font-size:52px}.card .lbl{font-size:17px}.card .pill{font-size:15px;padding:6px 16px}
.statbar b{font-size:48px}.statbar span{font-size:16px}
.cta h3{font-size:36px}.cta p{font-size:18px}.cta .ic{font-size:54px}.cta small{font-size:15px!important}
.stButton>button,.stDownloadButton>button{padding:.85rem 2.2rem;font-size:17px;min-height:54px}.stButton>button p,.stDownloadButton>button p{font-size:17px!important}
.stApp p,.stMarkdown p,[data-testid=stMarkdownContainer] p{font-size:18px;line-height:1.6}
[data-testid=stCaptionContainer],[data-testid=stCaptionContainer] p{font-size:16px!important}
[data-testid=stMetricLabel] p{font-size:16px!important}[data-testid=stMetricValue]{font-size:38px!important}
[data-testid=stWidgetLabel] p{font-size:17px!important;font-weight:600}
[data-testid=stFileUploaderDropzone] *{font-size:16px}[data-testid=stFileUploaderDropzone] button{font-size:16px}
input,[data-baseweb=select] *{font-size:17px!important}
[data-testid=stDataFrame]{font-size:16px}[data-testid=stAlert] p{font-size:17px}
@media(max-width:860px){.hero{grid-template-columns:1fr}.statbar{grid-template-columns:1fr 1fr;gap:16px}.stats div{border:0}}
</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ state & util
S = st.session_state
S.setdefault("jobs", []); S.setdefault("_last", PAGES[0]); S.setdefault("page", PAGES[0]); S.setdefault("P", dict(DEFAULT_TRK, imgsz=640, use_kalman=True))
fmt_t = lambda s: f"{int(s // 60)}:{int(s % 60):02d}"


@st.cache_resource(show_spinner="Memuat YOLO11m…")
def load_model():
    from ultralytics import YOLO
    return YOLO("yolo11m.pt")


def card(num, lbl, pill=""): return f'<div class="card">{f"<span class=pill>{pill}</span><br>" if pill else ""}<div class="num">{num}</div><div class="lbl">{lbl}</div></div>'
def sec(t, eyebrow=""):
    if eyebrow: st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.markdown(f'<h2 class="sec">{t}</h2>', unsafe_allow_html=True)
def gcard(ico, t, p): return f'<div class="card"><div class="ico">{ico}</div><h4>{t}</h4><p>{p}</p><div class="arrow">→</div></div>'
def done_jobs(): return [j for j in S.jobs if j["status"] == "done"]
def goto(p): S.page = p; S._last = p


ART = """<svg viewBox="0 0 620 430" xmlns="http://www.w3.org/2000/svg"><defs>
<radialGradient id="g" cx="50%" cy="45%" r="55%"><stop offset="0" stop-color="#2b7bff" stop-opacity=".55"/><stop offset=".7" stop-color="#0b2a66" stop-opacity=".55"/><stop offset="1" stop-color="#050d1f" stop-opacity="0"/></radialGradient>
<radialGradient id="sun" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#ffd26a"/><stop offset=".35" stop-color="#f6b21a" stop-opacity=".55"/><stop offset="1" stop-color="#f6b21a" stop-opacity="0"/></radialGradient>
<linearGradient id="sea" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0d3b7a"/><stop offset="1" stop-color="#050d1f"/></linearGradient>
<linearGradient id="hull" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0b1530"/><stop offset=".72" stop-color="#0b1530"/><stop offset=".73" stop-color="#c2410c"/><stop offset="1" stop-color="#9a3412"/></linearGradient></defs>
<circle cx="360" cy="170" r="165" fill="url(#g)"/><circle cx="360" cy="170" r="150" fill="none" stroke="#5aa2ff" stroke-opacity=".35"/>
<g fill="none" stroke="#5aa2ff" stroke-opacity=".22"><ellipse cx="360" cy="170" rx="150" ry="50"/><ellipse cx="360" cy="170" rx="150" ry="100"/><ellipse cx="360" cy="170" rx="60" ry="150"/><ellipse cx="360" cy="170" rx="110" ry="150"/><path d="M210 170h300"/></g>
<g fill="none" stroke="#22d3ee" stroke-width="1.6" stroke-dasharray="4 5" stroke-opacity=".9"><path d="M250 120Q330 30 430 105"/><path d="M270 205Q360 120 470 185"/><path d="M300 90Q380 150 455 120"/></g>
<g fill="#f6b21a"><circle cx="250" cy="120" r="4"/><circle cx="430" cy="105" r="4"/><circle cx="470" cy="185" r="4"/><circle cx="270" cy="205" r="4"/></g>
<circle cx="520" cy="262" r="120" fill="url(#sun)" opacity=".85"/>
<rect x="0" y="262" width="620" height="170" fill="url(#sea)"/>
<g><path d="M120 262h300l-20 38H140z" fill="url(#hull)"/><g stroke="#050d1f" stroke-width="1">
<rect x="170" y="226" width="30" height="18" fill="#ef4444"/><rect x="200" y="226" width="30" height="18" fill="#f6b21a"/><rect x="230" y="226" width="30" height="18" fill="#3b82f6"/><rect x="260" y="226" width="30" height="18" fill="#10b981"/><rect x="290" y="226" width="30" height="18" fill="#f97316"/>
<rect x="185" y="244" width="30" height="18" fill="#3b82f6"/><rect x="215" y="244" width="30" height="18" fill="#ef4444"/><rect x="245" y="244" width="30" height="18" fill="#f6b21a"/><rect x="275" y="244" width="30" height="18" fill="#10b981"/></g>
<rect x="340" y="216" width="46" height="46" fill="#e2e8f0"/><rect x="352" y="196" width="22" height="20" fill="#cbd5e1"/><path d="M363 196V168" stroke="#94a3b8" stroke-width="2"/></g>
<rect x="116" y="196" width="278" height="112" rx="6" fill="none" stroke="#f6b21a" stroke-width="2.5"/>
<rect x="116" y="170" width="148" height="26" rx="6" fill="#f6b21a"/><text x="126" y="188" font-family="Plus Jakarta Sans,sans-serif" font-size="13" font-weight="700" fill="#0b1530">ID 7 · boat 0.92</text>
<path d="M60 310c60-12 110-12 170 0s110 12 170 0 110-12 220 0" fill="none" stroke="#7dd3fc" stroke-opacity=".6" stroke-width="2"/><path d="M0 335c90-14 150-14 240 0s150 14 240 0 100-8 140-4" fill="none" stroke="#7dd3fc" stroke-opacity=".3" stroke-width="2"/>
<path d="M130 300c-30 6-70 14-110 22" stroke="#e0f2fe" stroke-opacity=".5" stroke-width="3" fill="none"/></svg>"""

# ------------------------------------------------------------------ navigasi
st.markdown('<div class="nav"><div class="logo"><i>⛵</i><div>Boat<b>Tracking</b></div></div><small>YOLO11m · ByteTrack</small></div>', unsafe_allow_html=True)
if hasattr(st, "pills"):
    _sel = st.pills("Navigasi", PAGES, key="page", selection_mode="single", label_visibility="collapsed")
    if _sel: S["_last"] = _sel
    page = S.get("_last", PAGES[0])
else:
    st.radio("Navigasi", PAGES, key="page", horizontal=True, label_visibility="collapsed"); page = S.page

# ------------------------------------------------------------------ BERANDA
if page == "Beranda":
    st.markdown(f"""<div class="hero"><div><span class="badge">Intelligent Maritime Object Tracking System</span>
      <h1>Lacak Lebih Cerdas.<br><span class="hl">Kenali Setiap Perahu.</span></h1>
      <p class="lead">Deteksi perahu dengan YOLO11m dan pertahankan identitasnya antar-frame dengan ByteTrack: cepat, konsisten, dan dapat dianalisis.</p></div>
      <div class="art">{ART}</div></div>""", unsafe_allow_html=True)
    st.button("Mulai Deteksi  →", type="primary", on_click=goto, args=("Deteksi & Tracking",), key="cta")
    st.markdown("""<div class="stats"><div><span class="ic">🎞</span><p style="margin:0"><b>5 video</b><span>dataset penelitian</span></p></div>
      <div><span class="ic">▦</span><p style="margin:0"><b>6.994</b><span>frame</span></p></div>
      <div><span class="ic">◎</span><p style="margin:0"><b>25.841</b><span>anotasi Ground Truth</span></p></div>
      <div><span class="ic">⚡</span><p style="margin:0"><b>1280×720</b><span>29,97 FPS</span></p></div></div>""", unsafe_allow_html=True)
    sec('Teknologi di Balik <span class="hl">Sistem</span>', "Pipeline")
    for col, (i, t, p) in zip(st.columns(4), [("🎯", "YOLO11m", "Deteksi perahu pada kelas COCO boat."), ("🔗", "ByteTrack", "Asosiasi dua tahap untuk ID konsisten."),
                                               ("📈", "Filter Kalman", "Prediksi gerak constant-velocity."), ("🧮", "Algoritma Hungaria", "Pencocokan optimal berbasis 1 − IoU.")]):
        col.markdown(gcard(i, t, p), unsafe_allow_html=True)
    sec('Ringkasan <span class="hl">Pemrosesan</span>', "Dashboard")
    d = done_jobs()
    for col, (n, l, p) in zip(st.columns(4), [(len(d), "video diproses", "Video"), (f"{sum(j['r']['dets'] for j in d):,}", "deteksi perahu", "Deteksi"),
                                              (sum(j["r"]["ids"] for j in d), "ID tracking", "Tracking"), (f"{sum(j['r']['frames'] for j in d):,}", "frame diproses", "Frame")]):
        col.markdown(card(n, l, p), unsafe_allow_html=True)
    sec('Riwayat <span class="hl">Pemrosesan</span>')
    if d:
        st.dataframe(pd.DataFrame([dict(Video=j["name"], Waktu=j["created"], Frame=j["r"]["frames"], Deteksi=j["r"]["dets"], ID=j["r"]["ids"],
                                        Durasi=f"{j['r']['seconds']:.0f} dtk") for j in d]), hide_index=True, use_container_width=True)
        st.caption("Deteksi per frame (rata-rata)"); st.bar_chart(pd.DataFrame({"Deteksi/frame": [j["r"]["dets"] / max(j["r"]["frames"], 1) for j in d]}, index=[j["name"] for j in d]), color="#F6B21A")
    else:
        st.info("Belum ada riwayat. Riwayat hanya tersimpan selama sesi browser ini.")

# ------------------------------------------------------------------ DETEKSI & TRACKING
elif page == "Deteksi & Tracking":
    sec('Deteksi &amp; <span class="hl">Tracking</span> Video', "Fitur utama")
    up = st.file_uploader("Unggah video perahu (MP4, AVI, MOV)", type=["mp4", "avi", "mov"], help=f"Maksimal {MAX_MB} MB")
    if up:
        if up.size > MAX_MB * 1048576: st.error(f"Ukuran file melebihi {MAX_MB} MB."); up = None
    if up:
        jid = uuid.uuid4().hex[:8] if S.get("up_name") != (up.name, up.size) else S["up_id"]
        S["up_name"], S["up_id"] = (up.name, up.size), jid
        out = WORK / jid; out.mkdir(exist_ok=True); src = out / ("source" + Path(up.name).suffix.lower())
        if not src.exists(): src.write_bytes(up.getbuffer())
        v = engine.probe(src)
        if not v: st.error("Video rusak atau tidak dapat dibaca.")
        else:
            c = st.columns(5)
            for col, (l, x) in zip(c, [("Nama file", up.name), ("Ukuran", f"{up.size / 1e6:.1f} MB"), ("Durasi", fmt_t(v["duration"])),
                                       ("Resolusi", f"{v['width']}×{v['height']}"), ("Frame rate", f"{v['fps']:.2f} FPS")]): col.metric(l, x)
            st.caption("Parameter tracker diatur di tab **Model**. Inferensi berjalan di CPU pada Streamlit Cloud, sehingga video pendek (≤ 30 detik) disarankan.")
            if st.button("MULAI DETEKSI DAN TRACKING", type="primary"):
                bar, status = st.progress(0), st.empty(); m = st.columns(4); ph = [x.empty() for x in m]
                def cb(f, n, d, i, eta):
                    bar.progress(min(f / max(n, 1), 1.0)); status.markdown(f"**Memproses…** {100 * f / max(n, 1):.0f}%")
                    for p, (l, x) in zip(ph, [("Frame", f"{f}/{n}"), ("Deteksi", d), ("ID tracking", i), ("Sisa waktu", fmt_t(eta))]): p.metric(l, x)
                try:
                    status.markdown("**Memuat model YOLO11m…**"); model = load_model()
                    r = engine.run(model, src, out, dict(S.P), v, cb)
                    S.jobs.insert(0, dict(id=jid, name=up.name, dir=str(out), video=v, r=r, gt=None, status="done", created=time.strftime("%d/%m %H:%M")))
                    S["cur"] = jid; bar.progress(1.0); status.success("Selesai."); st.toast("Hasil tracking siap diputar dan diunduh.", icon="✅")
                except ImportError: st.error("Paket 'ultralytics' belum terpasang.")
                except Exception as e: st.error(f"Gagal memproses: {e}")
    cur = next((j for j in S.jobs if j["id"] == S.get("cur")), None)
    if cur:
        sec('Hasil <span class="hl">Visualisasi</span>'); d = Path(cur["dir"])
        if not cur["r"]["playable"]: st.warning("ffmpeg tidak tersedia: video hasil mungkin tidak dapat diputar di browser (unduh untuk melihatnya).")
        mode = st.radio("Tampilan", ["Video asli", "Deteksi YOLO11m", "Tracking ByteTrack", "Berdampingan"], index=2, horizontal=True, label_visibility="collapsed")
        files = {"Video asli": "original.mp4", "Deteksi YOLO11m": "detection.mp4", "Tracking ByteTrack": "tracking.mp4"}
        if mode == "Berdampingan":
            a, b = st.columns(2); a.caption("Video asli"); a.video(str(d / "original.mp4")); b.caption("Tracking ByteTrack"); b.video(str(d / "tracking.mp4"))
            fsel = "tracking.mp4"
        else: st.video(str(d / files[mode])); fsel = files[mode]
        st.caption("Kecepatan putar & fullscreen: menu ⋮ / tombol pada pemutar. Untuk frame-by-frame gunakan penggeser di bawah.")
        n = cur["r"]["frames"]; fi = st.slider("Frame", 1, n, 1, key="fr_" + cur["id"])
        cap = cv2.VideoCapture(str(d / fsel)); cap.set(cv2.CAP_PROP_POS_FRAMES, fi - 1); ok, im = cap.read(); cap.release()
        if ok: st.image(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), caption=f"Frame {fi} / {n}", use_container_width=True)
        sec('Unduh <span class="hl">Hasil</span>')
        dl = [("Video tracking", "tracking.mp4", "video/mp4"), ("Video deteksi", "detection.mp4", "video/mp4"), ("Data tracking (CSV)", "tracking.csv", "text/csv"), ("Hasil deteksi (CSV)", "detections.csv", "text/csv")]
        if cur["gt"]: dl.append(("Laporan evaluasi", "evaluation.json", "application/json"))
        for col, (l, f, mt) in zip(st.columns(len(dl)), dl):
            col.download_button("⬇ " + l, (d / f).read_bytes(), file_name=f"{Path(cur['name']).stem}_{f}", mime=mt, key=f"dl_{f}_{cur['id']}",
                                on_click=lambda l=l: st.toast(f"{l} disiapkan, unduhan dimulai.", icon="📥"), use_container_width=True)

# ------------------------------------------------------------------ ANALISIS
elif page == "Analisis":
    sec('Analisis <span class="hl">Hasil</span>', "Evaluasi"); d = done_jobs()
    if not d: st.info("Belum ada video yang selesai diproses.")
    else:
        j = d[[x["id"] for x in d].index(S["cur"]) if S.get("cur") in [x["id"] for x in d] else 0]
        j = next(x for x in d if x["id"] == st.selectbox("Video", [x["id"] for x in d], format_func=lambda i: next(x["name"] for x in d if x["id"] == i),
                                                          index=d.index(j)))
        r = j["r"]; c = st.columns(4)
        for col, (l, v) in zip(c, [("Total objek terlacak", f"{r['tracked']:,}"), ("ID unik", r["ids"]), ("Jumlah frame", f"{r['frames']:,}"), ("Durasi pemrosesan", fmt_t(r["seconds"]))]): col.metric(l, v)
        df = pd.DataFrame(r["stats"], columns=["frame", "Deteksi (≥ high)", "Track aktif", "ID kumulatif"]).set_index("frame")
        a, b = st.columns([2, 1])
        a.caption("Jumlah objek per frame"); a.line_chart(df[["Deteksi (≥ high)", "Track aktif"]], color=["#F6B21A", "#22d3ee"])
        b.caption("Statistik confidence (tracking)")
        if r["conf"]: b.metric("Rata-rata", f"{r['conf']['mean']:.3f}"); b.metric("Minimum", f"{r['conf']['min']:.3f}"); b.metric("Maksimum", f"{r['conf']['max']:.3f}")
        sec('Evaluasi dengan <span class="hl">Ground Truth</span>')
        st.caption("Bagian di atas adalah statistik deteksi biasa. Metrik evaluasi hanya dihitung bila Anda mengunggah Ground Truth format MOT (`frame,id,x,y,w,h,conf,class,vis`).")
        gt = st.file_uploader("Ground Truth (.txt/.csv)", type=["txt", "csv"], key="gt_" + j["id"])
        if gt and st.button("Hitung metrik", type="primary"):
            try: j["gt"] = engine.evaluate(j["dir"], gt, r["frames"]); st.toast("Laporan evaluasi siap diunduh di tab Deteksi & Tracking.", icon="✅")
            except ImportError: st.error("Paket 'motmetrics' belum terpasang.")
            except Exception as e: st.error(f"GT tidak dapat dibaca/dievaluasi: {e}")
        g = j["gt"]
        if g:
            st.success("Metrik berbasis Ground Truth"); k = st.columns(4)
            for col, (l, v) in zip(k * 2, [("MOTA", f"{g['mota'] * 100:.1f}%"), ("IDF1", f"{g['idf1'] * 100:.1f}%"), ("Precision", f"{g['precision'] * 100:.1f}%"), ("Recall", f"{g['recall'] * 100:.1f}%"),
                                           ("ID Switch", int(g["num_switches"])), ("False Positive", int(g["num_false_positives"])), ("False Negative", int(g["num_misses"])), ("Objek GT", int(g["num_objects"]))]): col.metric(l, v)
            st.caption(g["note"])

# ------------------------------------------------------------------ MODEL
elif page == "Model":
    sec('Pengaturan <span class="hl">Model</span>', "Konfigurasi")
    c = st.columns(4)
    for col, (a, b, s) in zip(c, [("Model deteksi", "YOLO11m", "COCO · kelas boat (8)"), ("Tracking", "ByteTrack", "Asosiasi dua tahap"), ("Prediksi gerak", "Filter Kalman", "Constant-velocity"), ("Pencocokan", "Hungarian", "Cost 1 − IoU")]):
        col.markdown(gcard("⚙", b, f"{a} · {s}"), unsafe_allow_html=True)
    st.write("")
    P = S.P; a, b, c2 = st.columns(3)
    P["track_high_thresh"] = a.number_input("Confidence tinggi (high)", .05, 1.0, float(P["track_high_thresh"]), .05, help="Deteksi ≥ nilai ini dipakai pada asosiasi pertama.")
    P["track_low_thresh"] = b.number_input("Confidence rendah (low)", 0.0, .95, float(P["track_low_thresh"]), .05, help="Antara low dan high dipakai pada asosiasi kedua.")
    P["new_track_thresh"] = c2.number_input("Ambang track baru", .05, 1.0, float(P["new_track_thresh"]), .05)
    P["track_buffer"] = a.number_input("Track buffer (frame)", 1, 300, int(P["track_buffer"]), 1)
    P["match_thresh"] = b.number_input("Ambang pencocokan (1 − IoU)", .1, 1.0, float(P["match_thresh"]), .05)
    P["imgsz"] = c2.selectbox("Ukuran citra YOLO", [320, 480, 640, 960, 1280], index=[320, 480, 640, 960, 1280].index(P["imgsz"]))
    P["fuse_score"] = a.toggle("Gabungkan skor ke IoU", P["fuse_score"]); P["use_kalman"] = b.toggle("Gunakan Filter Kalman", P["use_kalman"], help="Nonaktif = ablasi tanpa prediksi gerak.")
    if not (P["track_low_thresh"] < P["track_high_thresh"] <= P["new_track_thresh"]): st.error("Aturan: low < high ≤ ambang track baru.")
    st.button("Kembalikan default", on_click=lambda: S.update(P=dict(DEFAULT_TRK, imgsz=640, use_kalman=True)))
    st.caption("Hanya parameter yang benar-benar dipakai implementasi yang ditampilkan. Nilai hasil tuning notebook tidak tersimpan di berkas, jadi default = DEFAULT_TRK notebook.")

# ------------------------------------------------------------------ TENTANG
else:
    sec('Analisis Kinerja <span class="hl">ByteTrack</span> pada Pelacakan Multi-Objek Perahu dengan Deteksi YOLO11m: Pengaruh Kalman Filter dan Algoritma Hungaria', "Tentang penelitian")
    st.markdown('<div class="statbar"><div><b>5</b><span>video perahu</span></div><div><b>6.994</b><span>frame</span></div><div><b>25.841</b><span>anotasi Ground Truth</span></div><div><b>1280×720</b><span>29,97 FPS</span></div></div>', unsafe_allow_html=True)
    items = [("YOLO11m", "Detektor objek satu tahap dari Ultralytics. Dipakai bobot pretrained COCO; hanya kelas boat yang dipertahankan."),
             ("ByteTrack", "Tracking-by-detection yang juga memakai deteksi berskor rendah pada asosiasi kedua sehingga identitas lebih tahan terhadap oklusi."),
             ("Filter Kalman", "Memprediksi posisi bounding box di frame berikutnya dengan model kecepatan konstan, lalu dikoreksi oleh deteksi baru."),
             ("Algoritma Hungaria", "Mencocokkan track dan deteksi secara optimal dengan meminimalkan total biaya (1 − IoU).")]
    for row in (items[:2], items[2:]):
        for col, (t, p) in zip(st.columns(2), row): col.markdown(gcard("◈", t, p), unsafe_allow_html=True)
        st.write("")

st.markdown("""<div class="cta"><div style="display:flex;gap:18px;align-items:center"><span class="ic">⛵</span><div><h3>Siap melacak perahu <span class="hl">Anda</span>?</h3><p>Unggah video dan dapatkan deteksi, ID tracking, serta analisis dalam satu alur.</p></div></div><small style="color:#9db0cf">BoatTracking · YOLO11m + ByteTrack · UAS Computer Vision</small></div>""", unsafe_allow_html=True)
