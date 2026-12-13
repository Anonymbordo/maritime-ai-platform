"""Akıllı Filo Platformu — operatör paneli.  streamlit run panel/app.py"""
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Akıllı Filo Platformu", layout="wide")
st.title("Akıllı Filo Platformu")
st.caption("On-prem çalışan deniz platformu yapay zeka modülleri — demo")

tab_sar, tab_asistan, tab_bakim = st.tabs(["SAR Göz", "Teknik Asistan", "Bakım Tahmini"])

# ---------------- SAR Göz ----------------
with tab_sar:
    st.subheader("Denizde insan tespiti")
    weights = st.text_input("Model ağırlıkları", str(ROOT / "runs/sar/weights/best.pt"))
    if not Path(weights).is_file():
        st.warning("Model ağırlığı bulunamadı. Önce `python -m sar_goz.train` ile eğit.")
    c1, c2, c3 = st.columns(3)
    use_sahi = c1.checkbox("SAHI (küçük nesne modu)", value=True)
    conf = c2.slider("Güven eşiği", 0.05, 0.9, 0.25, 0.05)
    max_frames = c3.number_input("Maks. kare (video)", 10, 5000, 300)
    up = st.file_uploader("Görüntü veya video", type=["jpg", "jpeg", "png", "mp4", "avi", "mov"])
    if up and st.button("Analiz et"):
        if not Path(weights).is_file():
            st.error("Model ağırlığı bulunamadı. Önce `python -m sar_goz.train` ile eğit.")
        else:
            from sar_goz.infer import run
            tmp = Path(tempfile.mkdtemp())
            src = tmp / up.name
            src.write_bytes(up.read())
            with st.spinner("Çalışıyor..."):
                summary, log = run(weights, src, tmp, conf, use_sahi, 640, True, None, int(max_frames))
            outs = list(tmp.glob(f"{src.stem}_sar.*"))
            if outs:
                (st.image if outs[0].suffix == ".jpg" else st.video)(str(outs[0]))
            n_person = max((sum(d["cls"] == "swimmer" for d in f["detections"]) for f in log), default=0)
            m1, m2, m3 = st.columns(3)
            m1.metric("Maks. eşzamanlı suda insan", n_person)
            m2.metric("FPS", f"{summary['fps']:.1f}")
            m3.metric("Kare", summary["frames"])

# ---------------- Teknik Asistan ----------------
with tab_asistan:
    st.subheader("Teknik doküman ve bakım asistanı")
    st.info("Demo dokümanları kurgusaldır (ÖRNEK-18 SAR Botu). Gerçek kurulumda firmanın kendi kılavuzları kullanılır.")
    from teknik_asistan.rag import INDEX_DIR, Retriever, answer, build_index

    @st.cache_resource
    def _retriever():
        return Retriever.load() if (INDEX_DIR / "chunks.json").exists() else build_index()

    q = st.text_input("Soru (TR/EN)", "Motor yağ basıncı alarmı E-104 ne demek?")
    use_llm = st.checkbox("Yerel LLM (Ollama) kullan", value=True)
    if st.button("Sor"):
        res = answer(_retriever(), q, use_llm=use_llm)
        st.markdown(res["answer"])
        st.caption(f"mod: {res['mode']}")
        with st.expander("Kaynaklar"):
            for s in res["sources"]:
                st.markdown(f"**[{s['n']}] {s['doc']} / {s['section']}**")
                st.code(s["text"], language=None)

# ---------------- Bakım Tahmini ----------------
with tab_bakim:
    st.subheader("Gaz türbini yıpranma takibi")
    from bakim_tahmini.data import THRESHOLDS, load, synthetic
    from bakim_tahmini.model import DecayModel
    from bakim_tahmini.simulate import analyze, voyage_log

    model_path = ROOT / "bakim_tahmini/artifacts/decay_model.joblib"
    data_path = st.text_input("UCI data.txt yolu (boşsa sentetik)", str(ROOT / "data/naval/data.txt"))

    @st.cache_resource
    def _model_and_data(path: str):
        df = load(path) if Path(path).is_file() else synthetic()
        m = DecayModel.load(model_path) if model_path.exists() else None
        if m is None:
            from bakim_tahmini.data import informative_features
            m = DecayModel(informative_features(df)).fit(df)
        return m, df

    m, df = _model_and_data(data_path)
    if not Path(data_path).is_file():
        st.warning("Gerçek veri bulunamadı — sentetik veriyle gösteriliyor.")
    seed = st.number_input("Tekne / senaryo no", 1, 100, 1)
    log, summary = analyze(m, voyage_log(df, seed=int(seed)))

    c1, c2, c3 = st.columns(3)
    cs, ts = summary["comp_decay"], summary["turbine_decay"]
    c1.metric("Kompresör katsayısı", f"{cs['son_tahmin']:.4f}", cs["durum"])
    c2.metric("Türbin katsayısı", f"{ts['son_tahmin']:.4f}", ts["durum"])
    kalan = [v["kritik_esige_kalan_saat"] for v in summary.values() if v["kritik_esige_kalan_saat"] is not None]
    c3.metric("Kritik eşiğe tahmini süre", f"{min(kalan):.0f} saat" if kalan else "—")

    import plotly.graph_objects as go
    for t, label in (("comp_decay", "Kompresör"), ("turbine_decay", "Türbin")):
        fig = go.Figure()
        fig.add_scatter(x=log["saat"], y=log[t], name="Gerçek", mode="lines")
        fig.add_scatter(x=log["saat"], y=log[f"{t}_pred"], name="Tahmin", mode="lines+markers")
        fig.add_hline(y=THRESHOLDS[t]["uyari"], line_dash="dot", annotation_text="uyarı")
        fig.add_hline(y=THRESHOLDS[t]["kritik"], line_dash="dash", annotation_text="kritik")
        fig.update_layout(title=f"{label} yıpranma katsayısı", xaxis_title="Çalışma saati", height=320)
        st.plotly_chart(fig, width="stretch")
    an = log[log["anomali"]]
    st.write(f"Anomali işaretlenen kayıt: **{len(an)}**")
    if len(an):
        st.dataframe(an[["saat", "anomali_skoru", "fuel_flow_mf", "hp_turbine_exit_temp_T48"]])
