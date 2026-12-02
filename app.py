import json
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib as mpl
from PIL import Image
from google import genai

# --- KONFIGURASI HALAMAN (TANPA SIDEBAR) ---
st.set_page_config(
    page_title="Batik Vision — Motif Classifier",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CUSTOM CSS (BENTO GRID & TYPOGRAPHY) ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500&family=Onest:wght@400;500;600&display=swap');

/* Latar dot-grid halus */
[data-testid="stAppViewContainer"] {
    background-color: #111215;
    background-image: radial-gradient(rgba(217, 155, 82, 0.08) 1px, transparent 1px);
    background-size: 24px 24px;
}

[data-testid="stHeader"] {
    background: transparent;
}

/* Sembunyikan sidebar sepenuhnya */
[data-testid="stSidebar"], [data-testid="collapsedControl"] {
    display: none;
}

/* Tipografi (hindari tag span agar Material Icons Streamlit tidak rusak) */
html, body, p, li, label, input, textarea, .stMarkdown {
    font-family: 'Onest', sans-serif;
    color: #EDEAE4;
}

h1, h2, h3, .display-font {
    font-family: 'Bricolage Grotesque', sans-serif !important;
    letter-spacing: -0.025em;
    color: #F7F4EF;
}

.mono {
    font-family: 'IBM Plex Mono', monospace !important;
}

/* Styling Bento Cards (st.container(border=True)) */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #181A1F;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important;
    padding: 0.35rem 0.5rem;
}

/* Pill badges & tags */
.pill {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.04em;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    background-color: rgba(217, 155, 82, 0.12);
    color: #E2AA66;
    border: 1px solid rgba(217, 155, 82, 0.28);
}

.pill-muted {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    background-color: rgba(255, 255, 255, 0.04);
    color: #9A968E;
    border: 1px solid rgba(255, 255, 255, 0.09);
    margin: 0.15rem 0.2rem 0.15rem 0;
}

.section-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #8E8A82;
    margin-bottom: 0.45rem;
}

.brand-bar {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding-top: 0.25rem;
}

.brand-name {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 1.15rem;
    font-weight: 700;
    color: #F7F4EF;
    letter-spacing: -0.02em;
}

/* Custom Probability Rows */
.prob-item {
    margin-bottom: 0.7rem;
}
.prob-top {
    display: flex;
    justify-content: space-between;
    font-size: 0.86rem;
    margin-bottom: 0.3rem;
    color: #DEDAD2;
}
.prob-idx {
    font-family: 'IBM Plex Mono', monospace;
    color: #8E8A82;
    margin-right: 0.5rem;
    font-size: 0.78rem;
}
.prob-pct {
    font-family: 'IBM Plex Mono', monospace;
    color: #E2AA66;
    font-size: 0.82rem;
}
.prob-bar-bg {
    width: 100%;
    height: 6px;
    background-color: rgba(255, 255, 255, 0.06);
    border-radius: 999px;
    overflow: hidden;
}
.prob-bar-fill {
    height: 100%;
    background-color: #D99B52;
    border-radius: 999px;
}

/* Tombol lebih clean */
.stButton > button, [data-testid="stPopover"] > button {
    border-radius: 10px !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    background-color: rgba(255, 255, 255, 0.03) !important;
    color: #EDEAE4 !important;
    font-size: 0.83rem !important;
    transition: all 0.15s ease;
}

.stButton > button:hover, [data-testid="stPopover"] > button:hover {
    border-color: rgba(217, 155, 82, 0.55) !important;
    background-color: rgba(217, 155, 82, 0.08) !important;
    color: #E2AA66 !important;
}

.block-container {
    padding-top: 2rem !important;
    max-width: 1180px;
}
</style>
""", unsafe_allow_html=True)

# --- DATABASE ENSIKLOPEDIA BATIK ---
BATIK_INFO = {
    "batik-bali": {
        "nama": "Batik Bali",
        "asal": "Bali",
        "filosofi": "Memadukan motif tradisional dengan elemen alam dan mitologi Bali seperti burung bangau, kura-kura, atau naga yang melambangkan keseimbangan alam (Tri Hita Karana)."
    },
    "batik-betawi": {
        "nama": "Batik Betawi",
        "asal": "DKI Jakarta",
        "filosofi": "Tampil dengan warna-warna cerah dan berani, sering menampilkan ikon budaya Betawi seperti Ondel-ondel, Tugu Monas, atau flora khas Jakarta sebagai wujud keterbukaan."
    },
    "batik-celup": {
        "nama": "Batik Celup (Jumputan)",
        "asal": "Palembang, Jawa & Kalimantan",
        "filosofi": "Dibuat dengan teknik ikat-celup tanpa malam, menghasilkan gradasi warna dan pola melingkar organik yang melambangkan harmoni dalam keberagaman."
    },
    "batik-garutan": {
        "nama": "Batik Garutan",
        "asal": "Garut, Jawa Barat",
        "filosofi": "Berciri khas motif geometris miring atau flora-fauna dengan warna cerah seperti gading, merah, dan biru yang mencerminkan keceriaan masyarakat Priangan."
    },
    "batik-kawung": {
        "nama": "Batik Kawung",
        "asal": "Yogyakarta & Surakarta",
        "filosofi": "Terinspirasi dari buah aren (kolang-kaling) yang tersusun simetris empat sisi. Melambangkan kesucian hati, keadilan, dan pengendalian diri seorang pemimpin."
    },
    "batik-megamendung": {
        "nama": "Batik Mega Mendung",
        "asal": "Cirebon, Jawa Barat",
        "filosofi": "Berbentuk gumpalan awan bergradasi. Melambangkan pembawa hujan yang menyejukkan—simbol kesabaran, ketenangan batin, dan kebijaksanaan."
    },
    "batik-parang": {
        "nama": "Batik Parang",
        "asal": "Yogyakarta & Surakarta",
        "filosofi": "Berasal dari kata 'pereng' (lereng). Pola huruf S diagonal yang tak terputus melambangkan ombak samudra—semangat pantang menyerah dan kesinambungan."
    },
    "batik-sidomukti": {
        "nama": "Batik Sidomukti",
        "asal": "Surakarta & Yogyakarta",
        "filosofi": "Berasal dari kata 'sido' (terlaksana) dan 'mukti' (bahagia/mulia). Lazim dipakai dalam upacara pernikahan adat Jawa sebagai doa hidup sejahtera."
    }
}

# --- LOAD MODEL & KELAS ---
@st.cache_resource
def load_batik_model():
    model = tf.keras.models.load_model("model_batik.keras")
    with open("class_names.json", "r") as f:
        class_names = json.load(f)

    last_conv_layer = None
    for layer in reversed(model.layers):
        if len(layer.output.shape) == 4:
            last_conv_layer = layer.name
            break
    return model, class_names, last_conv_layer

model, class_names, last_conv_layer = load_batik_model()

# --- FUNGSI GRAD-CAM ---
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index):
    model_input = model.inputs[0] if isinstance(model.inputs, list) else model.inputs
    grad_model = tf.keras.models.Model(
        inputs=model_input,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(img_array)
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def create_gradcam_overlay(orig_img_pil, heatmap, alpha=0.45):
    orig_array = np.array(orig_img_pil, dtype=np.float32)
    heatmap_uint8 = np.uint8(255 * heatmap)
    jet = mpl.colormaps["jet"]
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap_uint8]

    jet_img = tf.keras.utils.array_to_img(jet_heatmap)
    jet_img = jet_img.resize(orig_img_pil.size)
    jet_array = tf.keras.utils.img_to_array(jet_img)

    superimposed = jet_array * alpha + orig_array
    return tf.keras.utils.array_to_img(superimposed)

# --- TOP NAVIGATION BAR ---
nav_left, nav_mid, nav_right1, nav_right2 = st.columns([3.5, 2.5, 1.3, 1.4], vertical_alignment="center")

with nav_left:
    st.markdown("""
    <div class="brand-bar">
        <span class="brand-name">batik.vision</span>
        <span class="pill">EfficientNetV2B0</span>
    </div>
    """, unsafe_allow_html=True)

with nav_right1:
    with st.popover("8 Motif", use_container_width=True):
        st.markdown('<div class="section-label">Kelas Terkurasi</div>', unsafe_allow_html=True)
        pills_html = "".join([f'<span class="pill-muted">{v["nama"]}</span>' for v in BATIK_INFO.values()])
        st.markdown(pills_html, unsafe_allow_html=True)

with nav_right2:
    with st.popover("Konfigurasi", use_container_width=True):
        show_gradcam = st.toggle("Overlay Grad-CAM", value=True)
        gemini_api_key = None
        try:
            gemini_api_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            pass
        if not gemini_api_key:
            gemini_api_key = st.text_input("Gemini API Key", type="password")
        else:
            st.caption("Gemini API Key terhubung via Secrets.")

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# --- BENTO HERO (INPUT & RINGKASAN ARSITEKTUR) ---
hero_left, hero_right = st.columns([1.45, 1], gap="medium")

with hero_left:
    with st.container(border=True):
        st.markdown('<div class="section-label">01 / Input Citra</div>', unsafe_allow_html=True)
        st.markdown('<h1 style="font-size: 2.1rem; margin: 0 0 0.4rem 0;">Identifikasi Motif Batik</h1>', unsafe_allow_html=True)
        st.markdown(
            '<p style="color:#A8A39B; font-size:0.93rem; margin-bottom:1rem; line-height:1.55;">'
            'Unggah foto kain atau pakaian batik untuk memetakan pola motif secara visual dan berdiskusi dengan asisten kurator.'
            '</p>',
            unsafe_allow_html=True
        )
        input_mode = st.radio("Sumber gambar", ["Unggah File", "Kamera"], horizontal=True, label_visibility="collapsed")
        if input_mode == "Unggah File":
            uploaded_file = st.file_uploader("Pilih JPG atau PNG", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        else:
            uploaded_file = st.camera_input("Ambil gambar", label_visibility="collapsed")

with hero_right:
    with st.container(border=True):
        st.markdown('<div class="section-label">02 / Spesifikasi Model</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="margin: 0.4rem 0 0.9rem 0;">
            <div style="display:flex; justify-content:space-between; padding:0.45rem 0; border-bottom:1px solid rgba(255,255,255,0.06); font-size:0.86rem;">
                <span style="color:#8E8A82;">Backbone</span>
                <span class="mono" style="color:#EDEAE4;">EfficientNetV2B0</span>
            </div>
            <div style="display:flex; justify-content:space-between; padding:0.45rem 0; border-bottom:1px solid rgba(255,255,255,0.06); font-size:0.86rem;">
                <span style="color:#8E8A82;">Validasi Akurasi</span>
                <span class="mono" style="color:#E2AA66;">72.7% (8 kelas)</span>
            </div>
            <div style="display:flex; justify-content:space-between; padding:0.45rem 0; border-bottom:1px solid rgba(255,255,255,0.06); font-size:0.86rem;">
                <span style="color:#8E8A82;">Explainability</span>
                <span class="mono" style="color:#EDEAE4;">Grad-CAM (4D Conv)</span>
            </div>
            <div style="display:flex; justify-content:space-between; padding:0.45rem 0; font-size:0.86rem;">
                <span style="color:#8E8A82;">Kurator LLM</span>
                <span class="mono" style="color:#EDEAE4;">gemini-3.5-flash-lite</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('<div class="section-label" style="margin-top:0.5rem;">Cakupan Dataset</div>', unsafe_allow_html=True)
        st.markdown(
            '<span class="pill-muted">Bali</span><span class="pill-muted">Betawi</span>'
            '<span class="pill-muted">Celup</span><span class="pill-muted">Garutan</span>'
            '<span class="pill-muted">Kawung</span><span class="pill-muted">Mega Mendung</span>'
            '<span class="pill-muted">Parang</span><span class="pill-muted">Sidomukti</span>',
            unsafe_allow_html=True
        )

# --- HASIL ANALISIS & CHAT (MUNCUL SAAT ADA GAMBAR) ---
if uploaded_file is not None:
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("last_file_id") != file_id:
        st.session_state.last_file_id = file_id
        st.session_state.messages = []

    image = Image.open(uploaded_file).convert("RGB")
    img_resized = image.resize((224, 224))
    img_array = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)

    with st.spinner("Memproses pola..."):
        preds = model.predict(img_array, verbose=0)[0]
        top3_indices = np.argsort(preds)[::-1][:3]
        best_idx = top3_indices[0]
        best_class = class_names[best_idx]
        best_conf = preds[best_idx] * 100

    info = BATIK_INFO.get(best_class, {"nama": best_class, "asal": "-", "filosofi": "-"})

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    res_left, res_right = st.columns([1, 1.3], gap="medium")

    with res_left:
        with st.container(border=True):
            st.markdown('<div class="section-label">03 / Visualisasi Fokus AI</div>', unsafe_allow_html=True)
            if show_gradcam and last_conv_layer:
                heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer, best_idx)
                overlay_img = create_gradcam_overlay(image, heatmap)
                st.image(overlay_img, use_container_width=True)
                st.caption("Area berwarna hangat menandai fitur motif yang paling memengaruhi prediksi.")
            else:
                st.image(image, use_container_width=True)

    with res_right:
        with st.container(border=True):
            st.markdown('<div class="section-label">04 / Hasil Klasifikasi</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.6rem;">
                <h2 style="margin:0; font-size:1.75rem;">{info['nama']}</h2>
                <span class="pill">{best_conf:.1f}% confidence</span>
            </div>
            <div style="margin-bottom:0.9rem;">
                <span class="pill-muted">Asal: {info['asal']}</span>
            </div>
            <p style="color:#C8C3BA; font-size:0.92rem; line-height:1.6; margin-bottom:1.25rem;">
                {info['filosofi']}
            </p>
            """, unsafe_allow_html=True)

            st.markdown('<div class="section-label">Distribusi Top-3</div>', unsafe_allow_html=True)
            for rank, idx in enumerate(top3_indices, start=1):
                cls_name = class_names[idx]
                pretty_name = BATIK_INFO.get(cls_name, {}).get("nama", cls_name)
                pct = float(preds[idx]) * 100
                st.markdown(f"""
                <div class="prob-item">
                    <div class="prob-top">
                        <span><span class="prob-idx">0{rank}</span>{pretty_name}</span>
                        <span class="prob-pct">{pct:.1f}%</span>
                    </div>
                    <div class="prob-bar-bg">
                        <div class="prob-bar-fill" style="width: {pct:.1f}%;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # --- BENTO CHAT KURATOR ---
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="section-label">05 / Konsultasi Kurator</div>', unsafe_allow_html=True)
        st.markdown(f'<h3 style="margin:0 0 0.75rem 0; font-size:1.35rem;">Diskusi seputar {info["nama"]}</h3>', unsafe_allow_html=True)

        if not gemini_api_key:
            st.caption("Tambahkan Gemini API Key di menu Konfigurasi (pojok kanan atas) untuk mengaktifkan tanya-jawab.")
        else:
            if "messages" not in st.session_state:
                st.session_state.messages = []

            q_cols = st.columns(3)
            quick_prompt = None
            if q_cols[0].button("Padu padan & acara"):
                quick_prompt = f"{info['nama']} cocok dipakai ke acara apa saja dan bagaimana padu padan busananya?"
            if q_cols[1].button("Perawatan kain"):
                quick_prompt = f"Bagaimana cara mencuci dan merawat kain {info['nama'].lower()} agar warnanya tetap awet?"
            if q_cols[2].button("Sejarah motif"):
                quick_prompt = f"Ceritakan sejarah singkat dan konteks budaya {info['nama']} secara ringkas."

            for msg in st.session_state.messages:
                avatar_icon = ":material/person:" if msg["role"] == "user" else ":material/menu_book:"
                with st.chat_message(msg["role"], avatar=avatar_icon):
                    st.markdown(msg["content"])

            user_prompt = st.chat_input(f"Tanyakan tentang {info['nama']}...")
            prompt_to_send = quick_prompt or user_prompt

            if prompt_to_send:
                st.session_state.messages.append({"role": "user", "content": prompt_to_send})
                with st.chat_message("user", avatar=":material/person:"):
                    st.markdown(prompt_to_send)

                with st.chat_message("assistant", avatar=":material/menu_book:"):
                    with st.spinner("Menyusun jawaban..."):
                        try:
                            client = genai.Client(api_key=gemini_api_key)
                            system_context = (
                                f"Kamu adalah kurator budaya dan penasihat busana ahli Batik Indonesia. "
                                f"Pengguna baru saja memindai kain batik dan model Computer Vision mendeteksi motif '{info['nama']}' "
                                f"(asal: {info['asal']}) dengan keyakinan {best_conf:.1f}%. "
                                f"Jawab pertanyaan pengguna dalam bahasa Indonesia yang lugas, ringkas, dan tanpa emoji.\n\n"
                                f"Pertanyaan pengguna: {prompt_to_send}"
                            )
                            response = client.models.generate_content(
                                model="gemini-3.5-flash-lite",
                                contents=system_context
                            )
                            reply = response.text
                            st.markdown(reply)
                            st.session_state.messages.append({"role": "assistant", "content": reply})
                        except Exception as e:
                            st.error(f"Gagal menghubungi Gemini API: {e}")