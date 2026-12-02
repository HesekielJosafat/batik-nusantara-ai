import json
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib as mpl
from PIL import Image
from google import genai

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Batik Nusantara — Identifikasi Motif & Kurasi Budaya",
    layout="wide"
)

# --- CUSTOM CSS (EDITORIAL / MUSEUM LOOKBOOK) ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600&display=swap');

html, body, [data-testid="stAppViewContainer"], .stMarkdown, .stRadio, .stCheckbox, .stTextInput, .stChatInput {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

h1, h2, .editorial-title {
    font-family: 'Playfair Display', serif !important;
    color: #1F1A17;
    letter-spacing: -0.01em;
}

.eyebrow {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #7C3F1D;
    margin-bottom: 0.25rem;
}

.subtitle {
    font-size: 1rem;
    color: #5C534A;
    max-width: 680px;
    line-height: 1.6;
    margin-bottom: 1.5rem;
}

.divider {
    border-top: 1px solid #E2D9CE;
    margin: 1.5rem 0;
}

.editorial-card {
    background-color: #F2ECE1;
    border-left: 3px solid #7C3F1D;
    padding: 1.15rem 1.35rem;
    border-radius: 2px;
    margin: 1rem 0 1.4rem 0;
}

.card-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #7C3F1D;
    margin-bottom: 0.2rem;
}

.card-text {
    font-size: 0.94rem;
    color: #2B2420;
    line-height: 1.6;
    margin-bottom: 0.85rem;
}

.card-text:last-child {
    margin-bottom: 0;
}

.prob-row {
    margin-bottom: 0.65rem;
}

.prob-header {
    display: flex;
    justify-content: space-between;
    font-size: 0.86rem;
    color: #2B2420;
    margin-bottom: 0.25rem;
    font-weight: 500;
}

.prob-track {
    width: 100%;
    height: 6px;
    background-color: #E6DDD0;
    border-radius: 1px;
    overflow: hidden;
}

.prob-fill {
    height: 100%;
    background-color: #7C3F1D;
}

.stButton > button {
    border-radius: 2px;
    border: 1px solid #D5C9BA;
    background-color: #FAF7F2;
    color: #1F1A17;
    font-size: 0.85rem;
    font-weight: 500;
    transition: border-color 0.2s, background-color 0.2s;
}

.stButton > button:hover {
    border-color: #7C3F1D;
    background-color: #F2ECE1;
    color: #7C3F1D;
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
        "asal": "Nusantara (Palembang, Jawa, Kalimantan)",
        "filosofi": "Dibuat dengan teknik ikat-celup tanpa malam, menghasilkan gradasi warna dan pola melingkar organik yang melambangkan harmoni dalam keberagaman."
    },
    "batik-garutan": {
        "nama": "Batik Garutan",
        "asal": "Garut, Jawa Barat",
        "filosofi": "Berciri khas motif geometris miring atau flora-fauna dengan warna cerah seperti gading, merah, dan biru yang mencerminkan keceriaan masyarakat Priangan."
    },
    "batik-kawung": {
        "nama": "Batik Kawung",
        "asal": "Yogyakarta & Surakarta, Jawa Tengah",
        "filosofi": "Terinspirasi dari buah aren (kolang-kaling) yang tersusun simetris empat sisi. Melambangkan kesucian hati, keadilan, dan pengendalian diri seorang pemimpin."
    },
    "batik-megamendung": {
        "nama": "Batik Mega Mendung",
        "asal": "Cirebon, Jawa Barat",
        "filosofi": "Berbentuk gumpalan awan bergradasi. Melambangkan pembawa hujan yang menyejukkan—simbol kesabaran, ketenangan batin, dan kebijaksanaan."
    },
    "batik-parang": {
        "nama": "Batik Parang",
        "asal": "Yogyakarta & Surakarta, Jawa Tengah",
        "filosofi": "Berasal dari kata 'pereng' (lereng). Pola huruf S diagonal yang tak terputus melambangkan ombak samudra—semangat pantang menyerah dan kesinambungan."
    },
    "batik-sidomukti": {
        "nama": "Batik Sidomukti",
        "asal": "Surakarta & Yogyakarta, Jawa Tengah",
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

def create_gradcam_overlay(orig_img_pil, heatmap, alpha=0.42):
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

# --- SIDEBAR ---
with st.sidebar:
    st.markdown('<div class="eyebrow">Arsitektur Sistem</div>', unsafe_allow_html=True)
    st.markdown(
        "Klasifikasi citra berbasis **EfficientNetV2B0** untuk 8 motif ikonik, "
        "visualisasi fokus model dengan **Grad-CAM**, serta konsultasi konteks budaya melalui **Gemini**."
    )

    show_gradcam = st.checkbox("Tampilkan peta fokus Grad-CAM", value=True)

    gemini_api_key = None
    try:
        gemini_api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        pass

    if not gemini_api_key:
        gemini_api_key = st.text_input(
            "Gemini API Key",
            type="password",
            help="Diperlukan untuk mengaktifkan fitur tanya-jawab."
        )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Cakupan Motif</div>', unsafe_allow_html=True)
    motif_list = "\n".join([f"- {v['nama']}" for v in BATIK_INFO.values()])
    st.markdown(motif_list)

# --- HEADER UTAMA ---
st.markdown('<div class="eyebrow">Computer Vision & Cultural Assistant</div>', unsafe_allow_html=True)
st.markdown('<h1 class="editorial-title" style="margin-top:0;">Identifikasi Motif Batik Nusantara</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Unggah foto kain atau busana batik untuk mengenali corak motif, melihat area pola yang dibaca oleh jaringan saraf tiruan, serta mempelajari filosofi dan padu padannya.</p>',
    unsafe_allow_html=True
)

input_mode = st.radio("Metode Input", ["Unggah Foto", "Kamera"], horizontal=True)

uploaded_file = None
if input_mode == "Unggah Foto":
    uploaded_file = st.file_uploader("Pilih berkas citra (JPG / PNG)", type=["jpg", "jpeg", "png"])
else:
    uploaded_file = st.camera_input("Ambil gambar motif batik")

if uploaded_file is not None:
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("last_file_id") != file_id:
        st.session_state.last_file_id = file_id
        st.session_state.messages = []

    image = Image.open(uploaded_file).convert("RGB")
    img_resized = image.resize((224, 224))
    img_array = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)

    with st.spinner("Menganalisis pola motif..."):
        preds = model.predict(img_array, verbose=0)[0]
        top3_indices = np.argsort(preds)[::-1][:3]
        best_idx = top3_indices[0]
        best_class = class_names[best_idx]
        best_conf = preds[best_idx] * 100

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 1.25], gap="large")

    with col1:
        if show_gradcam and last_conv_layer:
            heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer, best_idx)
            overlay_img = create_gradcam_overlay(image, heatmap)
            st.image(overlay_img, caption="Grad-CAM — Area berwarna hangat menunjukkan bagian pola yang paling memengaruhi prediksi.", use_container_width=True)
        else:
            st.image(image, caption="Citra yang diunggah", use_container_width=True)

    with col2:
        info = BATIK_INFO.get(best_class, {"nama": best_class, "asal": "-", "filosofi": "-"})
        st.markdown('<div class="eyebrow">Hasil Identifikasi</div>', unsafe_allow_html=True)
        st.markdown(f'<h2 class="editorial-title" style="margin:0 0 0.3rem 0;">{info["nama"]}</h2>', unsafe_allow_html=True)
        st.markdown(f'<span style="font-size:0.92rem; color:#5C534A;">Keyakinan model: <strong style="color:#1F1A17;">{best_conf:.1f}%</strong></span>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="editorial-card">
            <div class="card-label">Asal Daerah</div>
            <div class="card-text">{info['asal']}</div>
            <div class="card-label">Makna & Filosofi</div>
            <div class="card-text">{info['filosofi']}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="eyebrow" style="margin-bottom:0.6rem;">Distribusi Probabilitas (Top 3)</div>', unsafe_allow_html=True)
        for idx in top3_indices:
            cls_name = class_names[idx]
            pretty_name = BATIK_INFO.get(cls_name, {}).get("nama", cls_name)
            pct = float(preds[idx]) * 100
            st.markdown(f"""
            <div class="prob-row">
                <div class="prob-header">
                    <span>{pretty_name}</span>
                    <span>{pct:.1f}%</span>
                </div>
                <div class="prob-track">
                    <div class="prob-fill" style="width: {pct:.1f}%;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # --- BAGIAN KONSULTASI KURATOR AI ---
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Asisten Kurator</div>', unsafe_allow_html=True)
    st.markdown(f'<h2 class="editorial-title" style="margin-top:0;">Tanya Jawab Seputar {info["nama"]}</h2>', unsafe_allow_html=True)

    if not gemini_api_key:
        st.markdown(
            '<p style="color:#7C3F1D; font-size:0.9rem;">Masukkan Gemini API Key pada panel samping untuk menggunakan fitur tanya-jawab.</p>',
            unsafe_allow_html=True
        )
    else:
        if "messages" not in st.session_state:
            st.session_state.messages = []

        q_cols = st.columns(3)
        quick_prompt = None
        if q_cols[0].button("Rekomendasi acara & padu padan"):
            quick_prompt = f"{info['nama']} cocok dipakai ke acara apa saja dan bagaimana padu padan busananya?"
        if q_cols[1].button("Panduan perawatan kain"):
            quick_prompt = f"Bagaimana cara mencuci dan merawat kain {info['nama']} agar warnanya tetap awet?"
        if q_cols[2].button("Sejarah & konteks budaya"):
            quick_prompt = f"Ceritakan sejarah singkat dan konteks budaya {info['nama']} secara ringkas dan informatif."

        for msg in st.session_state.messages:
            avatar_icon = ":material/person:" if msg["role"] == "user" else ":material/menu_book:"
            with st.chat_message(msg["role"], avatar=avatar_icon):
                st.markdown(msg["content"])

        user_prompt = st.chat_input(f"Ajukan pertanyaan tentang {info['nama']}...")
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
                            f"Jawab pertanyaan pengguna dalam bahasa Indonesia yang lugas, sopan, dan terstruktur tanpa emoji berlebihan.\n\n"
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