import json
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib as mpl
from PIL import Image
from google import genai

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Arsip Batik — Klasifikasi & Kurasi Motif",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CUSTOM CSS: SWISS ARCHIVAL / SPLIT-PANE ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@500;600;700&family=Hanken+Grotesk:wght@400;500;600&family=Space+Mono:wght@400;700&display=swap');

[data-testid="stAppViewContainer"] {
    background-color: #F3F2EE;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"], [data-testid="collapsedControl"] {
    display: none;
}

/* Tipografi (hindari selector 'span' agar ikon Material Streamlit aman) */
html, body, p, li, td, th, label, input, textarea, .stMarkdown {
    font-family: 'Hanken Grotesk', sans-serif;
    color: #141414;
}

h1, h2, h3, .archivo {
    font-family: 'Archivo', sans-serif !important;
    color: #141414;
    letter-spacing: -0.03em;
}

.mono {
    font-family: 'Space Mono', monospace !important;
}

.block-container {
    padding-top: 1.75rem !important;
    max-width: 1240px;
}

/* Masthead / Header Atas */
.masthead {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1.5px solid #141414;
    padding-bottom: 0.75rem;
    margin-bottom: 1.75rem;
}

.masthead-title {
    font-family: 'Archivo', sans-serif;
    font-weight: 700;
    font-size: 1.05rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #141414;
}

.masthead-meta {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #5C5A54;
}

.kicker {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #1B3B6F;
    margin-bottom: 0.35rem;
}

.hairline {
    border: none;
    border-top: 1px solid #D4D1C7;
    margin: 1.25rem 0;
}

.hairline-dark {
    border: none;
    border-top: 1.5px solid #141414;
    margin: 1.5rem 0;
}

/* Tabel Arsip (Landing & Metadata) */
.archive-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 0.5rem;
}

.archive-table th {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #6B6860;
    text-align: left;
    padding: 0.5rem 0;
    border-bottom: 1px solid #141414;
}

.archive-table td {
    font-size: 0.88rem;
    padding: 0.6rem 0.5rem 0.6rem 0;
    border-bottom: 1px solid #DCD9D0;
    vertical-align: top;
}

.meta-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    border-top: 1px solid #141414;
    border-bottom: 1px solid #141414;
    margin: 1rem 0 1.25rem 0;
}

.meta-cell {
    padding: 0.75rem 0.75rem 0.75rem 0;
}

.meta-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #6B6860;
    margin-bottom: 0.2rem;
}

.meta-val {
    font-size: 0.92rem;
    font-weight: 600;
    color: #141414;
}

/* Sharp Bar untuk Top 3 */
.rank-row {
    display: grid;
    grid-template-columns: 160px 1fr 56px;
    align-items: center;
    gap: 0.75rem;
    padding: 0.45rem 0;
    border-bottom: 1px solid #E2DFD6;
    font-size: 0.86rem;
}

.rank-track {
    width: 100%;
    height: 4px;
    background-color: #DCD9D0;
}

.rank-fill {
    height: 100%;
    background-color: #1B3B6F;
}

.rank-pct {
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    text-align: right;
    color: #141414;
}

/* Hilangkan radius pada tombol, uploader, input (Sharp Edges) */
.stButton > button, [data-testid="stPopover"] > button {
    border-radius: 0px !important;
    border: 1px solid #141414 !important;
    background-color: transparent !important;
    color: #141414 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    padding: 0.45rem 0.85rem !important;
    transition: background-color 0.15s, color 0.15s;
}

.stButton > button:hover, [data-testid="stPopover"] > button:hover {
    background-color: #1B3B6F !important;
    border-color: #1B3B6F !important;
    color: #F3F2EE !important;
}

[data-testid="stFileUploaderDropzone"] {
    border-radius: 0px !important;
    border: 1px dashed #8F8C84 !important;
    background-color: #EAE8E1 !important;
}

[data-testid="stChatInput"] > div {
    border-radius: 0px !important;
    border: 1px solid #141414 !important;
    background-color: #FAF9F6 !important;
}
</style>
""", unsafe_allow_html=True)

# --- DATABASE ENSIKLOPEDIA BATIK ---
BATIK_INFO = {
    "batik-bali": {
        "nama": "Batik Bali",
        "asal": "Bali",
        "ciri": "Flora, fauna & motif mitologi",
        "filosofi": "Memadukan motif tradisional dengan elemen alam dan mitologi Bali seperti burung bangau, kura-kura, atau naga yang melambangkan keseimbangan alam (Tri Hita Karana)."
    },
    "batik-betawi": {
        "nama": "Batik Betawi",
        "asal": "DKI Jakarta",
        "ciri": "Warna cerah, ikon budaya Jakarta",
        "filosofi": "Tampil dengan warna-warna cerah dan berani, sering menampilkan ikon budaya Betawi seperti Ondel-ondel, Tugu Monas, atau flora khas Jakarta sebagai wujud keterbukaan."
    },
    "batik-celup": {
        "nama": "Batik Celup (Jumputan)",
        "asal": "Palembang, Jawa & Kalimantan",
        "ciri": "Pola ikat-celup tanpa malam",
        "filosofi": "Dibuat dengan teknik ikat-celup tanpa malam, menghasilkan gradasi warna dan pola melingkar organik yang melambangkan harmoni dalam keberagaman."
    },
    "batik-garutan": {
        "nama": "Batik Garutan",
        "asal": "Garut, Jawa Barat",
        "ciri": "Geometris miring & warna gading",
        "filosofi": "Berciri khas motif geometris miring atau flora-fauna dengan warna cerah seperti gading, merah, dan biru yang mencerminkan keceriaan masyarakat Priangan."
    },
    "batik-kawung": {
        "nama": "Batik Kawung",
        "asal": "Yogyakarta & Surakarta",
        "ciri": "Empat bulatan simetris buah aren",
        "filosofi": "Terinspirasi dari buah aren (kolang-kaling) yang tersusun simetris empat sisi. Melambangkan kesucian hati, keadilan, dan pengendalian diri seorang pemimpin."
    },
    "batik-megamendung": {
        "nama": "Batik Mega Mendung",
        "asal": "Cirebon, Jawa Barat",
        "ciri": "Gumpalan awan bergradasi",
        "filosofi": "Berbentuk gumpalan awan bergradasi. Melambangkan pembawa hujan yang menyejukkan—simbol kesabaran, ketenangan batin, dan kebijaksanaan."
    },
    "batik-parang": {
        "nama": "Batik Parang",
        "asal": "Yogyakarta & Surakarta",
        "ciri": "Garis diagonal berulang menyerupai S",
        "filosofi": "Berasal dari kata 'pereng' (lereng). Pola huruf S diagonal yang tak terputus melambangkan ombak samudra—semangat pantang menyerah dan kesinambungan."
    },
    "batik-sidomukti": {
        "nama": "Batik Sidomukti",
        "asal": "Surakarta & Yogyakarta",
        "ciri": "Kisi belah ketupat cokelat sogan",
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

# --- MASTHEAD & KONTROL ATAS ---
m_left, m_right = st.columns([4, 1], vertical_alignment="bottom")
with m_left:
    st.markdown("""
    <div style="padding-bottom: 0.4rem;">
        <span class="masthead-title">ARSIP BATIK NUSANTARA</span>
        <span class="masthead-meta" style="margin-left: 1rem;">EFFICIENTNETV2B0 / GRAD-CAM / GEMINI</span>
    </div>
    """, unsafe_allow_html=True)

with m_right:
    with st.popover("Pengaturan", use_container_width=True):
        show_gradcam = st.checkbox("Aktifkan overlay Grad-CAM", value=True)
        gemini_api_key = None
        try:
            gemini_api_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            pass
        if not gemini_api_key:
            gemini_api_key = st.text_input("Gemini API Key", type="password")
        else:
            st.caption("API Key terhubung via Secrets.")

st.markdown('<hr class="hairline-dark" style="margin-top:0.3rem; margin-bottom:2rem;">', unsafe_allow_html=True)

# --- SPLIT-PANE WORKSPACE (KIRI: SPESIMEN, KANAN: ARSIP / ANALISIS) ---
left_pane, right_pane = st.columns([1, 1.35], gap="large")

with left_pane:
    st.markdown('<div class="kicker">Spesimen Citra</div>', unsafe_allow_html=True)
    st.markdown('<h1 style="font-size: 2.35rem; line-height: 1.08; margin: 0 0 0.75rem 0;">Klasifikasi<br>Motif Batik</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.94rem; color:#4A4843; line-height:1.6; margin-bottom:1.1rem;">'
        'Unggah dokumentasi kain atau busana batik. Sistem akan memetakan pola visual ke salah satu dari 8 motif ikonik Indonesia.'
        '</p>',
        unsafe_allow_html=True
    )

    input_mode = st.radio("Metode", ["Unggah Berkas", "Kamera"], horizontal=True, label_visibility="collapsed")
    if input_mode == "Unggah Berkas":
        uploaded_file = st.file_uploader("Pilih JPG atau PNG", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    else:
        uploaded_file = st.camera_input("Ambil gambar", label_visibility="collapsed")

    if uploaded_file is not None:
        file_id = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.get("last_file_id") != file_id:
            st.session_state.last_file_id = file_id
            st.session_state.messages = []

        image = Image.open(uploaded_file).convert("RGB")
        img_resized = image.resize((224, 224))
        img_array = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)

        with st.spinner("Mengidentifikasi pola..."):
            preds = model.predict(img_array, verbose=0)[0]
            top3_indices = np.argsort(preds)[::-1][:3]
            best_idx = top3_indices[0]
            best_class = class_names[best_idx]
            best_conf = preds[best_idx] * 100

        st.markdown('<hr class="hairline">', unsafe_allow_html=True)
        if show_gradcam and last_conv_layer:
            st.markdown('<div class="kicker">Peta Fokus Grad-CAM</div>', unsafe_allow_html=True)
            heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer, best_idx)
            overlay_img = create_gradcam_overlay(image, heatmap)
            st.image(overlay_img, use_container_width=True)
            st.caption("Spektrum merah menandai area motif yang paling menentukan klasifikasi.")
        else:
            st.markdown('<div class="kicker">Citra Asli</div>', unsafe_allow_html=True)
            st.image(image, use_container_width=True)

with right_pane:
    if uploaded_file is None:
        # STATE AWAL: TABEL INDEKS MOTIF (TANPA BENTO)
        st.markdown('<div class="kicker">Indeks Cakupan Model</div>', unsafe_allow_html=True)
        st.markdown('<h2 style="font-size:1.5rem; margin:0 0 0.5rem 0;">Delapan Motif Terkurasi</h2>', unsafe_allow_html=True)
        st.markdown(
            '<p style="font-size:0.9rem; color:#4A4843; line-height:1.55; margin-bottom:1rem;">'
            'Model dilatih menggunakan <i>EfficientNetV2B0</i> dengan akurasi validasi 72.7% pada delapan motif yang memiliki identitas geometris dan visual paling terpisah.'
            '</p>',
            unsafe_allow_html=True
        )

        rows_html = ""
        for idx, (key, item) in enumerate(BATIK_INFO.items(), start=1):
            rows_html += (
                f"<tr>"
                f"<td class='mono' style='color:#6B6860; width:36px;'>0{idx}</td>"
                f"<td style='font-weight:600;'>{item['nama']}</td>"
                f"<td style='color:#4A4843;'>{item['asal']}</td>"
                f"<td style='color:#4A4843;'>{item['ciri']}</td>"
                f"</tr>"
            )

        st.markdown(f"""
        <table class="archive-table">
            <thead>
                <tr>
                    <th>No</th>
                    <th>Motif</th>
                    <th>Asal</th>
                    <th>Karakteristik</th>
                </tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>
        """, unsafe_allow_html=True)

        st.markdown('<hr class="hairline">', unsafe_allow_html=True)
        st.markdown(
            '<p class="mono" style="font-size:0.76rem; color:#6B6860;">'
            'STATUS: MENUNGGU BERKAS CITRA DI PANEL KIRI UNTUK MEMULAI ANALISIS.'
            '</p>',
            unsafe_allow_html=True
        )

    else:
        # STATE HASIL: LEMBAR ANALISIS & KURATOR
        info = BATIK_INFO.get(best_class, {"nama": best_class, "asal": "-", "ciri": "-", "filosofi": "-"})
        st.markdown('<div class="kicker">Laporan Identifikasi</div>', unsafe_allow_html=True)
        st.markdown(f'<h2 style="font-size:2.1rem; margin:0;">{info["nama"]}</h2>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="meta-grid">
            <div class="meta-cell">
                <div class="meta-label">Keyakinan Model</div>
                <div class="meta-val mono" style="color:#1B3B6F;">{best_conf:.1f}%</div>
            </div>
            <div class="meta-cell">
                <div class="meta-label">Asal Daerah</div>
                <div class="meta-val">{info['asal']}</div>
            </div>
            <div class="meta-cell">
                <div class="meta-label">Ciri Utama</div>
                <div class="meta-val">{info['ciri']}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="kicker">Filosofi & Makna</div>', unsafe_allow_html=True)
        st.markdown(f'<p style="font-size:0.95rem; line-height:1.65; color:#22211E; margin-bottom:1.4rem;">{info["filosofi"]}</p>', unsafe_allow_html=True)

        st.markdown('<div class="kicker">Distribusi Probabilitas</div>', unsafe_allow_html=True)
        for idx in top3_indices:
            cls_name = class_names[idx]
            pretty_name = BATIK_INFO.get(cls_name, {}).get("nama", cls_name)
            pct = float(preds[idx]) * 100
            st.markdown(f"""
            <div class="rank-row">
                <span style="font-weight:500;">{pretty_name}</span>
                <div class="rank-track"><div class="rank-fill" style="width:{pct:.1f}%;"></div></div>
                <span class="rank-pct">{pct:.1f}%</span>
            </div>
            """, unsafe_allow_html=True)

        # --- DIALOG KURATOR ---
        st.markdown('<hr class="hairline-dark">', unsafe_allow_html=True)
        st.markdown('<div class="kicker">Kurator Interaktif</div>', unsafe_allow_html=True)
        st.markdown(f'<h3 style="font-size:1.25rem; margin:0 0 0.75rem 0;">Tanya Jawab — {info["nama"]}</h3>', unsafe_allow_html=True)

        if not gemini_api_key:
            st.caption("Masukkan Gemini API Key pada menu Pengaturan di pojok kanan atas untuk mengaktifkan kurator interaktif.")
        else:
            if "messages" not in st.session_state:
                st.session_state.messages = []

            q_cols = st.columns(3)
            quick_prompt = None
            if q_cols[0].button("Padu padan acara"):
                quick_prompt = f"{info['nama']} cocok dipakai ke acara apa saja dan bagaimana padu padan busananya?"
            if q_cols[1].button("Perawatan kain"):
                quick_prompt = f"Bagaimana cara mencuci dan merawat kain {info['nama'].lower()} agar warnanya tetap awet?"
            if q_cols[2].button("Sejarah singkat"):
                quick_prompt = f"Ceritakan sejarah singkat dan konteks budaya {info['nama']} secara ringkas."

            for msg in st.session_state.messages:
                avatar_icon = ":material/person:" if msg["role"] == "user" else ":material/menu_book:"
                with st.chat_message(msg["role"], avatar=avatar_icon):
                    st.markdown(msg["content"])

            user_prompt = st.chat_input(f"Ajukan pertanyaan seputar {info['nama']}...")
            prompt_to_send = quick_prompt or user_prompt

            if prompt_to_send:
                st.session_state.messages.append({"role": "user", "content": prompt_to_send})
                with st.chat_message("user", avatar=":material/person:"):
                    st.markdown(prompt_to_send)

                with st.chat_message("assistant", avatar=":material/menu_book:"):
                    with st.spinner("Menyusun catatan..."):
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