import json
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib as mpl
from PIL import Image
from google import genai

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Batik Nusantara AI",
    page_icon="🇮🇩",
    layout="wide"
)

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
        "filosofi": "Tampil dengan warna-warna cerah dan berani, sering menampilkan ikon budaya Betawi seperti Ondel-ondel, Tugu Monas, atau flora khas Jakarta sebagai wujud keterbukaan dan keceriaan."
    },
    "batik-celup": {
        "nama": "Batik Celup (Jumputan)",
        "asal": "Nusantara (Populer di Palembang, Jawa, & Kalimantan)",
        "filosofi": "Dibuat dengan teknik ikat-celup tanpa malam/canting, menghasilkan gradasi warna dan pola melingkar organik yang melambangkan harmoni dalam keberagaman."
    },
    "batik-garutan": {
        "nama": "Batik Garutan",
        "asal": "Garut, Jawa Barat",
        "filosofi": "Berciri khas motif geometris miring atau flora-fauna dengan warna cerah seperti gading, merah, dan biru yang mencerminkan kegembiraan masyarakat Priangan."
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
        "filosofi": "Berasal dari kata 'pereng' (lereng). Pola huruf S diagonal yang tak terputus melambangkan ombak samudra—semangat pantang menyerah dan kesinambungan perjuangan."
    },
    "batik-sidomukti": {
        "nama": "Batik Sidomukti",
        "asal": "Surakarta & Yogyakarta, Jawa Tengah",
        "filosofi": "Berasal dari kata 'sido' (terlaksana) dan 'mukti' (bahagia/mulia). Sering dipakai dalam upacara pernikahan adat Jawa sebagai doa agar pengantin hidup bahagia dan sejahtera."
    }
}

# --- LOAD MODEL & KELAS (DI-CACHE AGAR CEPAT) ---
@st.cache_resource
def load_batik_model():
    model = tf.keras.models.load_model("model_batik.keras")
    with open("class_names.json", "r") as f:
        class_names = json.load(f)

    # Cari layer konvolusi terakhir untuk Grad-CAM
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

# --- SIDEBAR ---
st.sidebar.title("⚙️ Pengaturan & Info")
st.sidebar.markdown(
    "Aplikasi ini menggunakan **EfficientNetV2B0** untuk mengenali 8 motif batik ikonik, "
    "**Grad-CAM** untuk visualisasi fokus AI, dan **Gemini AI** sebagai asisten budaya."
)

show_gradcam = st.sidebar.checkbox("Tampilkan Heatmap Grad-CAM", value=True)

# Ambil API Key dari Streamlit Secrets (untuk deploy) atau input manual (untuk lokal)
gemini_api_key = None
try:
    gemini_api_key = st.secrets.get("GEMINI_API_KEY")
except Exception:
    pass

if not gemini_api_key:
    gemini_api_key = st.sidebar.text_input(
        "Masukkan Gemini API Key (untuk fitur Chat)",
        type="password",
        help="Dapatkan gratis di aistudio.google.com"
    )

st.sidebar.markdown("---")
st.sidebar.markdown("**8 Motif yang Didukung:**")
for k, v in BATIK_INFO.items():
    st.sidebar.markdown(f"- {v['nama']}")

# --- HALAMAN UTAMA ---
st.title("🇮🇩 Batik Nusantara AI: Deteksi Motif & Asisten Budaya")
st.write("Unggah foto kain atau pakaian batik untuk mengetahui nama motif, fokus penglihatan AI, filosofi, dan konsultasi padu-padan busana!")

input_mode = st.radio("Pilih metode input gambar:", ["📁 Unggah Foto", "📷 Gunakan Kamera"], horizontal=True)

uploaded_file = None
if input_mode == "📁 Unggah Foto":
    uploaded_file = st.file_uploader("Pilih file gambar (JPG/PNG)", type=["jpg", "jpeg", "png"])
else:
    uploaded_file = st.camera_input("Arahkan kamera ke motif batik")

if uploaded_file is not None:
    # Reset chat jika gambar berubah
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("last_file_id") != file_id:
        st.session_state.last_file_id = file_id
        st.session_state.messages = []

    image = Image.open(uploaded_file).convert("RGB")
    img_resized = image.resize((224, 224))
    img_array = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)

    # Prediksi
    with st.spinner("Menganalisis motif batik..."):
        preds = model.predict(img_array, verbose=0)[0]
        top3_indices = np.argsort(preds)[::-1][:3]
        best_idx = top3_indices[0]
        best_class = class_names[best_idx]
        best_conf = preds[best_idx] * 100

    # Tampilkan Gambar & Hasil
    col1, col2 = st.columns([1, 1.2])

    with col1:
        if show_gradcam and last_conv_layer:
            heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer, best_idx)
            overlay_img = create_gradcam_overlay(image, heatmap)
            st.image(overlay_img, caption="Visualisasi Grad-CAM (Area merah = fokus utama AI)", use_container_width=True)
        else:
            st.image(image, caption="Gambar yang diunggah", use_container_width=True)

    with col2:
        info = BATIK_INFO.get(best_class, {"nama": best_class, "asal": "-", "filosofi": "-"})
        st.subheader(f"✨ Hasil Deteksi: {info['nama']}")
        st.metric("Tingkat Keyakinan AI", f"{best_conf:.1f}%")

        st.info(f"**📍 Asal Daerah:** {info['asal']}\n\n**📜 Filosofi:** {info['filosofi']}")

        st.write("**Top-3 Kemungkinan Motif:**")
        for idx in top3_indices:
            cls_name = class_names[idx]
            pretty_name = BATIK_INFO.get(cls_name, {}).get("nama", cls_name)
            prob = float(preds[idx])
            st.progress(prob, text=f"{pretty_name}: {prob*100:.1f}%")

    # --- BAGIAN ASISTEN CHAT GEMINI AI ---
    st.markdown("---")
    st.subheader(f"💬 Tanya Asisten AI tentang {info['nama']}")

    if not gemini_api_key:
        st.warning("Masukkan **Gemini API Key** di sidebar sebelah kiri untuk mengaktifkan fitur tanya-jawab interaktif.")
    else:
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Tombol pertanyaan cepat
        st.write("Contoh pertanyaan cepat:")
        q_cols = st.columns(3)
        quick_prompt = None
        if q_cols[0].button("👔 Cocok untuk acara apa?"):
            quick_prompt = f"{info['nama']} cocok dipakai ke acara apa saja dan padu padan busananya bagaimana?"
        if q_cols[1].button("🧺 Cara merawat kainnya?"):
            quick_prompt = f"Bagaimana cara mencuci dan merawat kain {info['nama'].lower()} agar warnanya awet?"
        if q_cols[2].button("📖 Ceritakan sejarahnya"):
            quick_prompt = f"Ceritakan sejarah singkat dan makna filosofis {info['nama']} dengan bahasa yang menarik!"

        # Tampilkan riwayat chat
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_prompt = st.chat_input(f"Tanyakan apa saja tentang {info['nama']}...")
        prompt_to_send = quick_prompt or user_prompt

        if prompt_to_send:
            st.session_state.messages.append({"role": "user", "content": prompt_to_send})
            with st.chat_message("user"):
                st.markdown(prompt_to_send)

            with st.chat_message("assistant"):
                with st.spinner("Asisten AI sedang mengetik..."):
                    try:
                        client = genai.Client(api_key=gemini_api_key)
                        system_context = (
                            f"Kamu adalah kurator budaya dan penasihat mode (fashion stylist) ahli Batik Indonesia. "
                            f"Pengguna baru saja memindai kain batik dan model Computer Vision mendeteksi motif '{info['nama']}' "
                            f"(asal: {info['asal']}) dengan keyakinan {best_conf:.1f}%. "
                            f"Jawab pertanyaan pengguna dalam bahasa Indonesia yang ramah, informatif, dan ringkas.\n\n"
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