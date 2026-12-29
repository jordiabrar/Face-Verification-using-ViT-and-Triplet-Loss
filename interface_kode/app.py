import gc
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.models import vit_b_16


# ============================================================
# CONFIG
# ============================================================

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"

MODEL_PATHS = {
    "Random Negative Mining": MODEL_DIR / "best_vit_triplet_face_random.pt",
    "Semi-hard Negative Mining": MODEL_DIR / "best_vit_triplet_face_semi_hard.pt",
    "Hard Negative Mining": MODEL_DIR / "best_vit_triplet_face_hard.pt",
}

# Threshold hasil kalibrasi CelebA validation
# Sesuai hasil eksperimen yang digunakan pada penelitian.
THRESHOLDS = {
    "Random Negative Mining": {
        "t_lower": 0.376376,
        "t_upper": 0.743673,
    },
    "Semi-hard Negative Mining": {
        "t_lower": 0.326620,
        "t_upper": 0.722195,
    },
    "Hard Negative Mining": {
        "t_lower": 0.280150,
        "t_upper": 0.611915,
    },
}

IMAGE_SIZE = 224
EMBED_DIM = 256


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="Face Verification - ViT Triplet Loss",
    page_icon="👤",
    layout="wide",
)

st.markdown(
    """
    <style>
    .result-card {
        padding: 18px 20px;
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 14px;
        margin-bottom: 12px;
    }

    .score {
        font-size: 30px;
        font-weight: 700;
        margin: 4px 0 10px 0;
    }

    .decision {
        font-size: 30px;
        font-weight: 800;
        margin-top: 8px;
    }

    .same {
        color: #1f9d55;
    }

    .different {
        color: #d64545;
    }

    .uncertain {
        color: #d99000;
    }

    .small-note {
        color: #777;
        font-size: 13px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Face Verification dengan ViT + Cosine Triplet Loss")
st.caption(
    "Perbandingan Random, Semi-hard, dan Hard Negative Mining "
    "menggunakan Cosine Similarity dan Dual Threshold."
)


# ============================================================
# MODEL ARCHITECTURE
# Sama dengan model training penelitian
# ============================================================

class ViTFaceEmbedder(nn.Module):
    def __init__(self, embed_dim=256):
        super().__init__()

        # weights=None karena seluruh parameter akan dimuat
        # dari checkpoint hasil training.
        backbone = vit_b_16(weights=None)
        backbone.heads = nn.Identity()

        self.backbone = backbone

        self.projection = nn.Sequential(
            nn.Linear(768, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, embed_dim),
            nn.BatchNorm1d(embed_dim),
        )

    def forward(self, x):
        feats = self.backbone(x)

        # Kompatibilitas dengan kemungkinan output token sequence.
        if feats.ndim == 3:
            feats = feats[:, 0]

        emb = self.projection(feats)

        # L2 normalization seperti saat training/evaluasi.
        emb = F.normalize(emb, p=2, dim=1)

        return emb


# ============================================================
# PREPROCESSING
# Sama dengan eval_transform penelitian:
# Resize 256 -> CenterCrop 224 -> Normalize ImageNet
# ============================================================

eval_transform = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


# ============================================================
# DEVICE
# ============================================================

@st.cache_resource
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


DEVICE = get_device()


# ============================================================
# MODEL LOADER
# ============================================================

@st.cache_resource(show_spinner="Memuat model...")
def load_model(model_path_str: str):
    model_path = Path(model_path_str)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan:\n{model_path}"
        )

    model = ViTFaceEmbedder(embed_dim=EMBED_DIM)

    # Checkpoint penelitian memiliki struktur:
    # {
    #     "model": state_dict,
    #     "optimizer": ...,
    #     "scaler": ...,
    #     "scheduler": ...,
    #     ...
    # }
    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )

    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        # Fallback jika checkpoint hanya berupa state_dict.
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    model.to(DEVICE)

    return model


# ============================================================
# INFERENCE
# ============================================================

@torch.inference_mode()
def get_embedding(model, image: Image.Image):
    image = image.convert("RGB")
    tensor = eval_transform(image).unsqueeze(0).to(
        DEVICE,
        non_blocking=True,
    )

    embedding = model(tensor)

    return embedding


@torch.inference_mode()
def cosine_similarity(model, image1, image2):
    emb1 = get_embedding(model, image1)
    emb2 = get_embedding(model, image2)

    # Embedding sudah L2-normalized sehingga dot product
    # sama dengan cosine similarity.
    score = torch.sum(emb1 * emb2, dim=1).item()

    return float(score)


def make_decision(score, t_lower, t_upper):
    if score >= t_upper:
        return "SAME"

    if score <= t_lower:
        return "DIFFERENT"

    return "UNCERTAIN"


def decision_class(decision):
    if decision == "SAME":
        return "same"

    if decision == "DIFFERENT":
        return "different"

    return "uncertain"


def format_strategy_name(name):
    return name.replace(" Negative Mining", "")


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("Konfigurasi Pengujian")

strategy_options = [
    "Random Negative Mining",
    "Semi-hard Negative Mining",
    "Hard Negative Mining",
    "Bandingkan Ketiganya",
]

selected_strategy = st.sidebar.selectbox(
    "Strategi Negative Mining",
    strategy_options,
    index=2,
)

st.sidebar.markdown("---")
st.sidebar.subheader("Perangkat")

device_label = str(DEVICE)
if DEVICE.type == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    st.sidebar.success(f"GPU: {gpu_name}")
else:
    st.sidebar.info("CPU digunakan")

st.sidebar.markdown("---")
st.sidebar.subheader("Dual Threshold")

if selected_strategy != "Bandingkan Ketiganya":
    threshold_info = THRESHOLDS[selected_strategy]

    st.sidebar.metric(
        "Batas Atas (T_upper)",
        f"{threshold_info['t_upper']:.6f}",
    )

    st.sidebar.metric(
        "Batas Bawah (T_lower)",
        f"{threshold_info['t_lower']:.6f}",
    )
else:
    for strategy_name, values in THRESHOLDS.items():
        st.sidebar.write(
            f"**{format_strategy_name(strategy_name)}**"
        )
        st.sidebar.write(
            f"T_upper = `{values['t_upper']:.6f}`"
        )
        st.sidebar.write(
            f"T_lower = `{values['t_lower']:.6f}`"
        )


# ============================================================
# INPUT CITRA
# ============================================================

st.subheader("Input Citra")

col1, col2 = st.columns(2)

with col1:
    uploaded_1 = st.file_uploader(
        "Citra 1 (Anchor / Referensi)",
        type=["jpg", "jpeg", "png", "webp"],
        key="image_1",
    )

with col2:
    uploaded_2 = st.file_uploader(
        "Citra 2 (Target / Uji)",
        type=["jpg", "jpeg", "png", "webp"],
        key="image_2",
    )

image1 = None
image2 = None

if uploaded_1 is not None:
    image1 = Image.open(uploaded_1).convert("RGB")
    with col1:
        st.image(
            image1,
            caption="Citra 1: Anchor / Referensi",
            use_container_width=True,
        )

if uploaded_2 is not None:
    image2 = Image.open(uploaded_2).convert("RGB")
    with col2:
        st.image(
            image2,
            caption="Citra 2: Target / Uji",
            use_container_width=True,
        )


# ============================================================
# MAIN BUTTON
# ============================================================

verify_button = st.button(
    "🔍 Verifikasi Wajah",
    type="primary",
    use_container_width=True,
)


# ============================================================
# VALIDATION INPUT
# ============================================================

if verify_button:

    if image1 is None or image2 is None:
        st.warning(
            "Silakan masukkan Citra 1 dan Citra 2 terlebih dahulu."
        )
        st.stop()


    # ========================================================
    # ONE MODEL
    # ========================================================

    if selected_strategy != "Bandingkan Ketiganya":

        model_path = MODEL_PATHS[selected_strategy]

        if not model_path.exists():
            st.error(
                "File checkpoint belum ditemukan.\n\n"
                f"`{model_path}`"
            )
            st.stop()

        try:
            model = load_model(str(model_path))

            with st.spinner(
                f"Menghitung embedding dengan "
                f"{format_strategy_name(selected_strategy)}..."
            ):
                score = cosine_similarity(
                    model,
                    image1,
                    image2,
                )

            thresholds = THRESHOLDS[selected_strategy]

            decision = make_decision(
                score,
                t_lower=thresholds["t_lower"],
                t_upper=thresholds["t_upper"],
            )

            css_class = decision_class(decision)

            st.markdown("---")
            st.subheader(
                f"Hasil: {format_strategy_name(selected_strategy)}"
            )

            output_col1, output_col2, output_col3 = st.columns(3)

            with output_col1:
                st.metric(
                    "Cosine Similarity",
                    f"{score:.6f}",
                )

            with output_col2:
                st.metric(
                    "Batas Atas",
                    f"{thresholds['t_upper']:.6f}",
                )

            with output_col3:
                st.metric(
                    "Batas Bawah",
                    f"{thresholds['t_lower']:.6f}",
                )

            st.markdown(
                f"""
                <div class="result-card">
                    <div>Keputusan Akhir</div>
                    <div class="decision {css_class}">
                        {decision}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Transparansi aturan keputusan
            if decision == "SAME":
                explanation = (
                    f"Skor {score:.6f} >= T_upper "
                    f"{thresholds['t_upper']:.6f}"
                )
                st.success(explanation)

            elif decision == "DIFFERENT":
                explanation = (
                    f"Skor {score:.6f} <= T_lower "
                    f"{thresholds['t_lower']:.6f}"
                )
                st.error(explanation)

            else:
                explanation = (
                    f"T_lower {thresholds['t_lower']:.6f} "
                    f"< skor {score:.6f} < "
                    f"T_upper {thresholds['t_upper']:.6f}"
                )
                st.warning(explanation)

            st.caption(
                "Threshold berasal dari kalibrasi CelebA validation "
                "dan tidak dikalibrasi ulang pada citra input."
            )

        except Exception as exc:
            st.exception(exc)


    # ========================================================
    # COMPARE ALL MODELS
    # ========================================================

    else:

        st.markdown("---")
        st.subheader("Perbandingan Tiga Strategi Negative Mining")

        results = []

        progress = st.progress(0.0)

        for idx, strategy_name in enumerate(
            THRESHOLDS.keys(),
            start=1,
        ):

            model_path = MODEL_PATHS[strategy_name]

            if not model_path.exists():
                st.error(
                    f"Checkpoint tidak ditemukan:\n"
                    f"{model_path}"
                )
                st.stop()

            try:
                model = load_model(str(model_path))

                with st.spinner(
                    f"Evaluasi {format_strategy_name(strategy_name)}..."
                ):
                    score = cosine_similarity(
                        model,
                        image1,
                        image2,
                    )

                threshold_info = THRESHOLDS[strategy_name]

                decision = make_decision(
                    score,
                    t_lower=threshold_info["t_lower"],
                    t_upper=threshold_info["t_upper"],
                )

                results.append(
                    {
                        "strategy": strategy_name,
                        "score": score,
                        "t_lower": threshold_info["t_lower"],
                        "t_upper": threshold_info["t_upper"],
                        "decision": decision,
                    }
                )

                progress.progress(idx / 3)

            except Exception as exc:
                st.exception(exc)
                st.stop()

        progress.empty()

        # ====================================================
        # SUMMARY TABLE
        # ====================================================

        st.markdown("### Ringkasan")

        table_header = st.columns(4)

        table_header[0].markdown("**Strategi**")
        table_header[1].markdown("**Cosine Similarity**")
        table_header[2].markdown("**Dual Threshold**")
        table_header[3].markdown("**Keputusan**")

        for result in results:

            cols = st.columns(4)

            cols[0].write(
                format_strategy_name(result["strategy"])
            )

            cols[1].write(
                f"**{result['score']:.6f}**"
            )

            cols[2].write(
                f"Lower: `{result['t_lower']:.6f}`\n\n"
                f"Upper: `{result['t_upper']:.6f}`"
            )

            css_class = decision_class(result["decision"])

            cols[3].markdown(
                f"""
                <div class="decision {css_class}">
                    {result["decision"]}
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ====================================================
        # DETAIL CARDS
        # ====================================================

        st.markdown("---")
        st.markdown("### Detail Hasil")

        detail_cols = st.columns(3)

        for idx, result in enumerate(results):
            with detail_cols[idx]:

                css_class = decision_class(
                    result["decision"]
                )

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div>
                            <b>
                                {format_strategy_name(result["strategy"])}
                            </b>
                        </div>

                        <div class="score">
                            {result["score"]:.6f}
                        </div>

                        <div>
                            T_lower:
                            <b>{result["t_lower"]:.6f}</b>
                        </div>

                        <div>
                            T_upper:
                            <b>{result["t_upper"]:.6f}</b>
                        </div>

                        <div class="decision {css_class}">
                            {result["decision"]}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.caption(
            "Ketiga threshold di atas berasal dari kalibrasi CelebA "
            "validation untuk masing-masing model. Pengujian citra "
            "di Streamlit tidak melakukan kalibrasi ulang."
        )


# ============================================================
# FOOTER INFORMATION
# ============================================================

st.markdown("---")
st.markdown(
    """
    **Pipeline pengujian**

    Citra 1 + Citra 2
    → preprocessing evaluasi
    → ViT-B/16
    → projection head 768 → 512 → 256
    → L2 normalization
    → Cosine Similarity
    → Dual Threshold
    → SAME / UNCERTAIN / DIFFERENT
    """
)

st.caption(
    "Catatan: aplikasi ini merupakan antarmuka inferensi. "
    "Nilai threshold sudah ditetapkan dari proses kalibrasi "
    "validation pada eksperimen penelitian."
)
