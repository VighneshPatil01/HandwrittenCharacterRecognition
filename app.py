"""Streamlit web application for Handwritten Character and Word Recognition."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw

from src.dataset import (
    DATASET_NAME,
    DATASET_PAPER_CITATION,
    DATASET_SOURCE_URL,
    get_project_root,
)
from src.predict import load_char_model, predict_character, predict_word

st.set_page_config(
    page_title="Handwritten Character Recognition | CodeAlpha ML",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_cached_model():
    """Load and cache the trained PyTorch CNN checkpoint."""
    return load_char_model()


def load_metrics_report() -> dict[str, Any] | None:
    """Load saved evaluation metrics from reports/model_metrics.json."""
    metrics_path = get_project_root() / "reports" / "model_metrics.json"
    if not metrics_path.exists():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def _render_drawing_pad_widget() -> None:
    """Render a lightweight HTML5 drawing canvas so users can draw and export PNGs."""
    html_code = """
    <div style="font-family: sans-serif; border: 1px solid #d0d7de; border-radius: 8px; padding: 12px; background: #f8fafc;">
      <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 8px; flex-wrap: wrap;">
        <strong style="font-size: 14px;">Interactive Drawing Pad</strong>
        <label style="font-size: 12px;">Stroke:
          <input id="strokeWidth" type="range" min="8" max="28" value="18" />
        </label>
        <button id="clearBtn" type="button" style="padding: 4px 10px; border-radius: 5px; border: 1px solid #cbd5e1; cursor: pointer;">Clear</button>
        <a id="downloadLink" download="handwritten_drawing.png" style="padding: 4px 10px; border-radius: 5px; background: #2563eb; color: white; text-decoration: none; font-size: 12px; cursor: pointer;">Download PNG</a>
      </div>
      <canvas id="drawCanvas" width="480" height="200" style="background: #ffffff; border: 2px dashed #94a3b8; border-radius: 6px; cursor: crosshair; touch-action: none; max-width: 100%;"></canvas>
      <div style="font-size: 12px; color: #475569; margin-top: 6px;">Draw a character or short word above, click <b>Download PNG</b>, and drop it into the uploader below.</div>
    </div>
    <script>
      const canvas = document.getElementById('drawCanvas');
      const ctx = canvas.getContext('2d');
      const strokeInput = document.getElementById('strokeWidth');
      const clearBtn = document.getElementById('clearBtn');
      const downloadLink = document.getElementById('downloadLink');

      function resetCanvas() {
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        downloadLink.href = canvas.toDataURL('image/png');
      }
      resetCanvas();

      let drawing = false;
      function getPos(e) {
        const rect = canvas.getBoundingClientRect();
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        const clientY = e.touches ? e.touches[0].clientY : e.clientY;
        return {
          x: (clientX - rect.left) * (canvas.width / rect.width),
          y: (clientY - rect.top) * (canvas.height / rect.height)
        };
      }
      function startDraw(e) {
        drawing = true;
        const pos = getPos(e);
        ctx.beginPath();
        ctx.moveTo(pos.x, pos.y);
      }
      function moveDraw(e) {
        if (!drawing) return;
        e.preventDefault();
        const pos = getPos(e);
        ctx.lineWidth = parseInt(strokeInput.value, 10);
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.strokeStyle = '#111827';
        ctx.lineTo(pos.x, pos.y);
        ctx.stroke();
      }
      function endDraw() {
        if (!drawing) return;
        drawing = false;
        ctx.closePath();
        downloadLink.href = canvas.toDataURL('image/png');
      }

      canvas.addEventListener('mousedown', startDraw);
      canvas.addEventListener('mousemove', moveDraw);
      window.addEventListener('mouseup', endDraw);
      canvas.addEventListener('touchstart', startDraw, {passive: false});
      canvas.addEventListener('touchmove', moveDraw, {passive: false});
      window.addEventListener('touchend', endDraw);
      clearBtn.addEventListener('click', resetCanvas);
    </script>
    """
    components.html(html_code, height=295)


def _draw_bounding_boxes(pil_image: Image.Image, boxes: list[list[int]]) -> Image.Image:
    """Overlay bounding boxes and reading-order indices onto an RGB copy of the input image."""
    annotated = pil_image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    for idx, (x0, y0, x1, y1) in enumerate(boxes, start=1):
        draw.rectangle([x0, y0, x1, y1], outline=(37, 99, 235), width=2)
        draw.text((x0, max(0, y0 - 11)), f"#{idx}", fill=(220, 38, 38))
    return annotated


def render_home_page(report: dict[str, Any] | None) -> None:
    """Render the Home Dashboard page."""
    st.title("✍️ Handwritten Character & Word Recognition")
    st.caption("CodeAlpha Machine Learning Internship — Task 3: Handwritten Character Recognition")

    st.markdown(
        """
        This deep learning application identifies handwritten **digits (`0–9`)**, **uppercase letters (`A–Z`)**,
        and **distinct lowercase letters** using a PyTorch **Convolutional Neural Network (`HandwrittenCharCNN`)**
        trained on the **EMNIST Balanced** benchmark, plus **connected-component word segmentation** and a
        documented **CRNN sequence-modeling extension (`HandwrittenCRNN`)**.
        """
    )

    if report is None:
        st.warning("Evaluation report not found. Run `python -m src.train` to train the model and build reports.")
        return

    summary = report["dataset_summary"]
    metrics = report["test_metrics"]

    st.subheader("Overview Snapshot")
    c1, c2, c3, c4 = st.columns(4)
    total_samples = summary["train_full_samples"] + summary["test_samples"]
    c1.metric("Total Dataset Images", f"{total_samples:,}")
    c2.metric("Character Classes", f"{summary['num_classes']} (0-9, A-Z, a-t)")
    c3.metric("Test Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    c4.metric("Top-3 Accuracy", f"{metrics['top_3_accuracy'] * 100:.2f}%")

    st.markdown("---")
    left_col, right_col = st.columns([1.1, 1])

    with left_col:
        st.subheader("Dataset & Preprocessing Pipeline")
        split_sizes = summary.get("split_sizes", {})
        st.markdown(
            f"""
            - **Dataset:** {DATASET_NAME}
            - **Train / Val / Test Split:** {split_sizes.get('train', 101520):,} / {split_sizes.get('val', 11280):,} / {split_sizes.get('test', 18800):,}
            - **Image Resolution:** 28 × 28 grayscale (upright-corrected from NIST transposed format)
            - **Custom Image Preprocessing:** Auto background inversion (handles black-on-white or white-on-black), noise cleanup, aspect-preserving 20×20 scaling, and center-of-mass centering.
            - **Source:** [NIST EMNIST Dataset]({DATASET_SOURCE_URL})
            """
        )

    with right_col:
        st.subheader("Held-Out Test Sample Predictions")
        fig_path = get_project_root() / report["figures"]["sample_predictions"]
        if fig_path.exists():
            st.image(str(fig_path), width="stretch")


def render_recognition_page() -> None:
    """Render the interactive Character & Word Recognition page."""
    st.title("🔍 Recognize Handwritten Characters & Words")

    try:
        model, classes, device = get_cached_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    mode = st.radio(
        "Recognition Mode",
        ["Single Character", "Multi-Character Word / Number"],
        horizontal=True,
    )

    samples_dir = get_project_root() / "data" / "processed" / "samples"
    if mode == "Single Character":
        sample_files = sorted(samples_dir.glob("char_*.png")) if samples_dir.exists() else []
    else:
        sample_files = sorted(samples_dir.glob("word_*.png")) if samples_dir.exists() else []

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("1. Provide Handwritten Input")
        input_method = st.radio(
            "Input Source",
            ["Built-in EMNIST Test Sample", "Upload Image / Drawing"],
            horizontal=True,
        )

        selected_image: Image.Image | None = None
        if input_method == "Built-in EMNIST Test Sample":
            if not sample_files:
                st.warning("No sample images found in `data/processed/samples/`. Upload your own image instead.")
            else:
                sample_labels = {p.stem: p for p in sample_files}
                chosen_key = st.selectbox("Select a sample image", list(sample_labels.keys()))
                selected_image = Image.open(sample_labels[chosen_key])
        else:
            with st.expander("Need to draw? Open Interactive Drawing Pad"):
                _render_drawing_pad_widget()

            uploaded = st.file_uploader(
                "Upload a handwritten PNG/JPG image",
                type=["png", "jpg", "jpeg", "bmp"],
            )
            if uploaded is not None:
                selected_image = Image.open(uploaded)

        if selected_image is not None:
            st.image(selected_image, caption="Input Image", width=260 if mode == "Single Character" else "stretch")

    with col_right:
        st.subheader("2. Recognition Output")
        if selected_image is None:
            st.info("Select a built-in sample or upload a handwritten image on the left to run recognition.")
            return

        if st.button("Recognize Handwriting", type="primary", width="stretch") or input_method == "Built-in EMNIST Test Sample":
            try:
                if mode == "Single Character":
                    result = predict_character(
                        selected_image, model=model, classes=classes, device=device, top_k=5
                    )
                    st.success(f"### Predicted Character: **`{result['predicted_char']}`**")
                    m1, m2 = st.columns(2)
                    m1.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
                    m2.metric("Model Classes", len(classes))

                    st.image(
                        result["preprocessed_tile"],
                        caption="Preprocessed 28×28 Centered Input to CNN",
                        width=130,
                    )

                    st.write("**Top-5 Class Probabilities:**")
                    top_df = pd.DataFrame(result["top_k_predictions"])
                    top_df["probability_pct"] = (top_df["probability"] * 100).round(2)
                    st.dataframe(
                        top_df.rename(columns={"character": "Character", "probability_pct": "Confidence (%)"}),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    result = predict_word(
                        selected_image, model=model, classes=classes, device=device
                    )
                    st.success(f"### Recognized Text: **`{result['recognized_text']}`**")
                    m1, m2 = st.columns(2)
                    m1.metric("Segmented Characters", result["character_count"])
                    m2.metric("Mean Confidence", f"{result['mean_confidence'] * 100:.2f}%")

                    boxes = [c["bbox"] for c in result["characters"]]
                    annotated = _draw_bounding_boxes(selected_image, boxes)
                    st.image(annotated, caption="Detected Character Bounding Boxes (Left-to-Right)", width="stretch")

                    st.write("**Segmented 28×28 Glyphs:**")
                    tile_cols = st.columns(min(len(result["characters"]), 8))
                    for idx, ch_info in enumerate(result["characters"][:8]):
                        with tile_cols[idx]:
                            st.image(ch_info["tile"], caption=f"'{ch_info['character']}' ({ch_info['confidence']*100:.0f}%)", width=70)

                    char_rows = [
                        {
                            "Position": c["index"],
                            "Predicted": c["character"],
                            "Confidence (%)": round(c["confidence"] * 100, 2),
                            "Top-3 Candidates": ", ".join(
                                f"{t['character']} ({t['probability']*100:.0f}%)" for t in c["top_3"]
                            ),
                        }
                        for c in result["characters"]
                    ]
                    st.dataframe(pd.DataFrame(char_rows), width="stretch", hide_index=True)

            except ValueError as exc:
                st.error(f"Could not process image: {exc}")


def render_performance_page(report: dict[str, Any] | None) -> None:
    """Render the Model Performance evaluation page."""
    st.title("📊 Model Performance & Diagnostics")

    if report is None:
        st.warning("No evaluation report found. Run `python -m src.train` first.")
        return

    metrics = report["test_metrics"]
    st.info(
        f"**Evaluated Architecture:** `{report['model_architecture']}` | "
        f"**Test Set Size:** {report['dataset_summary']['test_samples']:,} images across "
        f"{report['dataset_summary']['num_classes']} balanced classes"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Test Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    c2.metric("Top-3 Accuracy", f"{metrics['top_3_accuracy'] * 100:.2f}%")
    c3.metric("Top-5 Accuracy", f"{metrics['top_5_accuracy'] * 100:.2f}%")
    c4.metric("Macro F1-Score", f"{metrics['macro_f1']:.4f}")
    c5.metric("Macro Recall", f"{metrics['macro_recall']:.4f}")

    root = get_project_root()
    figures = report["figures"]

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Training Curves", "Confusion Matrix", "Per-Class Accuracy", "Class Report Table"]
    )

    with tab1:
        p = root / figures["training_curves"]
        if p.exists():
            st.image(str(p), width="stretch")

    with tab2:
        p = root / figures["confusion_matrix"]
        if p.exists():
            st.image(str(p), width="stretch")

    with tab3:
        p = root / figures["per_class_accuracy"]
        if p.exists():
            st.image(str(p), width="stretch")

        col_low, col_high = st.columns(2)
        with col_low:
            st.write("**Most Challenging Characters (Ambiguous Shapes)**")
            st.dataframe(pd.DataFrame(report["lowest_accuracy_classes"]), width="stretch", hide_index=True)
        with col_high:
            st.write("**Highest-Accuracy Characters**")
            st.dataframe(pd.DataFrame(report["highest_accuracy_classes"]), width="stretch", hide_index=True)

    with tab4:
        rows = [
            {"Character": ch, **vals}
            for ch, vals in report["per_class_report"].items()
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_about_page() -> None:
    """Render the About & CRNN Extension documentation page."""
    st.title("ℹ️ About & Sequence Modeling Extension")

    st.subheader("Project Objective")
    st.markdown(
        """
        Built for **CodeAlpha Machine Learning Internship (Task 3: Handwritten Character Recognition)**,
        this project applies image processing and deep learning (CNN) to classify isolated handwritten
        digits and characters, and extends to multi-character words and numbers.
        """
    )

    st.subheader("CNN & CRNN Architecture")
    st.markdown(
        """
        1. **Primary Model (`HandwrittenCharCNN`):** 5 convolutional layers with BatchNorm, ReLU, MaxPooling,
           Spatial Dropout, Adaptive Average Pooling, and a 2-layer MLP head over 47 EMNIST Balanced classes.
        2. **Multi-Character Word Recognition (`predict_word`):** Segments multi-glyph images into ordered
           bounding boxes via 8-connected components (`scipy.ndimage.label`), merges split strokes (such as dotted `i`/`j`),
           infers word spacing from median glyph width, and batch-decodes glyphs through the CNN.
        3. **Sequence Modeling Extension (`HandwrittenCRNN` in `src/model.py`):** Includes a full
           **CNN + 2-layer Bidirectional GRU + CTC Log-Softmax** network (`(seq_len, batch, num_classes + 1)`)
           ready for segmentation-free cursive/connected word or sentence training.
        """
    )

    st.subheader("Dataset Citation & Limitations")
    st.markdown(f"- **Dataset:** {DATASET_NAME} ([NIST]({DATASET_SOURCE_URL}))\n- **Citation:** {DATASET_PAPER_CITATION}")
    st.warning(
        """
        - **Visual Ambiguity:** Handwritten pairs such as `0`/`O`, `1`/`l`/`I`, `5`/`S`, and `q`/`9` remain inherently ambiguous without surrounding word context.
        - **Connected Cursive Words:** Connected-component segmentation assumes separated or lightly spaced glyphs; heavily cursive overlapping script requires training the included `HandwrittenCRNN` with CTC loss on word datasets (e.g., IAM).
        """
    )


def main() -> None:
    """Main Streamlit navigation controller."""
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        [
            "Home Dashboard",
            "Character & Word Recognition",
            "Model Performance",
            "About & CRNN Extension",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("CodeAlpha ML Internship\nTask 3: Handwritten Character Recognition")

    report = load_metrics_report()

    if page == "Home Dashboard":
        render_home_page(report)
    elif page == "Character & Word Recognition":
        render_recognition_page()
    elif page == "Model Performance":
        render_performance_page(report)
    else:
        render_about_page()


if __name__ == "__main__":
    main()
