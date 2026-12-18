
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import csv
import io
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as PDFImage,
    Table,
    TableStyle
)

from pathlib import Path
from PIL import Image

# =====================================
# CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "plant_disease_model.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"

IMG_SIZE = (128, 128)

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>
/* HERO SECTION */
.hero-section {
    background: linear-gradient(135deg, #123d2b, #23734b);
    padding: 38px 35px;
    border-radius: 20px;
    margin: 10px 0 25px 0;
    color: white;
    box-shadow: 0 8px 25px rgba(20, 80, 50, 0.12);
}

.hero-title {
    font-size: 38px;
    font-weight: 800;
    color: white;
    margin-bottom: 10px;
}

.hero-text {
    font-size: 16px;
    color: #e0f2e7;
    line-height: 1.7;
}

/* UPLOAD SECTION */
.upload-heading {
    color: #174d35;
    font-size: 25px;
    font-weight: 750;
    margin-bottom: 5px;
}

.upload-description {
    color: #718078;
    font-size: 14px;
    margin-bottom: 18px;
}

[data-testid="stFileUploaderDropzone"] {
    background: #f0f7f1;
    border: 2px dashed #70a889;
    border-radius: 15px;
    padding: 25px;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #176b45;
    background: #e8f4eb;
}

/* DASHBOARD METRICS */
[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #e1eae2;
    box-shadow: 0 3px 12px rgba(0,0,0,0.03);
}

/* SECTION HEADINGS */
h1, h2, h3 {
    color: #174d35;
}

/* DIVIDERS */
hr {
    border-color: #e1eae2;
}

/* DOWNLOAD BUTTONS */
div.stDownloadButton > button {
    background: #176b45;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
}

div.stDownloadButton > button:hover {
    background: #105638;
    color: white;
}

.stApp {
    background-color: #f5f8f5;
}

.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #174d35;
}

.subtitle {
    color: #687b70;
    font-size: 16px;
}

.result-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #e1eae2;
    margin-bottom: 15px;
}

.metric-title {
    color: #738278;
    font-size: 14px;
}

.metric-value {
    color: #174d35;
    font-size: 27px;
    font-weight: bold;
}

.disease-title {
    color: #174d35;
    font-size: 23px;
    font-weight: 700;
}

div.stButton > button {
    background-color: #176b45;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 22px;
}

div.stButton > button:hover {
    background-color: #105638;
    color: white;
}
/* PREMIUM DASHBOARD CARDS */
.result-card {
    background: #ffffff;
    padding: 24px;
    border-radius: 16px;
    border: 1px solid #dce9df;
    box-shadow: 0 5px 18px rgba(20, 70, 40, 0.07);
    min-height: 125px;
    transition: all 0.2s ease;
}

.result-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 9px 24px rgba(20, 70, 40, 0.12);
}

.metric-title {
    color: #718477;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.8px;
}

.metric-value {
    color: #176b45;
    font-size: 30px;
    font-weight: 800;
    margin: 8px 0;
}
/* UPLOAD GUIDANCE CARDS */
.upload-info-card {
    background: #ffffff;
    border: 1px solid #dce9df;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 4px 15px rgba(20, 70, 40, 0.06);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.upload-info-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 22px rgba(20, 70, 40, 0.12);
}
/* DETECTION RESULT DESIGN */
.result-card {
    background: #ffffff;
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #dce9df;
    box-shadow: 0 6px 22px rgba(20, 70, 40, 0.07);
}

.result-label {
    color: #718477;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-top: 15px;
}

.result-plant {
    color: #176b45;
    font-size: 21px;
    font-weight: 700;
}

.result-disease {
    color: #174d35;
    font-size: 27px;
    font-weight: 800;
    margin: 5px 0 15px 0;
}

.confidence-score {
    color: #176b45;
    font-size: 36px;
    font-weight: 800;
}

.result-image {
    border-radius: 16px;
    border: 1px solid #dce9df;
    overflow: hidden;
}
/* RESULT IMAGE */
[data-testid="stImage"] img {
    border-radius: 16px;
    border: 1px solid #dce9df;
    box-shadow: 0 5px 18px rgba(20, 70, 40, 0.08);
}

/* INFORMATION EXPANDERS */
[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid #dce9df;
    border-radius: 12px;
    margin-top: 12px;
}

/* RESULT SECTION */
[data-testid="stProgress"] > div > div {
    background-color: #176b45;
}
/* PREMIUM EXPANDERS */
[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid #dce9df;
    border-radius: 14px;
    overflow: hidden;
}

[data-testid="stExpander"] summary {
    color: #174d35;
    font-weight: 650;
    padding: 12px;
}

/* GREEN PROGRESS BAR */
[data-testid="stProgressBar"] > div > div {
    background-color: #176b45 !important;
}

[data-testid="stProgressBar"] > div {
    background-color: #e3eee6;
    border-radius: 20px;
}

/* DOWNLOAD BUTTONS */
div.stDownloadButton > button {
    width: 100%;
    min-height: 46px;
    border-radius: 10px;
    font-weight: 650;
}
/* REDUCE RESULTS SECTION SPACING */
[data-testid="stExpander"] {
    margin-bottom: 4px;
}

[data-testid="stVerticalBlock"] {
    gap: 0.8rem;
}


</style>
""", unsafe_allow_html=True)

# =====================================
# LOAD MODEL
# =====================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file not found.")

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(CLASS_PATH, "r") as file:
        classes = json.load(file)

    return model, classes

# =====================================
# DISEASE INFORMATION
# =====================================

def get_disease_info(disease):

    disease = disease.lower()

    if disease == "healthy":
        return (
            "The leaf appears healthy.",
            "Continue regular watering, proper sunlight "
            "and routine plant monitoring."
        )

    if "blight" in disease:
        return (
            "Blight is a disease that can damage leaves "
            "and reduce plant growth.",
            "Remove infected leaves, avoid overhead watering "
            "and maintain proper spacing."
        )

    if "mildew" in disease:
        return (
            "Mildew is a fungal disease that can affect "
            "leaf surfaces.",
            "Improve airflow, avoid excess moisture "
            "and remove severely infected leaves."
        )

    if "rust" in disease:
        return (
            "Rust is a fungal disease that can produce "
            "rust-colored spots on leaves.",
            "Remove infected plant material and keep "
            "foliage dry."
        )

    if "rot" in disease:
        return (
            "Rot is a disease that can damage plant tissues.",
            "Remove affected material and reduce excess "
            "moisture."
        )

    if "spot" in disease:
        return (
            "Leaf spot diseases cause visible spots "
            "or lesions on leaves.",
            "Remove infected leaves, avoid splashing water "
            "and maintain good airflow."
        )

    if "virus" in disease or "viral" in disease:
        return (
            "Viral infections can cause leaf curling, "
            "mosaic patterns and abnormal growth.",
            "Remove infected plants when appropriate and "
            "control insect vectors."
        )

    return (
        "The model has identified a possible plant condition.",
        "Monitor the plant, remove severely affected leaves "
        "and consult a local agricultural expert."
    )



def create_pdf_report(results):
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()
    story = []

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=1,
        textColor=colors.darkgreen
    )

    story.append(Paragraph("Plant Disease Detection Report", title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        f"Report Date: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
        styles["Normal"]
    ))
    story.append(Spacer(1, 20))

    for index, result in enumerate(results):
        predictions = result["predictions"]
        best = predictions[0]

        story.append(Paragraph(
            f"<b>Image {index + 1}: {result['filename']}</b>",
            styles["Heading2"]
        ))
        story.append(Spacer(1, 8))

        # Add uploaded image
        image_buffer = io.BytesIO()
        result["image"].copy().thumbnail((700, 500))
        image_copy = result["image"].copy()
        image_copy.thumbnail((700, 500))
        image_copy.convert("RGB").save(image_buffer, format="JPEG", quality=80)
        image_buffer.seek(0)

        pdf_image = PDFImage(image_buffer, width=3.5 * inch, height=2.5 * inch)
        pdf_image.hAlign = "LEFT"
        story.append(pdf_image)
        story.append(Spacer(1, 12))

        story.append(Paragraph(
            f"<b>Predicted Plant:</b> {best['plant']}",
            styles["Normal"]
        ))
        story.append(Paragraph(
            f"<b>Predicted Disease:</b> {best['disease']}",
            styles["Normal"]
        ))
        story.append(Paragraph(
            f"<b>Confidence:</b> {best['confidence']:.2f}%",
            styles["Normal"]
        ))
        story.append(Spacer(1, 10))

        story.append(Paragraph("Top 3 Predictions", styles["Heading3"]))

        table_data = [["Plant", "Disease", "Confidence"]]

        for prediction in predictions[:3]:
            table_data.append([
                prediction["plant"],
                prediction["disease"],
                f"{prediction['confidence']:.2f}%"
            ])

        table = Table(table_data, repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.darkgreen),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 7),
        ]))

        story.append(table)

        description, prevention = get_disease_info(best["disease"])

        story.append(Spacer(1, 12))
        story.append(Paragraph("Disease Information", styles["Heading3"]))
        story.append(Paragraph(description, styles["Normal"]))

        story.append(Spacer(1, 8))
        story.append(Paragraph("Prevention", styles["Heading3"]))
        story.append(Paragraph(prevention, styles["Normal"]))

        story.append(Spacer(1, 25))

    doc.build(story)
    buffer.seek(0)

    return buffer.getvalue()
# =====================================
# PREDICTION
# =====================================

def predict_image(image, model, class_names):

    image = image.convert("RGB")
    resized = image.resize(IMG_SIZE)

    array = np.array(resized, dtype=np.float32)
    array = np.expand_dims(array, axis=0)

    predictions = model.predict(array, verbose=0)[0]

    indices = np.argsort(predictions)[::-1][:3]

    results = []

    for index in indices:

        label = class_names[index]

        parts = label.split("___", 1)

        plant = parts[0].replace("_", " ")

        disease = (
            parts[1].replace("_", " ")
            if len(parts) > 1
            else "Unknown"
        )

        results.append({
            "plant": plant,
            "disease": disease,
            "confidence": float(predictions[index]) * 100
        })

    return results

# =====================================
# HEADER
# =====================================

# =====================================
# HEADER / HERO SECTION
# =====================================

st.markdown("""
<div class="hero-section">
    <div class="hero-title">🌿 Plant Disease Detection</div>
    <div class="hero-text">
        Identify possible plant diseases through leaf images.
        Upload your images and get predictions, confidence scores,
        and disease prevention recommendations.
    </div>
</div>
""", unsafe_allow_html=True)

# =====================================
# LOAD MODEL
# =====================================

try:
    model, class_names = load_model()

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()

# =====================================
# DASHBOARD METRICS
# =====================================
# DASHBOARD CARDS

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="result-card">
        <div class="metric-title">🌱 PLANT CATEGORIES</div>
        <div class="metric-value">{len(class_names)}</div>
        <div class="metric-title">Disease classes available</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="result-card">
        <div class="metric-title">🧠 MODEL ARCHITECTURE</div>
        <div class="metric-value" style="font-size:23px;">MobileNetV2</div>
        <div class="metric-title">Transfer learning model</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="result-card">
        <div class="metric-title">📷 INPUT RESOLUTION</div>
        <div class="metric-value">128 × 128</div>
        <div class="metric-title">Image processing size</div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# =====================================
# IMAGE UPLOAD
# =====================================

# =====================================
# IMAGE UPLOAD
# =====================================

st.markdown(
    '<div class="upload-heading">📸 Upload Your Leaf Images</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="upload-description">'
    'Select one or multiple clear leaf photographs (JPG, JPEG or PNG).'
    '</div>',
    unsafe_allow_html=True
)

uploaded_files = st.file_uploader(
    "Drag and drop your images here",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    label_visibility="collapsed"
)
st.markdown("""
<div style="
    display:flex;
    gap:15px;
    flex-wrap:wrap;
    margin-top:12px;
    margin-bottom:20px;
">
    <div class="upload-info-card" style="
        flex:1;
        min-width:180px;
        background:#ffffff;
        border:1px solid #dce9df;
        border-radius:12px;
        padding:15px;
    ">
        <div style="font-size:22px;">📷</div>
        <b style="color:#174d35;">Clear photographs</b>
        <p style="color:#718078;font-size:13px;">
            Use sharp, well-lit leaf images.
        </p>
    </div>
    <div class="upload-info-card" style="
        flex:1;
        min-width:180px;
        background:#ffffff;
        border:1px solid #dce9df;
        border-radius:12px;
        padding:15px;
    ">
        <div style="font-size:22px;">🍃</div>
        <b style="color:#174d35;">Focus on the leaf</b>
        <p style="color:#718078;font-size:13px;">
            Keep the affected leaf clearly visible.
        </p>
    </div>
    <div class="upload-info-card" style="
        flex:1;
        min-width:180px;
        background:#ffffff;
        border:1px solid #dce9df;
        border-radius:12px;
        padding:15px;
    ">
        <div style="font-size:22px;">📁</div>
        <b style="color:#174d35;">Multiple images</b>
        <p style="color:#718078;font-size:13px;">
            Upload several images together.
        </p>
    </div>
</div>
""", unsafe_allow_html=True)

if uploaded_files:

    st.success(
        f"✓ {len(uploaded_files)} image(s) ready for detection."
    )

    if st.button("🌱 Detect Diseases", type="primary", use_container_width=True):

        st.session_state["results"] = []

        progress = st.progress(0)

        for i, uploaded_file in enumerate(uploaded_files):

            try:
                image = Image.open(uploaded_file).convert("RGB")

                results = predict_image(
                    image,
                    model,
                    class_names
                )

                st.session_state["results"].append({
                    "filename": uploaded_file.name,
                    "image": image.copy(),
                    "predictions": results
                })

            except Exception as error:
                st.error(
                    f"Could not process {uploaded_file.name}: {error}"
                )

            progress.progress((i + 1) / len(uploaded_files))

        st.success("✓ Analysis completed!")

# =====================================
# DISPLAY RESULTS
# =====================================

if st.session_state.get("results"):

    st.divider()
    st.header("Detection Results")

    for result in st.session_state["results"]:

        st.markdown(
            f"### 📄 {result['filename']}"
        )

        image_col, result_col = st.columns([1, 1.5])

        best = result["predictions"][0]

        with image_col:
            st.image(
                result["image"],
                caption="Uploaded Leaf",
                width="stretch"
            )

        with result_col:
            st.markdown(
    f'<div class="result-card">'
    f'<div style="display:inline-block;background:#e5f5e9;color:#176b45;padding:6px 13px;border-radius:20px;font-size:12px;font-weight:700;">'
    f'✓ DETECTION COMPLETE'
    f'</div>'
    f'<div class="result-label">IDENTIFIED PLANT</div>'
    f'<div class="result-plant">{best["plant"]}</div>'
    f'<div class="result-label">PREDICTED CONDITION</div>'
    f'<div class="result-disease">{best["disease"]}</div>'
    f'<div class="result-label">MODEL CONFIDENCE</div>'
    f'<div class="confidence-score">{best["confidence"]:.2f}%</div>'
    f'</div>',
    unsafe_allow_html=True
)



            st.progress(
                min(best["confidence"] / 100, 1.0)
            )

            if best["confidence"] < 60:
                st.warning(
                    "Low confidence. Consider uploading a clearer "
                    "leaf image and verifying the result."
                )

        description, prevention = get_disease_info(
            best["disease"]
        )

        with st.expander("Disease Information & Prevention"):

            st.write("**About the condition**")
            st.write(description)

            st.write("**Prevention recommendations**")
            st.write(prevention)

        with st.expander("View Top 3 Predictions"):

            for prediction in result["predictions"]:

                st.write(
                    f"**{prediction['plant']} — "
                    f"{prediction['disease']}**"
                )

                st.progress(
                    min(prediction["confidence"] / 100, 1.0)
                )

                st.caption(
                    f"{prediction['confidence']:.2f}% confidence"
                )

        st.divider()


        # =====================================
# DOWNLOAD CSV REPORT
# =====================================

if st.session_state.get("results"):

    st.subheader("📄 Download Analysis Report")

    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow([
        "Image Name",
        "Plant",
        "Predicted Disease",
        "Confidence (%)",
        "Second Prediction",
        "Second Confidence (%)",
        "Third Prediction",
        "Third Confidence (%)"
    ])

    for result in st.session_state["results"]:

        predictions = result["predictions"]

        best = predictions[0]
        second = predictions[1]
        third = predictions[2]

        writer.writerow([
            result["filename"],
            best["plant"],
            best["disease"],
            round(best["confidence"], 2),
            f"{second['plant']} - {second['disease']}",
            round(second["confidence"], 2),
            f"{third['plant']} - {third['disease']}",
            round(third["confidence"], 2)
        ])

    st.download_button(
        label="📥 Download CSV Report",
        data=output.getvalue(),
        file_name="plant_disease_report.csv",
        mime="text/csv",
        use_container_width=True,
        type="primary"
    )

    # PDF Report Download
if st.session_state.get("results"):
    pdf_data = create_pdf_report(st.session_state["results"])

    st.download_button(
        label="📄 Download PDF Report",
        data=pdf_data,
        file_name="plant_disease_report.pdf",
        mime="application/pdf",
        use_container_width=True
    )

# =====================================
# FOOTER
# =====================================


st.markdown(
    """
    <div style="text-align:center; color:#738278; padding:25px;">
        Plant Disease Detection System<br>
        Developed using Python, TensorFlow and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)