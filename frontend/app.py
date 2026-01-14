import streamlit as st
import requests
from PIL import Image
import io
import base64

# =================================================
# PAGE CONFIG
# =================================================
st.set_page_config(
    page_title="AI Authenticity Guardian",
    page_icon="🛡️",
    layout="centered"
)

# =================================================
# CUSTOM CSS (Glass + Timeline UI)
# =================================================
st.markdown("""
<style>
body {
    background: linear-gradient(120deg, #0f2027, #203a43, #2c5364);
    color: white;
}

.glass {
    background: rgba(255,255,255,0.07);
    border-radius: 18px;
    padding: 22px;
    margin-bottom: 22px;
    box-shadow: 0 10px 35px rgba(0,0,0,0.25);
    backdrop-filter: blur(12px);
}

.badge-ai { background:#ff4b4b; padding:6px 14px; border-radius:20px; font-weight:600; }
.badge-real { background:#2ecc71; padding:6px 14px; border-radius:20px; font-weight:600; }
.badge-warn { background:#f39c12; padding:6px 14px; border-radius:20px; font-weight:600; }

.metric-box {
    background: rgba(0,0,0,0.35);
    padding: 14px;
    border-radius: 14px;
    text-align: center;
}

.timeline {
    border-left: 3px solid #38bdf8;
    padding-left: 18px;
    margin-top: 12px;
}

.timeline-item {
    margin-bottom: 28px;
    position: relative;
}

.timeline-dot {
    width: 14px;
    height: 14px;
    background: #38bdf8;
    border-radius: 50%;
    position: absolute;
    left: -26px;
    top: 6px;
}
</style>
""", unsafe_allow_html=True)

# =================================================
# HEADER
# =================================================
st.markdown("""
<div class="glass">
    <h1 style="text-align:center;">🛡️ AI Authenticity Guardian</h1>
    <p style="text-align:center; color:#cbd5e1;">
    Explainable detection of AI-generated images & videos
    using visual forensics, metadata, and Microsoft AI
    </p>
</div>
""", unsafe_allow_html=True)

# =================================================
# TABS
# =================================================
tab_image, tab_video = st.tabs(["🖼 Image Analysis", "🎥 Video Analysis"])

# =================================================
# IMAGE TAB
# =================================================
with tab_image:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("🖼 Image Authenticity Check")

    uploaded_image = st.file_uploader(
        "Upload an image (JPG / PNG)",
        type=["jpg", "jpeg", "png"]
    )

    show_explain = st.checkbox("🔥 Show visual explanation (Grad-CAM)", value=True)

    sensitivity = st.slider(
        "Detection sensitivity",
        0.30, 0.80, 0.55, 0.05,
        help="Higher = stricter AI detection"
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_image:
        st.image(uploaded_image, use_column_width=True)

        with st.spinner("Analyzing image..."):
            r = requests.post(
                "http://127.0.0.1:5000/predict/image",
                files={"file": uploaded_image},
                data={"explain": str(show_explain).lower()}
            )

        if r.ok:
            data = r.json()
            if data.get("success"):
                prob = data["ai_probability"]

                if prob >= sensitivity:
                    badge = '<span class="badge-ai">AI-Generated</span>'
                elif prob < sensitivity - 0.15:
                    badge = '<span class="badge-real">Likely Real</span>'
                else:
                    badge = '<span class="badge-warn">Inconclusive</span>'

                st.markdown('<div class="glass">', unsafe_allow_html=True)
                st.subheader("🔍 Verdict")
                st.markdown(badge, unsafe_allow_html=True)

                st.markdown("### 📊 AI Confidence")
                st.progress(min(int(prob * 100), 100))
                st.caption(f"AI probability: {prob}")

                st.markdown("### 🧠 Explanation")
                st.info(data["explanation"])

                if show_explain and data.get("gradcam"):
                    st.markdown("### 🔥 Visual Explanation")
                    img = Image.open(io.BytesIO(base64.b64decode(data["gradcam"])))
                    st.image(img, use_column_width=True)

                st.markdown("</div>", unsafe_allow_html=True)

# =================================================
# VIDEO TAB
# =================================================
with tab_video:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("🎥 Video Authenticity Analysis")
    st.caption("Videos are analyzed frame-by-frame using explainable AI.")
    st.markdown("</div>", unsafe_allow_html=True)

    uploaded_video = st.file_uploader(
        "Upload a video (MP4 / MOV)",
        type=["mp4", "mov"]
    )

    if uploaded_video:
        st.video(uploaded_video)

        with st.spinner("Analyzing video frames..."):
            r = requests.post(
                "http://127.0.0.1:5000/predict/video",
                files={"file": uploaded_video}
            )

        if r.ok:
            data = r.json()
            if data.get("success"):

                st.markdown('<div class="glass">', unsafe_allow_html=True)
                st.subheader("🔍 Video Verdict")
                st.write(data["verdict"])
                st.caption(f"Confidence: {data['confidence_level'].upper()}")

                col1, col2, col3 = st.columns(3)
                col1.metric("Frames analyzed", data["frames_analyzed"])
                col2.metric("Mean AI probability", data["mean_ai_probability"])
                col3.metric("Temporal variance", data["temporal_variance"])
                st.markdown("</div>", unsafe_allow_html=True)

                # =============================================
                # 🔥 VIDEO GRAD-CAM TIMELINE
                # =============================================
                if data.get("explainable_frames"):
                    st.markdown('<div class="glass">', unsafe_allow_html=True)
                    st.subheader("🔥 Explainable Timeline (Key Frames)")

                    st.caption(
                        "These frames showed higher AI likelihood or unusual changes. "
                        "Highlighted regions show where the model focused."
                    )

                    st.markdown('<div class="timeline">', unsafe_allow_html=True)

                    for frame in data["explainable_frames"]:
                        st.markdown(
                            f"""
                            <div class="timeline-item">
                                <div class="timeline-dot"></div>
                                <b>Frame #{frame['frame_index']}</b><br>
                                AI probability: {frame['ai_probability']}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        img = base64.b64decode(frame["gradcam"])
                        st.image(
                            Image.open(io.BytesIO(img)),
                            use_column_width=True
                        )

                    st.markdown('</div>', unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)

# =================================================
# FOOTER
# =================================================
st.markdown("""
<hr>
<p style="text-align:center; font-size:13px; color:#94a3b8;">
Built for Imagine Cup • Explainable • Human-in-the-loop AI
</p>
""", unsafe_allow_html=True)
