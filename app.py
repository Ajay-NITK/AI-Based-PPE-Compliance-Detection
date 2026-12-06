import threading
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
from ultralytics import YOLO


# ---------------------------- Page configuration ----------------------------
st.set_page_config(
    page_title="Mining PPE Compliance Dashboard",
    page_icon="🦺",
    layout="wide",
)

st.title("🦺 Mining PPE Compliance Dashboard")
st.caption(
    "Detect helmets, safety boots and other PPE from uploaded images or a live camera feed."
)

# ------------------------------- Model loading -------------------------------
DEFAULT_MODEL_PATH = Path(__file__).parent / "best_ppe_model.pt"


@st.cache_resource
def load_model(model_path: str):
    return YOLO(model_path)


with st.sidebar:
    st.header("Model settings")
    model_path_input = st.text_input(
        "Model path",
        value=str(DEFAULT_MODEL_PATH),
        help="Place best.pt beside app.py and rename it best_ppe_model.pt, "
             "or enter the full path to your trained .pt file.",
    )
    confidence = st.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05)
    image_size = st.select_slider("Inference image size", options=[320, 416, 512, 640, 768], value=640)

if not Path(model_path_input).is_file():
    st.error(
        "Model file not found. Put your trained best.pt in the same folder as app.py "
        "and rename it best_ppe_model.pt, or enter its full path in the sidebar."
    )
    st.info("The model file is created by your Colab training. It is not bundled with this dashboard.")
    st.stop()

try:
    model = load_model(str(Path(model_path_input).resolve()))
except Exception as exc:
    st.exception(exc)
    st.stop()


# -------------------------- Detection and compliance -------------------------
def normalize_name(name):
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def get_detections(result, names):
    detections = []
    if result.boxes is None:
        return detections

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        score = float(box.conf[0].item())
        xyxy = [int(v) for v in box.xyxy[0].tolist()]
        class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
        detections.append({
            "class_id": class_id,
            "name": str(class_name),
            "confidence": score,
            "xyxy": xyxy,
        })
    return detections


def compliance_summary(detections):
    """
    Dataset-level/image-level summary based on the model's class labels.
    'no_*' labels are explicit violation detections in datasets that contain them.
    This is not worker-wise PPE association.
    """
    found = {normalize_name(d["name"]) for d in detections}

    checks = [
        ("Helmet", ("helmet", "hardhat"), ("no_helmet", "no_hardhat")),
        ("Safety boots", ("boots", "boot", "safety_boots", "safety_boot"), ("no_boots", "no_boot")),
        ("Reflective vest", ("vest", "safety_vest"), ("no_vest",)),
        ("Gloves", ("gloves", "glove"), ("no_gloves", "no_glove")),
        ("Goggles", ("goggles", "goggle"), ("no_goggle", "no_goggles")),
    ]

    summary = []
    for label, present_names, missing_names in checks:
        present = any(name in found for name in present_names)
        missing = any(name in found for name in missing_names)

        if missing:
            status = "Violation detected"
        elif present:
            status = "PPE detected"
        else:
            status = "Not confirmed"

        summary.append((label, status))
    return summary


def draw_result(image_rgb, result):
    plotted_bgr = result.plot()
    return cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB)


def show_summary(detections):
    summary = compliance_summary(detections)
    cols = st.columns(len(summary))
    for col, (label, status) in zip(cols, summary):
        if status == "Violation detected":
            col.error(f"{label}\n\n{status}")
        elif status == "PPE detected":
            col.success(f"{label}\n\n{status}")
        else:
            col.info(f"{label}\n\n{status}")


def show_detection_table(detections):
    if not detections:
        st.warning("No objects detected above the selected confidence threshold.")
        return

    st.subheader("Detected objects")
    st.dataframe(
        [
            {
                "Class": d["name"],
                "Confidence": round(d["confidence"], 3),
                "Bounding box (x1, y1, x2, y2)": str(d["xyxy"]),
            }
            for d in detections
        ],
        use_container_width=True,
        hide_index=True,
    )


# --------------------------------- Dashboard ---------------------------------
tab_upload, tab_camera, tab_info = st.tabs(
    ["📁 Upload image", "📷 Live camera", "ℹ️ About"]
)

with tab_upload:
    st.subheader("Upload a worker image")
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="ppe_image_upload",
    )

    if uploaded_file is not None:
        pil_image = Image.open(uploaded_file).convert("RGB")
        image_rgb = np.array(pil_image)

        with st.spinner("Running PPE detection..."):
            prediction = model.predict(
                source=image_rgb,
                conf=confidence,
                imgsz=image_size,
                verbose=False,
            )[0]

        detections = get_detections(prediction, model.names)
        annotated = draw_result(image_rgb, prediction)

        left, right = st.columns(2)
        with left:
            st.image(image_rgb, caption="Uploaded image", use_container_width=True)
        with right:
            st.image(annotated, caption="Detection result", use_container_width=True)

        st.subheader("PPE compliance overview")
        show_summary(detections)
        show_detection_table(detections)

        st.download_button(
            "Download annotated image",
            data=Image.fromarray(annotated).convert("RGB").tobytes()
            if False else cv2.imencode(
                ".jpg", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
            )[1].tobytes(),
            file_name="ppe_detection_result.jpg",
            mime="image/jpeg",
        )

with tab_camera:
    st.subheader("Live camera detection")
    st.write(
        "Allow camera access when your browser asks. The live stream is processed "
        "on the computer running this Streamlit app."
    )

    class PPEVideoProcessor(VideoProcessorBase):
        def __init__(self):
            self.lock = threading.Lock()
            self.confidence = confidence
            self.image_size = image_size

        def recv(self, frame):
            image = frame.to_ndarray(format="bgr24")
            with self.lock:
                result = model.predict(
                    source=image,
                    conf=self.confidence,
                    imgsz=self.image_size,
                    verbose=False,
                )[0]
                annotated = result.plot()
            return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    webrtc_streamer(
        key="ppe-live-camera",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=PPEVideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    st.caption(
        "If the camera does not start, check browser camera permissions. "
        "For access from another device or over a network, HTTPS and suitable "
        "WebRTC/STUN configuration may be required."
    )

with tab_info:
    st.subheader("Model and interpretation notes")
    st.markdown(
        """
        - The dashboard uses your trained Ultralytics YOLO `.pt` model.
        - Upload mode supports JPG, JPEG, PNG, BMP and WEBP images.
        - Live mode uses the browser camera through WebRTC.
        - The confidence slider controls which detections are displayed.
        - **PPE detected** means the corresponding PPE class was detected.
        - **Violation detected** means the model detected a `no_*` class, if that
          class exists in the model.
        - **Not confirmed** does not prove that PPE is absent; it means the model
          did not detect either the PPE class or its corresponding `no_*` class.

        This is an image-level prototype. It does not yet associate each PPE item
        with a specific worker. Do not use it as the sole basis for real mine-safety
        enforcement without validation in the target underground environment.
        """
    )

st.divider()
st.caption("Prototype • AI-Based PPE Compliance Detection for Underground Miners")
