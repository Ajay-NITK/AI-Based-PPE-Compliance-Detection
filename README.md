# ⛑️ AI-Based PPE Compliance Detection for Mining Environments

An AI-powered Personal Protective Equipment (PPE) detection and compliance monitoring system designed to improve workplace safety in mining and industrial environments using computer vision and deep learning.

## 📌 Project Overview

Ensuring that mine workers consistently wear appropriate Personal Protective Equipment (PPE) is an important aspect of occupational health and safety.

Traditional PPE inspections often depend on manual monitoring, which can be time-consuming and difficult to maintain continuously.

This project explores an automated approach using computer vision to detect PPE items and identify potential compliance violations from uploaded images and live camera feeds.

The system uses a trained YOLO-based object detection model integrated with a Streamlit web application to provide visual detection results and a compliance summary.

## 🎯 Project Objectives

- Automate the detection of essential PPE equipment.
- Identify missing or improperly worn PPE based on detected classes.
- Provide visual identification through bounding boxes and confidence scores.
- Generate a PPE compliance summary.
- Support image-based and live-camera detection.
- Explore the application of AI in mining safety monitoring.

## 🛠️ Technologies Used

| Technology | Application |
|---|---|
| Python | Core programming |
| YOLO / Ultralytics | Object detection |
| PyTorch | Deep learning framework |
| OpenCV | Image processing |
| Streamlit | Interactive web dashboard |
| Streamlit-WebRTC | Live camera integration |
| NumPy | Numerical operations |
| Pillow | Image handling |

## 🧠 Detection Categories

The trained model uses 12 detection classes covering workers, PPE equipment and missing-PPE categories.

The system focuses on five major PPE categories:

- Safety Helmet
- Safety Goggles
- Reflective Safety Vest
- Safety Gloves
- Safety Boots

The model also includes person detection and corresponding missing-PPE categories.

## ⚙️ System Workflow

1. **Image or Video Input:** The user uploads an image or provides a live camera feed.
2. **Object Detection:** The trained YOLO model processes the input.
3. **PPE Identification:** The model identifies workers and relevant PPE categories.
4. **Compliance Assessment:** Detected PPE and missing-PPE classes are used to generate a compliance summary.
5. **Visualization:** Bounding boxes, class labels and confidence scores are displayed.
6. **Results:** The application provides detection information and allows the annotated image to be downloaded.

## 📊 Model Performance

The following evaluation results were reported for the project model:

| Evaluation Metric | Result |
|---|---:|
| Precision | 83.9% |
| Recall | 72.3% |
| mAP@50 | 76.9% |
| mAP@50–95 | 54.4% |
| Validation Instances | 2,961 |

These values represent the reported project evaluation results. They should be interpreted in the context of the dataset and evaluation configuration used during development.

## 🖥️ Application Features

- Interactive Streamlit dashboard.
- Image upload and PPE detection.
- Live camera detection.
- Adjustable detection confidence threshold.
- Adjustable inference image size.
- Bounding-box visualization with confidence scores.
- PPE compliance summary.
- Detection results table.
- Downloadable annotated images.

## 📷 Sample Detection Output

The following example demonstrates the detection of a worker and associated PPE equipment.

![PPE Detection Sample](screenshots/ppe_detection_sample.png)

Detected objects include:
- Person
- Helmet
- Goggles
- Reflective Vest
- Gloves
- Boots

## 🚀 Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/AI-Based-PPE-Compliance-Detection.git
```

### 2. Navigate to the project directory

```bash
cd AI-Based-PPE-Compliance-Detection
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Ensure the trained model is available

Place `best_ppe_model.pt` in the same directory as `app.py`.

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📁 Repository Structure

```text
AI-Based-PPE-Compliance-Detection/
│
├── app.py
├── best_ppe_model.pt
├── requirements.txt
├── README.md
│
├── screenshots/
│   └── ppe_detection_sample.png
│
└── results/
    └── evaluation_graphs/
```

## ⚠️ Limitations

- Detection performance depends on image quality, lighting conditions and camera positioning.
- Occlusion and overlapping objects may affect detection accuracy.
- Compliance assessment is based on detected classes at the image level; the application does not establish individual worker-to-PPE associations.
- The system is a prototype and requires further validation under real mining-site conditions.
- It should not be considered a replacement for established mine safety procedures or human supervision.

## 🔮 Future Scope

- Improved individual worker-to-PPE association.
- Real-time monitoring through strategically placed mine surveillance cameras.
- Integration with mine safety management systems.
- Improved detection under low-light, dusty and underground mining conditions.
- Automated alerts for PPE non-compliance.
- Further model optimization for deployment on edge devices.

## 👨‍💻 Project Contribution

This project was developed collaboratively by a team of four Mining Engineering students.

**My contribution included:**
- Dataset extraction and organization.
- Dataset directory mapping.
- YAML configuration setup.
- Contribution to the development and documentation of the PPE detection project.

This repository is maintained as an individual technical portfolio showcase of the collaborative academic project.

**Collaborators:** Akshay Kumar Reddy | Daksha Raj | Vaishnav Shinde
## 📚 Acknowledgements

We acknowledge our course instructor for guidance and feedback throughout the project.

We also acknowledge the contributors and providers of the datasets and open-source technologies used in this work.

---

**Project Domain:** Mining Engineering | Artificial Intelligence | Computer Vision | Mine Safety

**Status:** Completed Academic Project
