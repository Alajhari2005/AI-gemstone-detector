# 💎 GemstoneAI — Offline Gemstones & Rocks Classifier (.NET MAUI Blazor Hybrid + ONNX)

[![.NET MAUI](https://img.shields.io/badge/.NET%20MAUI-Blazor%20Hybrid-512BD4?logo=dotnet&logoColor=white)](https://dotnet.microsoft.com/apps/maui)
[![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![TensorFlow](https://img.shields.io/badge/Model-EfficientNetB3-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Platform](https://img.shields.io/badge/Platform-Android%20%7C%20Windows-3DDC84?logo=android&logoColor=white)](#)

**GemstoneAI** is an offline, cross-platform mobile and desktop AI application built with **.NET MAUI Blazor Hybrid** that identifies **10 precious gemstones**, **3 natural rock types**, and actively rejects non-geological objects (**Out-of-Distribution detection**) in real time on-device using **Microsoft.ML.OnnxRuntime** and **SkiaSharp**.

Developed by **Sajid Muhammad Masoud (Alajhari)** as an Artificial Intelligence coursework project at **Al-Asmarya Islamic University (الجامعة الأسمرية الإسلامية)**.

---

## ✨ Key Features

- **100% Offline On-Device Inference:** Runs locally via `Microsoft.ML.OnnxRuntime` with zero cloud latency or internet dependency.
- **14-Class Deep Learning Architecture:** Powered by a fine-tuned **EfficientNetB3** convolutional neural network (`300×300` RGB input) exported to ONNX (`opset 13`).
- **Smart Out-of-Distribution (OOD) Rejection:** Trained with a dedicated `Unknown` class (incorporating high-resolution human, animal, plant, forest, street, and building imagery) combined with confidence thresholding (`< 65%`) to reject random non-stone images.
- **Native Arabic RTL Dark UI:** Sleek dark-themed Blazor interface with Right-to-Left (RTL) navigation, camera capture, gallery picker, and an interactive **Geological Field Guide (`Guide.razor`)**.
- **Fast Image Preprocessing:** Hardware-friendly bitmap decoding, resizing, and RGB tensor extraction via **SkiaSharp**.

---

## 🧠 Supported Classes (14 Categories)

| Category | Classes |
| :--- | :--- |
| **Precious Gemstones & Diamond (10)** | Diamond, Ruby, Emerald, Sapphire Blue, Amethyst, Citrine, Lapis Lazuli, Malachite, Peridot, Turquoise |
| **Natural Rocks (3)** | Basalt (Igneous), Granite (Igneous), Limestone (Sedimentary) |
| **OOD Rejection Filter (1)** | `Unknown` (Non-geological objects: humans, animals, plants, forests, buildings, vehicles) |

---

## 📊 Model Architecture & Evaluation Metrics

- **Backbone:** `EfficientNetB3` (ImageNet pretrained weights) + `GlobalAveragePooling2D` + `BatchNormalization` + `Dropout(0.35)` + `Dense(512, ReLU)` + `Dropout(0.25)` + `Dense(14, Softmax)`.
- **Training Strategy:** 3-stage progressive fine-tuning with balanced class weights, data augmentation, and **Test-Time Augmentation (TTA)** across 8 passes.
- **Overall TTA Accuracy:** **88.24%** (Macro Avg Precision: **0.94**, Macro Avg Recall: **0.93**, Macro Avg F1-Score: **0.93**).

### Per-Class Classification Report

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Amethyst** | 1.00 | 1.00 | 1.00 | 4 |
| **Citrine** | 1.00 | 1.00 | 1.00 | 5 |
| **Diamond** | 1.00 | 1.00 | 1.00 | 4 |
| **Emerald** | 1.00 | 1.00 | 1.00 | 5 |
| **Lapis Lazuli** | 1.00 | 1.00 | 1.00 | 4 |
| **Malachite** | 1.00 | 1.00 | 1.00 | 4 |
| **Peridot** | 1.00 | 1.00 | 1.00 | 5 |
| **Ruby** | 1.00 | 1.00 | 1.00 | 4 |
| **Sapphire Blue** | 1.00 | 1.00 | 1.00 | 4 |
| **Turquoise** | 1.00 | 1.00 | 1.00 | 4 |
| **Basalt** | 0.60 | 0.92 | 0.73 | 13 |
| **Granite** | 0.80 | 0.62 | 0.70 | 13 |
| **Limestone** | 0.88 | 0.54 | 0.67 | 13 |
| **Unknown (OOD Filter)** | 0.95 | 1.00 | 0.98 | 20 |
| **Macro Average** | **0.94** | **0.93** | **0.93** | **102** |
| **Weighted Average** | **0.90** | **0.88** | **0.88** | **102** |

---

## 🛠️ Tech Stack

- **Framework:** .NET MAUI Blazor Hybrid (.NET 9 / Visual Studio 2026)
- **AI Inference:** `Microsoft.ML.OnnxRuntime`
- **Image Processing:** `SkiaSharp`
- **Model Training & Conversion:** Python, TensorFlow / Keras, `tf2onnx` (Google Colab T4 GPU)
- **Datasets:** Kaggle Gemstones Images, Rock Classification Dataset, Intel Image Classification, and 90-Animals HD Dataset

---

## 📂 Project Structure

```text
GemstoneAI/
├── Components/
│   ├── Layout/
│   │   └── MainLayout.razor          # RTL Dark Mode Navigation Layout
│   └── Pages/
│       ├── Home.razor                # Camera/Gallery Input & Inference UI
│       └── Guide.razor               # Educational Geological Guide for all 13 Stones
├── Services/
│   └── GemstoneClassifierService.cs  # SkiaSharp Tensor Prep + ONNX Session + OOD Logic
├── Resources/
│   └── Raw/
│       ├── gemstone_model.onnx       # Exported EfficientNetB3 ONNX Model
│       └── labels.json               # Ordered 14-Class Label Definitions
└── MauiProgram.cs                    # Dependency Injection & Service Registration
