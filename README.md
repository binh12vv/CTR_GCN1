Skeleton-based Vietnamese Sign Language Recognition using CTR-GCN

📌 Introduction

This repository contains the implementation of a skeleton-based Vietnamese Sign Language Recognition (VSLR) framework using Graph Convolutional Networks (GCN), with a focus on Channel-wise Topology Refinement GCN (CTR-GCN).
The work is developed as part of a Bachelor Graduation Thesis (Đồ án tốt nghiệp đại học).

Instead of directly using raw RGB videos, the proposed approach leverages human skeleton keypoints extracted from sign language videos to model spatio-temporal relationships between joints, which significantly improves robustness to background noise, lighting variations, and viewpoint changes.

🎯 Objectives
	•	Build a skeleton-based pipeline for Vietnamese Isolated Sign Language Recognition (ISLR).
	•	Apply and adapt the CTR-GCN architecture to Vietnamese sign language data.
	•	Address low-resource data challenges using:
	•	Robust preprocessing (Kalman Filter, interpolation).
	•	Multi-stream representations (Joint, Bone, Velocity).
	•	A novel Clone & Evolve training strategy.
	•	Evaluate the effectiveness of preprocessing and training strategies through ablation studies.

🧠 Method Overview

The proposed framework consists of four main stages:
	1.	Person Detection & Cropping
	•	YOLOv8 is used to detect and crop the signer region from raw videos.
	2.	Skeleton Extraction
	•	MediaPipe Holistic extracts 46 keypoints:
	•	21 keypoints for the left hand
	•	21 keypoints for the right hand
	•	4 keypoints for the upper body
	3.	Skeleton Preprocessing
	•	Kalman Filter for temporal smoothing.
	•	Bilinear interpolation for missing keypoints.
	•	Normalization and spatial alignment.
	4.	Graph-based Recognition
	•	Skeleton sequences are modeled as spatio-temporal graphs.
	•	CTR-GCN learns adaptive graph topology and channel-wise relationships.
	•	Multi-stream inputs (Joint / Bone / Velocity) are fused for classification.

🧩 Key Contributions
	•	Skeleton-based VSL dataset construction with subject-independent splitting.
	•	Robust preprocessing pipeline for noisy and incomplete keypoints.
	•	Custom graph topology tailored for 46-keypoint hand–body skeletons.
	•	Clone & Evolve training strategy to mitigate cold-start problems in multi-stream GCNs.
	•	Comprehensive experimental evaluation and ablation analysis.
📂 Project Structure
.
├── data/
│   ├── raw_videos/           # Original sign language videos
│   ├── cropped_videos/       # YOLOv8-cropped signer videos
│   ├── skeletons/            # Extracted skeleton keypoints
│   └── processed_data/       # Preprocessed graph data
│
├── models/
│   ├── ctr_gcn.py             # CTR-GCN model definition
│   └── graph.py               # Graph topology construction
│
├── preprocessing/
│   ├── yolov8_crop.py         # Person detection & cropping
│   ├── mediapipe_extract.py   # Skeleton extraction
│   ├── kalman_filter.py       # Keypoint smoothing
│   └── interpolation.py       # Missing keypoint recovery
│
├── train.py                   # Model training
├── test.py                    # Model evaluation
├── utils/
│   ├── metrics.py
│   └── visualization.py
│
├── README.md
└── requirements.txt
📊 Dataset Description
	•	Language: Vietnamese Sign Language (VSL)
	•	Task: Isolated Sign Language Recognition (ISLR)
	•	Skeleton Format:
Tensor shape (C, T, V)
	•	C: coordinate channels
	•	T: temporal frames
	•	V: number of joints (46)
	•	Data Split (Subject-independent):
	•	Train: 80%
	•	Validation: 10%
	•	Test: 10%

⚙️ Training Strategy

Clone & Evolve
	1.	Train Joint stream from scratch (Teacher).
	2.	Clone learned weights to Bone and Velocity streams.
	3.	Fine-tune all streams jointly to improve convergence and generalization.

📈 Evaluation Metrics
	•	Top-1 Accuracy
	•	Top-5 Accuracy
	•	Confusion Matrix
	•	Inference Time (FPS)

🔬 Experimental Results

Detailed experimental results, ablation studies, and analysis can be found in:
	•	The accompanying Bachelor Thesis report
	•	The corresponding research paper
🛠️ Requirements
Python >= 3.8
PyTorch
OpenCV
MediaPipe
Ultralytics (YOLOv8)
NumPy
