# 🎬 FrameHopper: Selective Processing of Video Frames

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Project Status](https://img.shields.io/badge/Status-Active-success.svg)]()

**FrameHopper** is a Reinforcement Learning-based intelligent frame filtering system for real-time video analytics that reduces computational costs by 70-90% while maintaining high detection accuracy.

> 📖 Based on the research paper: *"FrameHopper: Selective Processing of Video Frames in Detection-driven Real-Time Video Analytics"*

## 🎯 Key Features

- **🤖 Reinforcement Learning-based** - Learns optimal frame skipping policies
- **⚡ Real-time Performance** - Processes only 10-30% of frames
- **🖥️ Edge-Cloud Architecture** - Lightweight agent runs on edge devices
- **🎮 Interactive Interface** - User-friendly controls and configuration
- **📊 Comprehensive Analytics** - Detailed performance metrics and statistics
- **🔧 Customizable** - Adjustable skip sensitivity and output settings

## 📁 Project Structure

framehopper/
├── train.py # Multi-video training script
├── inference.py # Interactive inference with GUI
├── evaluate_performance.py # Performance evaluation
├── utils/
│ ├── detector.py # YOLO-based object detector
│ ├── state_encoder.py # Frame state feature extraction
│ └── rl_agent.py # Reinforcement Learning agent
├── models/ # Trained models (Q-table, K-Means)
├── videos/ # Training videos
├── output/ # Results and processed videos
├── docs/ # Documentation and demos
└── README.md # This file

# Using conda
conda create -n framehopper python=3.11 -y
conda activate framehopper

# OR using venv
python -m venv framehopper_env
source framehopper_env/bin/activate  # Linux/Mac
# OR
framehopper_env\Scripts\activate    # Windows

# Install dependencies:
pip install torch torchvision torchaudio opencv-python numpy scikit-learn pandas matplotlib ultralytics

# Train on all videos in the videos/ folder
python train.py

# Launch interactive interface
python inference.py

# Get detailed statistics
python evaluate_performance.py

🙏 Acknowledgments
Original FrameHopper research team for the foundational paper
Ultralytics for YOLOv8 implementation
OpenCV community for computer vision tools
Reinforcement Learning research community

## 📖 Citation
@article{arefeen2022framehopper,
  title={FrameHopper: Selective Processing of Video Frames in Detection-driven Real-Time Video Analytics},
  author={Arefeen, Md Adnan and Nimi, Sumaiya Tabassum and Uddin, Md Yusuf Sarwar},
  journal={arXiv preprint arXiv:2203.11689},
  year={2022},
  doi={10.48550/arXiv.2203.11689}
}
