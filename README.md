# CamTrack AR: Viral Hand-Tracking Effects

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.x-orange)
![License](https://img.shields.io/badge/License-MIT-purple)

A real-time, interactive augmented reality application built with **Python**, **OpenCV**, and **Google MediaPipe**. 

This app tracks the fingertips of both of your hands in real-time, connects them into a 4-point quadrilateral, and applies auto-cycling, viral video effects (like CapCut/TikTok trends) **only inside that physical space**. The rest of your camera feed stays completely normal!

## ✨ Features

- **Real-Time Hand Tracking:** Uses MediaPipe Tasks API (`HandLandmarker`) to track the exact positions of your left and right thumbs and index fingers.
- **Dynamic Quad Warping:** Connects 4 fingertips to create a dynamic, floating interactive area.
- **Auto-Cycling Effects:** Automatically transitions between modern visual filters every 5 seconds:
  - 🔥 **Thermal Heatmap** (Inferno colormap + Glow)
  - ⚡ **Neon Edges** (Cyan/Magenta Sobel edge detection)
  - 📺 **Glitch / Chromatic Aberration** (RGB channel shifting with scanlines)
  - 💀 **X-Ray** (High contrast inverted green tint)
- **Cinematic Performance:** Smooth EMA tracking, multi-threaded video processing, and hardware-accelerated Apple Metal support for **60 FPS** performance.
- **Built-in Recording:** Press a single key to export high-quality H.264 `.mp4` Reels of your effects.
- **Clean UI:** 100% transparent overlay with no messy UI or tracking dots—just the pure visual effect.

## 🤔 What can you use this for?

This project is a powerful demonstration of applied computer vision. You can use it for:
1. **Viral Content Creation:** Record unique, interactive visual effects for TikTok, Instagram Reels, and YouTube Shorts without needing expensive VFX software like After Effects.
2. **Interactive Installations / VJing:** Use the script as a basis for live music visuals, letting artists or performers control the effects with their hands in real time.
3. **Computer Vision Portfolio:** A stunning, visual project to showcase skills in Python, OpenCV image mathematics, and AI/Machine Learning inference (MediaPipe).
4. **AR Prototyping:** A foundation for building more complex Augmented Reality interfaces (e.g., pulling up virtual screens or HUDs between your hands).

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/CamTrack.git
   cd CamTrack
   ```

2. **Create a Virtual Environment (Recommended)**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the App**
   ```bash
   python main.py
   ```

## 🎮 Controls

While the application window is focused, use your keyboard:
- **`Q`** : Quit the application.
- **`R`** : Start/Stop recording an `.mp4` video (saved to the `output/` folder).
- **`T`** : Manually toggle to the next visual effect (skips the 5-second auto-timer).

## 🛠️ How It Works under the Hood

1. **Capture:** Reads raw frames from the webcam (`cv2.VideoCapture`).
2. **Inference:** Feeds the frame to a quantized MediaPipe hand-tracking model.
3. **Math & Smoothing:** Extracts coordinates for thumbs and index fingers, applies an Exponential Moving Average (EMA) filter to remove micro-jitters, and orders the points to prevent intersecting lines.
4. **Masking:** Creates a polygon mask from the 4 coordinate points and applies a heavy Gaussian blur for feathered edges.
5. **Compositing:** Processes the frame through the `FilterManager`, then uses alpha blending to mix the filtered image inside the quad with the raw camera feed outside the quad.

## 🤝 Contributing
Pull requests are welcome! Feel free to add new custom filters to `filters.py`.

## 📜 License
This project is open-source and available under the MIT License.
