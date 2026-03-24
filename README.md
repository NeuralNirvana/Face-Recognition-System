# Face Recognition System

This project is a simple real-time face recognition system built using Python and OpenCV. I developed this as part of my learning in computer science to better understand how face detection and recognition works in practice.

## About the Project

During my first year, I started learning programming through languages like Python and C. I wanted to build something practical instead of just focusing on theory, and that’s how I ended up working on this project.

The goal was to create a system that can:
- Detect faces using a webcam
- Recognize known faces based on trained data
- Display basic information about the person on screen

This project helped me understand how computer vision works at a basic level and how real-time systems are built.

-----------------------------------

## Features

- Real-time face detection using Haar Cascade
- Face recognition using LBPH (Local Binary Patterns Histogram)
- Displays user information (name, age, etc.)
- Handles unknown faces with a “No Info Available” label
- Works directly with webcam input

---

## Project Structure
 face-recognition..
 collect.py # Collects face images
 train.py # Trains the model
 recognize.py # Runs real-time recognition
 data.py # Stores user information
 dataset/ # (Not uploaded) stores face images
 trainer.yml # Trained model file
 labels.pkl # Label mapping



------------------------------------------------------

## How It Works

### 1. Collect Data
Run:
python collect.py
This opens the webcam and captures around 50 images of your face from different angles.

---------------------------------------------------------

### 2. Train the Model
Run:
python train.py
This processes the collected images and creates a trained model (`trainer.yml`).

-----------------------------------------------------

### 3. Run Recognition
Run:
python recognize.py
This starts real-time face recognition using your webcam.

---------------------------------------------------------

Harjas Singh 