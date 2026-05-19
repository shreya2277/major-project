# Student Attention Monitoring System

This system uses computer vision and machine learning to monitor a student's attention level in real-time using a webcam. It detects when a student is distracted and provides audio-visual alerts.

## Features

- Real-time face detection and tracking
- Eye state monitoring (open/closed)
- Head pose estimation
- Attention scoring system
- Audio alerts for low attention
- Visual status display

## Requirements

- Python 3.8 or higher
- Webcam
- Speakers/headphones for audio alerts

## Installation

1. Clone this repository
2. Install the required packages:
```bash
pip install -r requirements.txt
```

## Usage

1. Run the attention monitoring system:
```bash
python attention_monitor.py
```

2. Position yourself in front of the webcam
3. The system will start monitoring your attention
4. A window will show your current attention status and score
5. An alert sound will play if you're detected as distracted
6. Press 'q' to quit the program

## How it Works

The system uses several techniques to monitor attention:

1. **Eye State Detection**: Uses MediaPipe Face Mesh to track facial landmarks and calculate the Eye Aspect Ratio (EAR) to detect if eyes are open or closed.

2. **Head Pose Estimation**: Monitors head orientation to detect if the student is looking away from the screen.

3. **Attention Scoring**: Combines eye state and head pose data to calculate an attention score.

4. **Alert System**: Triggers an audio alert when the attention score falls below a threshold for a sustained period.

## Notes

- The system works best in well-lit conditions
- Position yourself directly in front of the webcam for optimal detection
- The attention window is set to 30 frames (about 1 second) by default
- You can adjust the sensitivity by modifying the thresholds in the code:
  - `EAR_THRESHOLD`: Eye Aspect Ratio threshold (default: 0.25)
  - `GAZE_THRESHOLD`: Head pose threshold (default: 0.5)
  - `ATTENTION_WINDOW`: Number of frames to consider (default: 30) 