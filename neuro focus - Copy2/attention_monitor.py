import cv2
import numpy as np
import time
import threading
import os
import pyttsx3
import tkinter as tk
from tkinter import messagebox
import winsound
from collections import deque

class ImprovedAttentionMonitor:
    def __init__(self):
        # Initialize OpenCV face detector
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        self.eye_glasses_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')
        
        # Initialize webcam
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Attention tracking
        self.attention_history = deque(maxlen=60)  # 2 seconds at 30fps
        self.last_face_time = time.time()
        self.no_face_threshold = 2
        
        # Autism detection - IMPROVED LOGIC
        self.autism_score = 0.0
        self.autism_detected = False
        self.autism_confidence = 0.0
        
        # Multiple behavioral patterns
        self.gaze_patterns = deque(maxlen=30)
        self.eye_contact_history = deque(maxlen=30)
        self.movement_history = deque(maxlen=30)
        self.expression_history = deque(maxlen=30)
        
        # Alert settings
        self.alert_interval = 3
        self.last_alert_time = 0
        self.alert_count = 0
        self.max_alerts = 2
        
        # Initialize TTS
        self.tts_engine = pyttsx3.init()
        self.tts_engine.setProperty('rate', 150)
        self.tts_engine.setProperty('volume', 1.0)
        
        # Initialize tkinter
        self.root = tk.Tk()
        self.root.withdraw()

    def detect_face_and_eyes_improved(self, frame):
        """Improved face and eye detection with better accuracy"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply multiple preprocessing techniques
        gray = cv2.equalizeHist(gray)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Detect faces with improved parameters
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.05, 
            minNeighbors=6, 
            minSize=(40, 40),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        if len(faces) == 0:
            return None, "No Face Detected"
        
        # Get the largest face
        face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = face
        
        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Detect eyes in the face region with improved method
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        
        # Try multiple eye detection methods with better parameters
        eyes1 = self.eye_cascade.detectMultiScale(roi_gray, 1.1, 4, minSize=(15, 15))
        eyes2 = self.eye_glasses_cascade.detectMultiScale(roi_gray, 1.1, 4, minSize=(15, 15))
        
        # Combine and filter eye detections
        all_eyes = list(eyes1) + list(eyes2)
        valid_eyes = self.filter_eye_detections(all_eyes, roi_gray.shape)
        
        # Draw eye rectangles
        for (ex, ey, ew, eh) in valid_eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
        
        # Calculate improved attention score
        attention_score = self.calculate_improved_attention_score(valid_eyes, face, frame)
        
        # Determine status with better thresholds
        if attention_score >= 0.85:
            status = "Highly Focused"
        elif attention_score >= 0.7:
            status = "Focused"
        elif attention_score >= 0.5:
            status = "Partially Focused"
        elif attention_score >= 0.3:
            status = "Distracted"
        else:
            status = "Not Focused"
        
        return {
            'attention_score': attention_score,
            'status': status,
            'face_center': (x + w // 2, y + h // 2),
            'eyes_detected': len(valid_eyes),
            'face_size': w * h
        }, status

    def filter_eye_detections(self, eyes, roi_shape):
        """Improved eye detection filtering"""
        if len(eyes) == 0:
            return []
        
        # Remove duplicate detections
        filtered_eyes = []
        for eye in eyes:
            is_duplicate = False
            for existing in filtered_eyes:
                if self.eye_overlap(eye, existing) > 0.3:
                    is_duplicate = True
                    break
            if not is_duplicate:
                filtered_eyes.append(eye)
        
        # Sort by size and take the best 2
        filtered_eyes.sort(key=lambda x: x[2] * x[3], reverse=True)
        return filtered_eyes[:2]

    def eye_overlap(self, eye1, eye2):
        """Calculate overlap between two eye detections"""
        x1, y1, w1, h1 = eye1
        x2, y2, w2, h2 = eye2
        
        # Calculate intersection
        x_left = max(x1, x2)
        y_top = max(y1, y2)
        x_right = min(x1 + w1, x2 + w2)
        y_bottom = min(y1 + h1, y2 + h2)
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        intersection = (x_right - x_left) * (y_bottom - y_top)
        union = w1 * h1 + w2 * h2 - intersection
        
        return intersection / union if union > 0 else 0.0

    def calculate_improved_attention_score(self, eyes, face, frame):
        """Calculate improved attention score with multiple factors"""
        base_score = 0.0
        
        # Eye detection factor (40% weight)
        if len(eyes) >= 2:
            base_score += 0.4
        elif len(eyes) == 1:
            base_score += 0.2
        
        # Face position factor (25% weight)
        face_x, face_y, face_w, face_h = face
        frame_center_x = frame.shape[1] // 2
        frame_center_y = frame.shape[0] // 2
        face_center_x = face_x + face_w // 2
        face_center_y = face_y + face_h // 2
        
        # Calculate distance from center
        center_distance = np.sqrt((face_center_x - frame_center_x)**2 + (face_center_y - frame_center_y)**2)
        max_distance = np.sqrt(frame_center_x**2 + frame_center_y**2)
        position_score = 1.0 - (center_distance / max_distance)
        base_score += position_score * 0.25
        
        # Face size factor (20% weight)
        face_area = face_w * face_h
        frame_area = frame.shape[0] * frame.shape[1]
        size_ratio = face_area / frame_area
        if 0.08 <= size_ratio <= 0.25:
            base_score += 0.2
        elif size_ratio < 0.08:
            base_score += 0.1
        else:
            base_score += 0.15
        
        # Eye position factor (15% weight)
        if len(eyes) >= 2:
            # Check if eyes are roughly horizontal
            eye1, eye2 = eyes[0], eyes[1]
            y_diff = abs(eye1[1] - eye2[1])
            if y_diff < 15:  # Eyes are roughly horizontal
                base_score += 0.15
            elif y_diff < 25:
                base_score += 0.1
        
        return min(1.0, base_score)

    def update_autism_score_improved(self, attention_score, result):
        """Improved autism score calculation with multiple behavioral patterns"""
        # Update behavioral patterns
        self.attention_history.append(attention_score)
        self.gaze_patterns.append(result['face_center'])
        self.eye_contact_history.append(result['eyes_detected'])
        
        # Calculate autism score based on multiple factors
        if len(self.attention_history) >= 10:
            # Factor 1: Attention consistency
            attention_std = np.std(list(self.attention_history))
            attention_factor = min(1.0, attention_std * 2)
            
            # Factor 2: Eye contact patterns
            eye_contact_avg = np.mean(list(self.eye_contact_history))
            eye_contact_factor = 1.0 - (eye_contact_avg / 2.0)
            
            # Factor 3: Gaze stability
            if len(self.gaze_patterns) >= 5:
                gaze_positions = np.array(list(self.gaze_patterns))
                gaze_variance = np.var(gaze_positions, axis=0)
                gaze_stability = 1.0 - min(1.0, np.mean(gaze_variance) / 1000)
            else:
                gaze_stability = 0.5
            
            # Factor 4: Low attention episodes
            low_attention_count = sum(1 for score in self.attention_history if score < 0.5)
            low_attention_factor = low_attention_count / len(self.attention_history)
            
            # Weighted combination
            self.autism_score = (
                attention_factor * 0.3 +
                eye_contact_factor * 0.25 +
                (1.0 - gaze_stability) * 0.25 +
                low_attention_factor * 0.2
            ) * 100
            
            # Calculate confidence based on data quality
            self.autism_confidence = min(1.0, len(self.attention_history) / 30.0)
            
            # Detect autism pattern
            self.autism_detected = self.autism_score > 60 and self.autism_confidence > 0.7

    def play_alert(self):
        """Play alert sound"""
        def play_sounds():
            try:
                winsound.Beep(1000, 500)
            except Exception as e:
                print(f"Sound error: {e}")
        
        threading.Thread(target=play_sounds, daemon=True).start()

    def tts_alert(self, message):
        """Speak alert message"""
        def speak():
            try:
                self.tts_engine.say(message)
                self.tts_engine.runAndWait()
            except Exception as e:
                print(f"TTS error: {e}")
        
        threading.Thread(target=speak, daemon=True).start()

    def popup_alert(self, message):
        """Show popup alert"""
        def show_popup():
            try:
                messagebox.showwarning("Attention Alert!", message)
            except Exception as e:
                print(f"Popup error: {e}")
        
        threading.Thread(target=show_popup, daemon=True).start()

    def trigger_alert(self, message="Please pay attention!"):
        """Trigger all alert methods"""
        now = time.time()
        if now - self.last_alert_time >= self.alert_interval:
            self.alert_count += 1
            if self.alert_count <= self.max_alerts:
                self.play_alert()
                self.tts_alert(message)
                self.popup_alert(message)
                self.last_alert_time = now
            else:
                self.alert_count = 0
                self.last_alert_time = now + 15

    def run(self):
        print("Starting Improved Attention Monitor... Press 'q' to quit.")
        print("Enhanced autism detection with multiple behavioral patterns")
        
        while self.cap.isOpened():
            success, frame = self.cap.read()
            if not success:
                print("Failed to read from webcam")
                break
            
            frame = cv2.flip(frame, 1)
            
            # Detect face and eyes with improved method
            result, status = self.detect_face_and_eyes_improved(frame)
            
            if result is None:
                # No face detected
                current_time = time.time()
                if current_time - self.last_face_time > self.no_face_threshold:
                    self.trigger_alert("Please look at the camera!")
                cv2.putText(frame, "No face detected!", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                # Face detected
                self.last_face_time = time.time()
                attention_score = result['attention_score']
                
                # Update autism score with improved method
                self.update_autism_score_improved(attention_score, result)
                
                # Calculate average attention
                avg_attention = np.mean(list(self.attention_history)) if self.attention_history else 0
                
                # Display information
                color = (0, 255, 0) if attention_score > 0.7 else (0, 0, 255)
                
                # Main status
                cv2.putText(frame, f"Status: {status}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                
                # Attention score
                cv2.putText(frame, f"Attention Score: {attention_score:.2f}", (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                
                # Autism possibility score
                if self.autism_detected:
                    cv2.putText(frame, f"AUTISM POSSIBILITY SCORE: {self.autism_score:.1f}%", (10, 110), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    cv2.putText(frame, f"Confidence: {self.autism_confidence:.2f}", (10, 150), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                else:
                    cv2.putText(frame, f"Autism Score: {self.autism_score:.1f}%", (10, 110), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                    cv2.putText(frame, f"Confidence: {self.autism_confidence:.2f}", (10, 150), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                
                # Show additional info
                cv2.putText(frame, f"Avg Attention: {avg_attention:.2f}", (10, 190), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                cv2.putText(frame, f"Eyes: {result['eyes_detected']}", (10, 220), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
                # Trigger alert if attention is low
                if attention_score < 0.5:
                    self.trigger_alert(f"Please focus! {status}")
            
            cv2.imshow('Improved Attention Monitor', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    monitor = ImprovedAttentionMonitor()
    monitor.run()