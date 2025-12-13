import cv2
import numpy as np
from utils.detector import ObjectDetector
from utils.state_encoder import StateEncoder
from utils.rl_agent import FrameHopperAgent

def evaluate_performance():
    """Compare FrameHopper vs processing all frames"""
    
    # Load models
    detector = ObjectDetector()
    state_encoder = StateEncoder()
    agent = FrameHopperAgent()
    agent.load_models('models')
    
    # Test on a video
    cap = cv2.VideoCapture('videos/Normal_Videos_877_x264.mp4')
    
    frames_processed = 0
    total_frames = 0
    total_reward = 0
    
    reference_frame = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        total_frames += 1
        
        if reference_frame is None or frames_processed == 0:
            # Process frame
            frames_processed += 1
            
            if reference_frame is not None:
                state_vector = state_encoder.get_state_vector(reference_frame, frame)
                state_id = agent.get_state_id(state_vector)
                skip_frames = agent.choose_action(state_id, training=False)
                
                # Simulate skipping
                for _ in range(skip_frames):
                    total_frames += 1
                    ret, _ = cap.read()
                    if not ret:
                        break
            
            reference_frame = frame.copy()
    
    cap.release()
    
    print("📈 Performance Evaluation:")
    print(f"Original frames: {total_frames}")
    print(f"Frames processed: {frames_processed}")
    print(f"Reduction: {(1-frames_processed/total_frames)*100:.1f}%")
    print(f"Compute savings: {((total_frames-frames_processed)/total_frames)*100:.1f}%")

if __name__ == "__main__":
    evaluate_performance()
