import cv2
import numpy as np
import os
from utils.detector import ObjectDetector
from utils.state_encoder import StateEncoder
from utils.rl_agent import FrameHopperAgent

def main():
    # Configuration
    VIDEO_PATH = "videos/Normal_Videos_877_x264.mp4"
    MODELS_DIR = "models"
    THETA = 0.2  # Error threshold (1 - target_F1)
    MAX_SKIP = 30  # Maximum frames to skip
    
    # Create directories
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Initialize components
    detector = ObjectDetector()
    state_encoder = StateEncoder()
    agent = FrameHopperAgent(action_size=MAX_SKIP)
    
    # Step 1: Collect state vectors for clustering
    print("Step 1: Collecting state vectors for clustering...")
    cap = cv2.VideoCapture(VIDEO_PATH)
    state_vectors = []
    frame_count = 0
    max_frames_for_clustering = 1000
    
    ret, prev_frame = cap.read()
    while ret and len(state_vectors) < max_frames_for_clustering:
        ret, curr_frame = cap.read()
        if not ret:
            break
            
        state_vector = state_encoder.get_state_vector(prev_frame, curr_frame)
        state_vectors.append(state_vector)
        prev_frame = curr_frame
        frame_count += 1
        
        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames for clustering")
    
    cap.release()
    
    # Fit K-Means on collected state vectors
    print("Fitting K-Means clustering...")
    state_vectors_array = np.array(state_vectors)
    agent.kmeans.fit(state_vectors_array)
    agent.is_kmeans_fitted = True
    
    # Step 2: RL Training
    print("Step 2: Starting RL Training...")
    num_episodes = 10
    
    for episode in range(num_episodes):
        cap = cv2.VideoCapture(VIDEO_PATH)
        total_reward = 0
        step_count = 0
        
        ret, prev_frame = cap.read()
        prev_detections = detector.detect(prev_frame)
        
        frame_index = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        while ret and frame_index < total_frames - MAX_SKIP:
            # Get current state
            ret, curr_frame = cap.read()
            if not ret:
                break
                
            state_vector = state_encoder.get_state_vector(prev_frame, curr_frame)
            state_id = agent.get_state_id(state_vector)
            
            # Choose action
            action = agent.choose_action(state_id, training=True)
            
            # Take action (skip frames)
            skip_frames = min(action, total_frames - frame_index - 1)
            
            # Calculate reward based on error after skipping
            target_frame_index = frame_index + skip_frames
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_index)
            ret, target_frame = cap.read()
            
            if ret:
                target_detections = detector.detect(target_frame)
                f1_score = detector.calculate_f1_score(prev_detections, target_detections)
                error = 1 - f1_score
                
                # Calculate reward
                if error < THETA:
                    reward = skip_frames  # Higher reward for more skipping with low error
                else:
                    reward = -10  # Penalty for high error
                
                # Get next state for SARSA
                ret, next_frame = cap.read()
                if ret:
                    next_state_vector = state_encoder.get_state_vector(curr_frame, next_frame)
                    next_state_id = agent.get_state_id(next_state_vector)
                    next_action = agent.choose_action(next_state_id, training=True)
                    
                    # Update Q-value
                    agent.update_q_value(state_id, action, reward, next_state_id, next_action)
                    
                    total_reward += reward
                    step_count += 1
                    
                    # Update for next iteration
                    prev_frame = curr_frame
                    prev_detections = target_detections
                    frame_index = target_frame_index
            
            frame_index += 1
        
        cap.release()
        agent.decay_exploration()
        
        print(f"Episode {episode + 1}/{num_episodes}, Total Reward: {total_reward:.2f}, "
              f"Exploration Rate: {agent.exploration_rate:.3f}")
    
    # Save trained models
    print("Saving trained models...")
    agent.save_models(MODELS_DIR)
    print("Training completed!")

if __name__ == "__main__":
    main()
