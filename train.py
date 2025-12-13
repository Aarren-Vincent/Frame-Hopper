import cv2
import numpy as np
import os
import glob
from utils.detector import ObjectDetector
from utils.state_encoder import StateEncoder
from utils.rl_agent import FrameHopperAgent

def collect_state_vectors_for_clustering(video_paths, state_encoder, max_frames_per_video=500):
    """Collect state vectors from multiple videos for clustering"""
    print("Step 1: Collecting state vectors from all videos for clustering...")
    all_state_vectors = []
    
    for video_path in video_paths:
        print(f"  Processing {os.path.basename(video_path)}...")
        cap = cv2.VideoCapture(video_path)
        state_vectors = []
        frame_count = 0
        
        ret, prev_frame = cap.read()
        while ret and len(state_vectors) < max_frames_per_video:
            ret, curr_frame = cap.read()
            if not ret:
                break
                
            state_vector = state_encoder.get_state_vector(prev_frame, curr_frame)
            state_vectors.append(state_vector)
            prev_frame = curr_frame
            frame_count += 1
            
            if frame_count % 100 == 0:
                print(f"    Processed {frame_count} frames")
        
        cap.release()
        all_state_vectors.extend(state_vectors)
        print(f"  ✓ Collected {len(state_vectors)} vectors from {os.path.basename(video_path)}")
    
    return np.array(all_state_vectors)

def train_on_video(video_path, detector, state_encoder, agent, theta, max_skip):
    """Train the agent on a single video"""
    print(f"Training on {os.path.basename(video_path)}...")
    
    cap = cv2.VideoCapture(video_path)
    total_reward = 0
    step_count = 0
    
    ret, prev_frame = cap.read()
    if not ret:
        print(f"  ✗ Could not read video: {video_path}")
        return total_reward, step_count
        
    prev_detections = detector.detect(prev_frame)
    
    frame_index = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    while ret and frame_index < total_frames - max_skip:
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
            if error < theta:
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
    print(f"  ✓ Completed training on {os.path.basename(video_path)} - Reward: {total_reward:.2f}, Steps: {step_count}")
    return total_reward, step_count

def main():
    # Configuration
    VIDEOS_DIR = "videos"
    MODELS_DIR = "models"
    THETA = 0.2  # Error threshold (1 - target_F1)
    MAX_SKIP = 30  # Maximum frames to skip
    NUM_EPISODES = 10
    
    # Create directories
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(VIDEOS_DIR, exist_ok=True)
    
    # Find ALL video files in the videos directory
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv']
    video_paths = []
    for ext in video_extensions:
        video_paths.extend(glob.glob(os.path.join(VIDEOS_DIR, ext)))
    
    if not video_paths:
        print(f"❌ No video files found in {VIDEOS_DIR} directory!")
        print("Please place your training videos in the 'videos' folder.")
        return
    
    print(f"📹 Found {len(video_paths)} videos for training:")
    for vp in video_paths:
        print(f"  - {os.path.basename(vp)}")
    
    # Initialize components
    detector = ObjectDetector()
    state_encoder = StateEncoder()
    agent = FrameHopperAgent(action_size=MAX_SKIP)
    
    # Step 1: Collect state vectors from ALL videos for clustering
    all_state_vectors = collect_state_vectors_for_clustering(video_paths, state_encoder)
    
    if len(all_state_vectors) == 0:
        print("❌ No state vectors collected. Check your video files.")
        return
    
    print(f"✓ Collected total of {len(all_state_vectors)} state vectors")
    
    # Fit K-Means on collected state vectors from all videos
    print("Fitting K-Means clustering on all state vectors...")
    agent.kmeans.fit(all_state_vectors)
    agent.is_kmeans_fitted = True
    
    # Step 2: RL Training on multiple videos
    print(f"\nStep 2: Starting RL Training on {len(video_paths)} videos for {NUM_EPISODES} episodes...")
    
    for episode in range(NUM_EPISODES):
        episode_total_reward = 0
        episode_total_steps = 0
        
        # Shuffle video order for each episode (better training)
        np.random.shuffle(video_paths)
        
        for video_path in video_paths:
            video_reward, video_steps = train_on_video(
                video_path, detector, state_encoder, agent, THETA, MAX_SKIP
            )
            episode_total_reward += video_reward
            episode_total_steps += video_steps
        
        # Decay exploration after each episode (all videos)
        agent.decay_exploration()
        
        print(f"📊 Episode {episode + 1}/{NUM_EPISODES}, "
              f"Total Reward: {episode_total_reward:.2f}, "
              f"Total Steps: {episode_total_steps}, "
              f"Exploration Rate: {agent.exploration_rate:.3f}")
    
    # Save trained models
    print("\n💾 Saving trained models...")
    agent.save_models(MODELS_DIR)
    
    # Print training summary
    print(f"\n🎉 Training completed!")
    print(f"   - Trained on {len(video_paths)} videos")
    print(f"   - Completed {NUM_EPISODES} episodes")
    print(f"   - Models saved to {MODELS_DIR}/")
    print(f"   - Final exploration rate: {agent.exploration_rate:.3f}")

if __name__ == "__main__":
    main()
