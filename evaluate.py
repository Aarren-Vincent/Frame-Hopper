import cv2
import numpy as np
from utils.detector import ObjectDetector
from utils.state_encoder import StateEncoder
from utils.rl_agent import FrameHopperAgent

def evaluate_performance():
    """Compare FrameHopper vs processing all frames"""
    
    # Load models
    print("Loading trained models...")
    detector = ObjectDetector()
    state_encoder = StateEncoder()
    agent = FrameHopperAgent()
    agent.load_models('models')
    print("✓ Models loaded successfully!")
    
    # Test on a video
    video_path = 'videos/Normal_Videos_877_x264.mp4'
    print(f"Testing on video: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video properties: {total_video_frames} frames, {fps} FPS")
    
    # FrameHopper statistics
    frames_processed = 0
    frames_skipped = 0
    current_frame_idx = 0
    reference_frame = None
    
    print("\nRunning FrameHopper evaluation...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        current_frame_idx += 1
        
        # First frame or after skip period
        if reference_frame is None or frames_skipped <= 0:
            # Process this frame
            frames_processed += 1
            
            # Get skip decision for next frames
            if reference_frame is not None:
                state_vector = state_encoder.get_state_vector(reference_frame, frame)
                state_id = agent.get_state_id(state_vector)
                skip_frames = agent.choose_action(state_id, training=False)
                frames_skipped = skip_frames
                
                # Skip the next frames
                for _ in range(skip_frames):
                    frames_skipped -= 1
                    current_frame_idx += 1
                    ret, _ = cap.read()
                    if not ret:
                        break
            
            reference_frame = frame.copy()
        
        else:
            # This frame is being skipped
            frames_skipped -= 1
    
    cap.release()
    
    # Calculate statistics
    skipped_count = total_video_frames - frames_processed
    processing_rate = frames_processed / total_video_frames * 100
    savings_rate = skipped_count / total_video_frames * 100
    
    print("\n" + "="*50)
    print("📈 FRAMEHOPPER PERFORMANCE EVALUATION")
    print("="*50)
    print(f"Video Analysis:")
    print(f"  Total frames in video: {total_video_frames}")
    print(f"  Video duration: {total_video_frames/fps:.1f} seconds")
    print(f"\nFrameHopper Results:")
    print(f"  Frames processed: {frames_processed}")
    print(f"  Frames skipped: {skipped_count}")
    print(f"  Processing rate: {processing_rate:.1f}%")
    print(f"  Compute savings: {savings_rate:.1f}%")
    
    # Calculate time savings
    original_processing_time = total_video_frames * 0.375  # 375ms per frame from your logs
    hopper_processing_time = frames_processed * 0.375
    time_saved = original_processing_time - hopper_processing_time
    
    print(f"\nTime Analysis (assuming 375ms per detection):")
    print(f"  Original processing time: {original_processing_time/1000:.1f} seconds")
    print(f"  FrameHopper processing time: {hopper_processing_time/1000:.1f} seconds")
    print(f"  Time saved: {time_saved/1000:.1f} seconds ({time_saved/original_processing_time*100:.1f}%)")
    print("="*50)

if __name__ == "__main__":
    evaluate_performance()