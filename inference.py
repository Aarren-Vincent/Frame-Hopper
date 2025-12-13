import cv2
import numpy as np
import os
import argparse
from utils.detector import ObjectDetector
from utils.state_encoder import StateEncoder
from utils.rl_agent import FrameHopperAgent

def main():
    parser = argparse.ArgumentParser(description='FrameHopper Inference')
    parser.add_argument('--video', type=str, help='Path to video file')
    parser.add_argument('--webcam', action='store_true', help='Use webcam')
    parser.add_argument('--output', type=str, default='output/result.mp4', help='Output video path')
    parser.add_argument('--show_skipped', action='store_true', help='Show skipped frames with overlay')
    args = parser.parse_args()
    
    # Create directories
    os.makedirs('output', exist_ok=True)
    
    # Initialize components
    detector = ObjectDetector()
    state_encoder = StateEncoder()
    agent = FrameHopperAgent()
    
    # Load trained models
    print("Loading trained models...")
    agent.load_models('models')
    print("✓ Models loaded successfully!")
    
    # Setup video source
    if args.webcam:
        cap = cv2.VideoCapture(0)
        print("Using webcam...")
    elif args.video:
        cap = cv2.VideoCapture(args.video)
        print(f"Processing video: {args.video}")
    else:
        print("Please specify --video or --webcam")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_input_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Video writer setup - we'll create this after we know the output length
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = None
    
    # Inference variables
    frames_processed = 0
    frames_skipped = 0
    total_frames = 0
    reference_frame = None
    current_skip_count = 0
    
    # Store processed frames for output video
    processed_frames = []
    
    print("Starting FrameHopper inference...")
    print("Press 'q' to quit, 'p' to pause")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        total_frames += 1
        
        # If we're in skip mode, just count and continue
        if current_skip_count > 0:
            frames_skipped += 1
            current_skip_count -= 1
            
            if args.show_skipped:
                # Optional: show skipped frames with overlay
                skipped_frame = frame.copy()
                cv2.putText(skipped_frame, f"SKIPPED ({current_skip_count} left)", 
                           (width//2-150, height//2), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                cv2.putText(skipped_frame, f"Frame {total_frames}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow('FrameHopper Inference', skipped_frame)
            else:
                # Just show the last processed frame
                if processed_frames:
                    cv2.imshow('FrameHopper Inference', processed_frames[-1])
            
            continue
        
        # Process this frame (not skipping)
        frames_processed += 1
        
        # Run object detection
        detections = detector.detect(frame)
        
        # Draw bounding boxes
        for det in detections:
            x1, y1, x2, y2, conf, cls_id = det
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            label = f"{detector.model.names[int(cls_id)]} {conf:.2f}"
            cv2.putText(frame, label, (int(x1), int(y1)-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Add frame info (REMOVED the "PROCESSED" title)
        cv2.putText(frame, f"Frame: {total_frames}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Processed: {frames_processed}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Skipped: {frames_skipped}", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Get skip decision for next frames
        if reference_frame is not None:
            state_vector = state_encoder.get_state_vector(reference_frame, frame)
            state_id = agent.get_state_id(state_vector)
            skip_frames = agent.choose_action(state_id, training=False)
            current_skip_count = skip_frames
            print(f"Frame {total_frames}: Processing → Skipping next {skip_frames} frames")
            
            # Add skip info to frame
            cv2.putText(frame, f"Next skip: {skip_frames}", (10, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        else:
            print(f"Frame {total_frames}: First frame processed")
        
        reference_frame = frame.copy()
        
        # Store processed frame for output
        processed_frames.append(frame)
        
        # Display
        cv2.imshow('FrameHopper Inference', frame)
        
        # Key controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            cv2.waitKey(0)
    
    # Cleanup input
    cap.release()
    cv2.destroyAllWindows()
    
    # Create output video with ONLY processed frames
    if processed_frames:
        print(f"\nCreating output video with {len(processed_frames)} processed frames...")
        
        # Initialize video writer with processed frames count
        out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        
        for i, frame in enumerate(processed_frames):
            out.write(frame)
            print(f"Writing processed frame {i+1}/{len(processed_frames)}", end='\r')
        
        out.release()
    
    # Print statistics
    print(f"\n{'='*50}")
    print(f"📊 INFERENCE COMPLETE:")
    print(f"{'='*50}")
    print(f"Input video:")
    print(f"  - Total frames: {total_frames}")
    print(f"  - Duration: {total_frames/fps:.1f} seconds")
    print(f"  - FPS: {fps}")
    print(f"FrameHopper results:")
    print(f"  - Frames processed: {frames_processed}")
    print(f"  - Frames skipped: {frames_skipped}")
    print(f"  - Processing rate: {frames_processed/total_frames*100:.1f}%")
    print(f"  - Compute savings: {(1-frames_processed/total_frames)*100:.1f}%")
    print(f"Output video:")
    print(f"  - Frames in output: {len(processed_frames)}")
    print(f"  - Output duration: {len(processed_frames)/fps:.1f} seconds")
    print(f"  - Output file: {args.output}")
    print(f"{'='*50}")

if __name__ == "__main__":
    main()
