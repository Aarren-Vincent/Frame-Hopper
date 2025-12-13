import cv2
import numpy as np
import os
import glob
import tkinter as tk
from tkinter import filedialog
from utils.detector import ObjectDetector
from utils.state_encoder import StateEncoder
from utils.rl_agent import FrameHopperAgent

def select_video_file():
    """Open file dialog to select a video file"""
    root = tk.Tk()
    root.withdraw()  # Hide the main window
    root.attributes('-topmost', True)  # Bring dialog to front
    
    file_types = [
        ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv"),
        ("MP4 files", "*.mp4"),
        ("AVI files", "*.avi"),
        ("All files", "*.*")
    ]
    
    file_path = filedialog.askopenfilename(
        title="Select a video file for inference",
        filetypes=file_types
    )
    
    root.destroy()
    return file_path

def select_output_folder():
    """Open dialog to select output folder"""
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    
    folder_path = filedialog.askdirectory(
        title="Select output folder"
    )
    
    root.destroy()
    return folder_path

def list_videos_in_folder(folder_path):
    """List all video files in a folder"""
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv']
    video_files = []
    
    for ext in video_extensions:
        video_files.extend(glob.glob(os.path.join(folder_path, ext)))
    
    return video_files

def interactive_menu():
    """Display interactive menu for user choices"""
    print("\n" + "="*60)
    print("🎬 FRAMEHOPPER INTERACTIVE INFERENCE")
    print("="*60)
    
    while True:
        print("\nSelect an option:")
        print("1. 📁 Select video file using file dialog")
        print("2. 📂 List videos in 'videos' folder and choose")
        print("3. 🎥 Use webcam (real-time)")
        print("4. 📍 Enter video path manually")
        print("5. ❌ Exit")
        
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == '1':
            video_path = select_video_file()
            if video_path and os.path.exists(video_path):
                return video_path, 'file'
            else:
                print("❌ No file selected or file doesn't exist!")
                continue
                
        elif choice == '2':
            videos_folder = "videos"
            if os.path.exists(videos_folder):
                video_files = list_videos_in_folder(videos_folder)
                if video_files:
                    print(f"\n📹 Found {len(video_files)} videos in '{videos_folder}':")
                    for i, vf in enumerate(video_files, 1):
                        print(f"  {i}. {os.path.basename(vf)}")
                    
                    while True:
                        try:
                            vid_choice = int(input(f"\nSelect video (1-{len(video_files)}): "))
                            if 1 <= vid_choice <= len(video_files):
                                return video_files[vid_choice-1], 'file'
                            else:
                                print(f"Please enter a number between 1 and {len(video_files)}")
                        except ValueError:
                            print("Please enter a valid number")
                else:
                    print(f"❌ No videos found in '{videos_folder}' folder!")
            else:
                print(f"❌ '{videos_folder}' folder doesn't exist!")
                
        elif choice == '3':
            return None, 'webcam'
            
        elif choice == '4':
            video_path = input("Enter full path to video file: ").strip()
            if os.path.exists(video_path):
                return video_path, 'file'
            else:
                print("❌ File not found! Please check the path.")
                
        elif choice == '5':
            print("👋 Exiting FrameHopper. Goodbye!")
            return None, 'exit'
            
        else:
            print("❌ Invalid choice! Please enter 1-5")

def configure_output_settings():
    """Configure output file settings interactively"""
    print("\n" + "-"*40)
    print("⚙️ OUTPUT CONFIGURATION")
    print("-"*40)
    
    # Ask for output folder
    print("\nSelect output folder:")
    print("1. Use default 'output' folder")
    print("2. Select custom folder")
    print("3. Same as input video folder")
    
    folder_choice = input("Enter choice (1-3): ").strip()
    
    if folder_choice == '1':
        output_folder = "output"
    elif folder_choice == '2':
        output_folder = select_output_folder()
        if not output_folder:
            output_folder = "output"
            print("Using default 'output' folder")
    elif folder_choice == '3':
        output_folder = None  # Will be set later based on input video
    else:
        print("Using default 'output' folder")
        output_folder = "output"
    
    # Ask for output filename
    print("\nOutput filename options:")
    print("1. Use default (result.mp4)")
    print("2. Use input video name + '_framethopper'")
    print("3. Enter custom name")
    
    name_choice = input("Enter choice (1-3): ").strip()
    
    if name_choice == '1':
        output_name = "result.mp4"
    elif name_choice == '2':
        output_name = None  # Will be set later
    elif name_choice == '3':
        output_name = input("Enter output filename (e.g., 'my_output.mp4'): ").strip()
        if not output_name.endswith('.mp4'):
            output_name += '.mp4'
    else:
        output_name = "result.mp4"
    
    return output_folder, output_name

def main():
    """Main function with interactive features"""
    
    # Create default directories
    os.makedirs('output', exist_ok=True)
    
    # Interactive menu
    video_source, source_type = interactive_menu()
    
    if source_type == 'exit':
        return
    
    # Configure output
    output_folder, output_name = configure_output_settings()
    
    # Initialize components
    print("\n" + "="*60)
    print("🔄 LOADING MODELS")
    print("="*60)
    
    try:
        detector = ObjectDetector()
        state_encoder = StateEncoder()
        agent = FrameHopperAgent()
        
        print("Loading trained models...")
        agent.load_models('models')
        print("✓ Models loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        print("Please make sure you've trained the model first (run train.py)")
        return
    
    # Setup video source
    if source_type == 'webcam':
        print("\n🎥 Starting webcam capture...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Could not open webcam!")
            return
        
        # Webcam output settings
        if output_name is None:
            output_name = "webcam_framethopper.mp4"
        if output_folder is None:
            output_folder = "output"
        
    else:  # file
        print(f"\n📁 Processing video: {os.path.basename(video_source)}")
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            print(f"❌ Could not open video file: {video_source}")
            return
        
        # Set output filename based on input if needed
        if output_name is None:
            base_name = os.path.splitext(os.path.basename(video_source))[0]
            output_name = f"{base_name}_framethopper.mp4"
        
        if output_folder is None:
            output_folder = os.path.dirname(video_source)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    if fps == 0:  # Webcam might return 0
        fps = 30
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    output_path = os.path.join(output_folder, output_name)
    
    # Ask about showing skipped frames
    print("\n" + "-"*40)
    print("👁️ DISPLAY OPTIONS")
    print("-"*40)
    show_skipped = input("Show skipped frames with overlay? (y/n): ").lower().strip() == 'y'
    
    # Video writer setup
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
    
    print("\n" + "="*60)
    print("🚀 STARTING FRAMEHOPPER INFERENCE")
    print("="*60)
    print("\nControls:")
    print("  - Press 'q' to quit")
    print("  - Press 'p' to pause/resume")
    print("  - Press 's' to save current frame")
    print("  - Press '+' to increase skip sensitivity")
    print("  - Press '-' to decrease skip sensitivity")
    
    # Skip sensitivity adjustment
    skip_multiplier = 1.0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        total_frames += 1
        
        # If we're in skip mode, just count and continue
        if current_skip_count > 0:
            frames_skipped += 1
            current_skip_count -= 1
            
            if show_skipped:
                # Show skipped frames with overlay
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
        
        # Add frame info
        info_y = 30
        cv2.putText(frame, f"Frame: {total_frames}", (10, info_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Processed: {frames_processed}", (10, info_y+30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Skipped: {frames_skipped}", (10, info_y+60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Sensitivity: {skip_multiplier:.1f}x", (10, info_y+90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 100), 2)
        
        # Get skip decision for next frames
        if reference_frame is not None:
            state_vector = state_encoder.get_state_vector(reference_frame, frame)
            state_id = agent.get_state_id(state_vector)
            skip_frames = agent.choose_action(state_id, training=False)
            
            # Apply sensitivity multiplier
            adjusted_skip = int(skip_frames * skip_multiplier)
            current_skip_count = max(1, min(adjusted_skip, 30))  # Clamp to 1-30
            
            print(f"Frame {total_frames}: Processing → Skipping next {current_skip_count} frames (base: {skip_frames}, multiplier: {skip_multiplier:.1f})")
            
            # Add skip info to frame
            cv2.putText(frame, f"Next skip: {current_skip_count}", (10, info_y+120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        else:
            print(f"Frame {total_frames}: First frame processed")
        
        reference_frame = frame.copy()
        
        # Store processed frame for output
        processed_frames.append(frame)
        
        # Display
        cv2.imshow('FrameHopper Inference', frame)
        
        # Enhanced key controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n⏹️ Stopping inference by user request...")
            break
        elif key == ord('p'):
            print("⏸️ Paused. Press any key to continue...")
            cv2.waitKey(0)
            print("▶️ Resumed...")
        elif key == ord('s'):
            save_path = os.path.join(output_folder, f"frame_{total_frames}.jpg")
            cv2.imwrite(save_path, frame)
            print(f"💾 Saved current frame to: {save_path}")
        elif key == ord('+'):
            skip_multiplier = min(skip_multiplier + 0.1, 3.0)
            print(f"➕ Skip sensitivity increased to: {skip_multiplier:.1f}x")
        elif key == ord('-'):
            skip_multiplier = max(skip_multiplier - 0.1, 0.1)
            print(f"➖ Skip sensitivity decreased to: {skip_multiplier:.1f}x")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    
    # Create output video with ONLY processed frames
    if processed_frames:
        print(f"\n📁 Creating output video with {len(processed_frames)} processed frames...")
        print(f"   Output path: {output_path}")
        
        # Initialize video writer
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for i, frame in enumerate(processed_frames):
            out.write(frame)
            if (i + 1) % 50 == 0 or i == len(processed_frames) - 1:
                print(f"   Writing frame {i+1}/{len(processed_frames)}", end='\r')
        
        out.release()
        print(f"\n   ✓ Video saved successfully!")
    
    # Print comprehensive statistics
    print(f"\n{'='*60}")
    print("📊 INFERENCE COMPLETE - DETAILED STATISTICS")
    print(f"{'='*60}")
    print(f"📁 Source: {'Webcam' if source_type == 'webcam' else os.path.basename(video_source)}")
    print(f"⏱️  Duration processed: {total_frames/fps:.1f} seconds")
    print(f"📈 Frame Statistics:")
    print(f"   - Total frames: {total_frames}")
    print(f"   - Frames processed: {frames_processed}")
    print(f"   - Frames skipped: {frames_skipped}")
    print(f"   - Processing rate: {frames_processed/total_frames*100:.1f}%")
    print(f"   - Compute savings: {frames_skipped/total_frames*100:.1f}%")
    print(f"🎯 Efficiency:")
    print(f"   - Speedup factor: {total_frames/frames_processed:.1f}x")
    print(f"   - Final skip multiplier: {skip_multiplier:.1f}x")
    print(f"💾 Output:")
    print(f"   - Saved to: {output_path}")
    print(f"   - Output frames: {len(processed_frames)}")
    print(f"   - Output duration: {len(processed_frames)/fps:.1f} seconds")
    print(f"{'='*60}")
    
    # Save statistics to file
    stats_path = os.path.join(output_folder, "inference_stats.txt")
    with open(stats_path, 'w') as f:
        f.write(f"FrameHopper Inference Statistics\n")
        f.write(f"="*50 + "\n")
        f.write(f"Source: {video_source if video_source else 'Webcam'}\n")
        f.write(f"Date: {os.path.basename(output_path)}\n")
        f.write(f"\nFrame Statistics:\n")
        f.write(f"  Total frames: {total_frames}\n")
        f.write(f"  Frames processed: {frames_processed}\n")
        f.write(f"  Frames skipped: {frames_skipped}\n")
        f.write(f"  Processing rate: {frames_processed/total_frames*100:.1f}%\n")
        f.write(f"  Compute savings: {frames_skipped/total_frames*100:.1f}%\n")
        f.write(f"  Speedup factor: {total_frames/frames_processed:.1f}x\n")
    
    print(f"📝 Statistics saved to: {stats_path}")

if __name__ == "__main__":
    main()