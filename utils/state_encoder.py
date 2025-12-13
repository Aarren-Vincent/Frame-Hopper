import cv2
import numpy as np

class StateEncoder:
    def __init__(self, grid_size=(3, 3)):
        self.grid_size = grid_size
        self.rows, self.cols = grid_size
        
    def get_state_vector(self, frame1, frame2):
        """Calculate 9-element state vector from two frames"""
        if frame1 is None or frame2 is None:
            return np.zeros(self.rows * self.cols)
            
        # Resize frames to same size for comparison
        h, w = 180, 320  # Reduced resolution for efficiency
        frame1_resized = cv2.resize(frame1, (w, h))
        frame2_resized = cv2.resize(frame2, (w, h))
        
        # Convert to grayscale
        gray1 = cv2.cvtColor(frame1_resized, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2_resized, cv2.COLOR_BGR2GRAY)
        
        # Calculate chunk dimensions
        chunk_h = h // self.rows
        chunk_w = w // self.cols
        
        state_vector = []
        
        for i in range(self.rows):
            for j in range(self.cols):
                # Extract chunk
                y1, y2 = i * chunk_h, (i + 1) * chunk_h
                x1, x2 = j * chunk_w, (j + 1) * chunk_w
                
                chunk1 = gray1[y1:y2, x1:x2]
                chunk2 = gray2[y1:y2, x1:x2]
                
                # Calculate normalized pixel difference
                diff = np.abs(chunk1.astype(float) - chunk2.astype(float))
                normalized_diff = np.sum(diff) / (255 * chunk1.size)
                
                state_vector.append(normalized_diff)
        
        return np.array(state_vector)
