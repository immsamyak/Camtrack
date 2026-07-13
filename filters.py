"""
Filters module — Multiple CapCut-style effects that can auto-cycle.

Effects:
0. Thermal (Heatmap + Glow)
1. Neon Edges (Sobel edge detection + Bright Cyan/Magenta tint)
2. Glitch (RGB splitting + scanlines)
3. X-Ray (Inverted + Green tint + High Contrast)
"""

import cv2
import numpy as np

class FilterManager:
    """Manages different visual filters and applies them to a frame."""
    
    def __init__(self):
        self.current_filter_index = 0
        self.num_filters = 4
        self.names = ["Thermal", "Neon", "Glitch", "X-Ray"]

    def set_filter(self, index: int):
        self.current_filter_index = index % self.num_filters

    def get_filter_name(self) -> str:
        return self.names[self.current_filter_index]

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Apply the currently active filter to the given frame."""
        idx = self.current_filter_index
        
        if idx == 0:
            return self._apply_thermal(frame)
        elif idx == 1:
            return self._apply_neon(frame)
        elif idx == 2:
            return self._apply_glitch(frame)
        elif idx == 3:
            return self._apply_xray(frame)
        
        return frame

    def _apply_thermal(self, frame: np.ndarray) -> np.ndarray:
        """Original Thermal Heatmap effect."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Increase contrast
        gray = cv2.equalizeHist(gray)
        
        # Apply colormap
        thermal = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
        
        # Add glow (blur and blend)
        blur = cv2.GaussianBlur(thermal, (31, 31), 0)
        glow = cv2.addWeighted(thermal, 0.7, blur, 0.5, 0)
        
        return glow

    def _apply_neon(self, frame: np.ndarray) -> np.ndarray:
        """Neon Edges effect (CapCut style)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Sobel edges
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edges = cv2.magnitude(gx, gy)
        
        # Normalize and threshold
        edges = np.clip((edges / np.max(edges)) * 255.0, 0, 255).astype(np.uint8)
        _, edges = cv2.threshold(edges, 50, 255, cv2.THRESH_TOZERO)
        
        # Colorize edges (Cyan/Magenta mix)
        neon = np.zeros_like(frame)
        # Blue channel (Cyan part)
        neon[:, :, 0] = cv2.addWeighted(edges, 1.0, np.zeros_like(edges), 0, 0)
        # Green channel (Cyan part)
        neon[:, :, 1] = cv2.addWeighted(edges, 0.8, np.zeros_like(edges), 0, 0)
        # Red channel (Magenta part)
        neon[:, :, 2] = cv2.addWeighted(edges, 0.5, np.zeros_like(edges), 0, 0)
        
        # Add glow
        blur = cv2.GaussianBlur(neon, (15, 15), 0)
        final_neon = cv2.addWeighted(neon, 0.8, blur, 0.6, 0)
        
        # Keep a dim version of the original frame so it's not totally black
        dim_orig = cv2.convertScaleAbs(frame, alpha=0.3, beta=0)
        
        return cv2.add(dim_orig, final_neon)

    def _apply_glitch(self, frame: np.ndarray) -> np.ndarray:
        """RGB Split Glitch + Scanlines effect."""
        h, w = frame.shape[:2]
        glitch = np.zeros_like(frame)
        
        shift_x = 10  # Pixel shift amount
        
        # Split channels: B G R
        b, g, r = cv2.split(frame)
        
        # Shift Red channel Right
        r_shifted = np.roll(r, shift_x, axis=1)
        r_shifted[:, :shift_x] = 0
        
        # Shift Blue channel Left
        b_shifted = np.roll(b, -shift_x, axis=1)
        b_shifted[:, -shift_x:] = 0
        
        # Green stays in place
        glitch = cv2.merge([b_shifted, g, r_shifted])
        
        # Add random horizontal static lines
        num_lines = 15
        for _ in range(num_lines):
            thickness = np.random.randint(1, 4)
            y = np.random.randint(0, h - thickness)
            
            # Add white/gray noise line
            glitch[y:y+thickness, :] = cv2.add(
                glitch[y:y+thickness, :], 
                np.random.randint(50, 150, (thickness, w, 3), dtype=np.uint8)
            )
            
        return glitch

    def _apply_xray(self, frame: np.ndarray) -> np.ndarray:
        """X-Ray / Invert effect with eerie green tint."""
        # Invert colors
        inverted = cv2.bitwise_not(frame)
        
        # Convert to grayscale
        gray = cv2.cvtColor(inverted, cv2.COLOR_BGR2GRAY)
        
        # Increase contrast heavily
        gray = cv2.convertScaleAbs(gray, alpha=1.5, beta=10)
        
        # Tint with spooky green
        xray = np.zeros_like(frame)
        xray[:, :, 0] = gray * 0.5  # Blue
        xray[:, :, 1] = gray        # Green (Strong)
        xray[:, :, 2] = gray * 0.3  # Red
        
        return xray
