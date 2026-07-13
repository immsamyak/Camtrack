"""
Configuration constants for the Instagram-style finger-tracking effect.
All tunable parameters are centralized here.
"""

# ─── Resolution & FPS ───────────────────────────────────────────────
PORTRAIT_WIDTH = 1080
PORTRAIT_HEIGHT = 1920
TARGET_FPS = 60

# ─── Camera ─────────────────────────────────────────────────────────
CAMERA_INDEX = 0
CAMERA_FLIP = True  # Mirror mode (horizontal flip)

# ─── MediaPipe Hands ────────────────────────────────────────────────
MAX_NUM_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.7
MODEL_COMPLEXITY = 0  # 0 = fastest, 1 = full

# MediaPipe landmark indices
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
THUMB_IP = 3
INDEX_DIP = 7

# ─── Smoothing ──────────────────────────────────────────────────────
EMA_ALPHA = 0.40            # Base smoothing factor (0 = max smooth, 1 = no smooth)
EMA_ALPHA_MIN = 0.15        # When fingers barely move
EMA_ALPHA_MAX = 0.70        # When fingers move fast
VELOCITY_SCALE = 300.0      # Pixels/frame to normalize velocity

# ─── Pinch Detection ───────────────────────────────────────────────
PINCH_THRESHOLD_OPEN = 80   # Pixels — pinch is "open" above this
PINCH_THRESHOLD_CLOSE = 50  # Pixels — pinch is "closed" below this
PINCH_HYSTERESIS = True     # Use hysteresis to avoid flickering

# ─── Perspective Warp ──────────────────────────────────────────────
TEXTURE_PATH = "assets/floating_texture.png"
WARP_BORDER_MODE = 0        # cv2.BORDER_CONSTANT
TEXTURE_SCALE = 1.0         # Scale factor for the texture
DEPTH_FADE_MIN = 0.4        # Minimum opacity when fingers are close
DEPTH_FADE_MAX = 1.0        # Maximum opacity when fingers are apart

# ─── Thermal Heatmap ───────────────────────────────────────────────
HEATMAP_BLEND_ALPHA = 0.55  # Blend weight of thermal overlay
SKIN_BOOST_FACTOR = 1.6     # Brightness boost for skin/body regions
OBJECT_HEAT_BOOST = 1.4     # Extra heat glow for the floating object

# Skin detection HSV ranges
SKIN_HSV_LOWER = (0, 30, 60)
SKIN_HSV_UPPER = (25, 180, 255)
SKIN_HSV_LOWER2 = (160, 30, 60)
SKIN_HSV_UPPER2 = (180, 180, 255)

# ─── Glow & Chromatic ──────────────────────────────────────────────
GLOW_KERNEL_SIZE = 51       # Must be odd
GLOW_INTENSITY = 0.35       # Additive blend strength
CHROMATIC_SHIFT_PX = 3      # Pixel offset for R/B channel shift
VIGNETTE_STRENGTH = 0.55    # 0 = no vignette, 1 = full black corners

# ─── Colormaps ──────────────────────────────────────────────────────
# Toggle between these with 'T' key
COLORMAP_PRIMARY = 11       # cv2.COLORMAP_INFERNO
COLORMAP_SECONDARY = 2      # cv2.COLORMAP_JET

# ─── Video Recording ───────────────────────────────────────────────
OUTPUT_DIR = "output"
OUTPUT_CODEC = "mp4v"       # Fallback; will try avc1/H264 first
OUTPUT_FPS = 60

# ─── Key Bindings ──────────────────────────────────────────────────
KEY_QUIT = ord('q')
KEY_RECORD = ord('r')
KEY_TOGGLE_COLORMAP = ord('t')
KEY_TOGGLE_EFFECT = ord('e')
