import cv2
import mediapipe as mp
import numpy as np
import urllib.request
import os

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- Download model if not present ---
MODEL_PATH = "pose_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"

def download_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading MediaPipe pose landmarker model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")

download_model()

def calculate_distance(p1, p2):
    """Calculates 3D Euclidean distance between two landmarks."""
    return np.sqrt((p2.x - p1.x)**2 + (p2.y - p1.y)**2 + (p2.z - p1.z)**2)

def extract_measurements(image_bytes: bytes, reference_height_cm: float = 170.0) -> dict:
    """
    Extract body measurements from an image.
    Uses MediaPipe's pose_world_landmarks which estimates real-world 3D coordinates in meters.
    We normalize these measurements against a known/estimated height to get accurate cm values.
    """
    # Load image from bytes
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Could not decode image.")

    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_height, image_width, _ = image_rgb.shape

    # --- New Tasks API setup ---
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        output_segmentation_masks=False
    )

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=image_rgb
        )
        results = landmarker.detect(mp_image)

    # Check if pose was detected
    if not results.pose_world_landmarks or len(results.pose_world_landmarks) == 0:
        raise ValueError("No human pose detected in the image.")

    # Use world landmarks (3D in meters) — same as their original intention
    landmarks = results.pose_world_landmarks[0]

    # --- Everything below is identical to their original logic ---

    # Calculate raw 3D distances (MediaPipe outputs these roughly in meters)
    # Scale everything based on the reference height

    # 1. Estimate Height (Nose to average of ankles)
    mid_ankle_x = (landmarks[27].x + landmarks[28].x) / 2
    mid_ankle_y = (landmarks[27].y + landmarks[28].y) / 2
    mid_ankle_z = (landmarks[27].z + landmarks[28].z) / 2

    class MockLandmark:
        def init(self, x, y, z):
            self.x = x
            self.y = y
            self.z = z

    mid_ankle = MockLandmark(mid_ankle_x, mid_ankle_y, mid_ankle_z)

    raw_height = calculate_distance(landmarks[0], mid_ankle)

    # 2. Scale factor: desired height / raw height
    scale_factor = reference_height_cm / raw_height

    # 3. Shoulder Width
    raw_shoulder_width = calculate_distance(landmarks[11], landmarks[12])
    shoulder_width_cm = raw_shoulder_width * scale_factor

    # 4. Hips
    raw_hip_width = calculate_distance(landmarks[23], landmarks[24])
    hip_width_cm = raw_hip_width * scale_factor
    hips_cm = hip_width_cm * 2.5

    # 5. Waist
    waist_width_cm = ((shoulder_width_cm + hip_width_cm) / 2) * 0.85
    waist_cm = waist_width_cm * 2.5

    # 6. Chest
    chest_width_cm = shoulder_width_cm * 0.95
    chest_cm = chest_width_cm * 2.5

    return {
        "height_cm": round(reference_height_cm, 1),
        "shoulder_width_cm": round(shoulder_width_cm, 1),
        "chest_cm": round(chest_cm, 1),
        "waist_cm": round(waist_cm, 1),
        "hips_cm": round(hips_cm, 1)
    }
