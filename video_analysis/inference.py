"""Optional inference using user-supplied trained checkpoints (not bundled)."""
from pathlib import Path
import numpy as np

def sample_indices(frame_count, count=20):
    if frame_count < 1 or count < 1:raise ValueError("Video must contain frames and count must be positive")
    # Fixed-length sequences repeat evenly sampled frames for short videos.
    return np.rint(np.linspace(0,frame_count-1,count)).astype(int)

def read_frames(video,count=20):
    import cv2
    cap=cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():raise ValueError("Cannot open video")
        n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));indices=sample_indices(n,count)
        frames=[]
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(i));ok,frame=cap.read()
            if not ok:raise ValueError(f"Could not decode frame {i}")
            frames.append(cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),(224,224)))
        return np.asarray(frames,dtype=np.float32)
    finally:cap.release()

def predict(video,feature_checkpoint,classifier_checkpoint):
    import tensorflow as tf
    for p in (feature_checkpoint,classifier_checkpoint):
        if not Path(p).is_file():raise FileNotFoundError("Supply local trained model checkpoints")
    extractor=tf.keras.models.load_model(feature_checkpoint,compile=False)
    classifier=tf.keras.models.load_model(classifier_checkpoint,compile=False)
    frames=tf.keras.applications.vgg16.preprocess_input(read_frames(video))
    features=np.asarray(extractor.predict(frames,verbose=0))
    if features.shape!=(20,4096):raise ValueError(f"Expected VGG16 fc2 features (20,4096), got {features.shape}")
    result=np.asarray(classifier.predict(features[None,...],verbose=0)).reshape(-1)
    if len(result)!=1 or not np.isfinite(result[0]) or not 0<=result[0]<=1:raise ValueError("Expected single sigmoid probability")
    return float(result[0])
