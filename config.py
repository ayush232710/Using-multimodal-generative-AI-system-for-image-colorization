# config.py
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "Result_images")
os.makedirs(RESULT_DIR, exist_ok=True)

# Caffe colorizer files (used now in DIFFUSION tab)
PROTOTXT_PATH = os.path.join(MODEL_DIR, "models_colorization_deploy_v2.prototxt")
CAFFEMODEL_PATH = os.path.join(MODEL_DIR, "colorization_release_v2.caffemodel")
PTS_IN_HULL_PATH = os.path.join(MODEL_DIR, "pts_in_hull.npy")


# AE (PyTorch) checkpoint and sample dataset directory (adjust these paths)
AE_MODEL_PATH = os.path.join(MODEL_DIR, "AE_epoch50.pth")
AE_SAMPLE_DIR = os.path.join(BASE_DIR, "ae_samples")  # folder with sample images (or dataset val folder)
AE_NUM_SAMPLES = 6
AE_TARGET_SIZE = (128, 128)  # width, height

#GAN
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
GAN_CKPT = os.path.join(MODEL_DIR, "GAN_ckpt_epoch50.pt")

CONTACT_EMAIL = "arhant.nitnaware@mitaoe.ac.in"
RETENTION_DAYS = 30

TRANSFORMER_BW_ALPHA = 0.50
