# main.py

from config import MODEL_PATH
from pipeline import run_inference

if __name__ == "__main__":
    run_inference(MODEL_PATH)
