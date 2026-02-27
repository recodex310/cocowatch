import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Settings
MODEL_PATH = 'model.h5'
UPLOAD_FOLDER = 'static/uploads' # Put your images here
IMG_SIZE = 224

# 1. Load your trained model
model = load_model(MODEL_PATH)

def analyze_batch(folder_path):
    images = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
    total_leaves = len(images)
    
    if total_leaves == 0:
        print("No images found!")
        return

    healthy_count = 0
    diseased_count = 0

    print(f"Analyzing {total_leaves} images...\n")

    for img_name in images:
        path = os.path.join(folder_path, img_name)
        
        # Preprocess image
        img = image.load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict (Assuming 0 = Diseased, 1 = Healthy based on your binary setup)
        prediction = model.predict(img_array, verbose=0)[0][0]
        
        if prediction > 0.5:
            healthy_count += 1
            print(f"{img_name}: HEALTHY ({prediction*100:.1f}%)")
        else:
            diseased_count += 1
            print(f"{img_name}: DISEASED ({(1-prediction)*100:.1f}%)")

    # 3. Calculate Ratios
    health_ratio = (healthy_count / total_leaves) * 100
    
    print("\n--- FINAL REPORT ---")
    print(f"Total Leaves Scanned: {total_leaves}")
    print(f"Healthy: {healthy_count} | Diseased: {diseased_count}")
    print(f"Overall Plantation Health Score: {health_ratio:.2f}%")

analyze_batch(UPLOAD_FOLDER)