import numpy as np
import pandas as pd

# Path to your saved logits file
path = r"E:\LLM FYP\Exp-CLIP-main\final_RAF_Format\llm_t5base_full\logits.npy"

# Load the .npy file
logits = np.load(path, allow_pickle=True)

# See its shape
print("Shape:", logits.shape)   # e.g., (N_images, 7)

# Convert to DataFrame for readability
df = pd.DataFrame(logits, columns=["Anger", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"])

# Show first few rows
print(df.head())

# (Optional) Save as CSV for easy viewing
df.to_csv(path.replace(".npy", ".csv"), index=False)
print("✅ Saved readable version:", path.replace(".npy", ".csv"))
    