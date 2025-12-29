import numpy as np
import os

old_paths = np.load("food_image_paths.npy", allow_pickle=True)

new_paths = []
for p in old_paths:
    filename = os.path.basename(p)
    class_name = os.path.basename(os.path.dirname(p))
    new_path = os.path.join("food_data", "train", class_name, filename)
    new_paths.append(new_path)

np.save("food_image_paths.npy", np.array(new_paths))

print("✅ Paths fixed successfully")
