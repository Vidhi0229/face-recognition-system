import os
import pandas as pd

dataset_path = "Face Data/Face Dataset"
data = []

for person_id in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person_id)
    
    if not os.path.isdir(person_path):
        continue

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        
        if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            data.append([img_path, person_id])

df = pd.DataFrame(data, columns=["image_path", "label"])

df.to_csv("dataset.csv", index=False)

print("CSV created successfully!")