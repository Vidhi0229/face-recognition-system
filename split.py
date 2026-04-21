import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("dataset.csv")

df = df.groupby("label").filter(lambda x: len(x) > 2)

print("Remaining classes:", df["label"].nunique())

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["label"],
    random_state=42
)

train_df.to_csv("train.csv", index=False)
test_df.to_csv("test.csv", index=False)
print("Train images:", len(train_df))
print("Test images:", len(test_df))

print("Min images per class:", train_df["label"].value_counts().min())
