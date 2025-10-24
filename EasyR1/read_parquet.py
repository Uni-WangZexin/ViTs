import os
from PIL import Image
import pandas as pd
from io import BytesIO

folder_path = "./data/IMAGE/ts_0a1a6907.png"

# image = Image.open(os.path.join(folder_path), "r")

import matplotlib.pyplot as plt


df = pd.read_parquet("./data/rl-zscore.parquet")
print(df.iloc[0])
image_bytes = df.iloc[0]["images"][0]["bytes"]
# print(img_bytes)
image = Image.open(BytesIO(image_bytes))
# image.show()
# image.show()