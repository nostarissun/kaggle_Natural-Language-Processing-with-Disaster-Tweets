# import pandas as pd


# df = pd.read_csv('train.csv') 

# print(df.info())                     
# print(df['target'].value_counts())
from safetensors.torch import save_file
import torch
import os

ckpt = torch.load("./twitter-roberta-large-2022-154m/pytorch_model.bin", map_location="cpu")
save_file(ckpt, "./twitter-roberta-large-2022-154m/model.safetensors")
print("转换完成，model.safetensors 已生成")