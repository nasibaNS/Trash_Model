from http.client import HTTPException
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
import io
import torch
from torchvision import transforms
import  torch.nn as nn
import streamlit as st


classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']




class CheckImage(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(32 * 16 * 16, 64),
        nn.ReLU(),
        nn.Linear(64, 128),
    )
  def forward(self, x):
    first_x = self.first(x)
    second_x = self.second(first_x)
    return second_x



transforms = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

check_image_app = FastAPI()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckImage()
model.load_state_dict(torch.load('model_trash.pth', map_location=device))
model.to(device)
model.eval()

st.title('TRASH')
st.text('Загрузите файл для расспознавания изображения')

file = st.file_uploader("Выбери файл", type=['svg', 'jpeg', 'jpg', 'png'])


if not file:
    st.warning('Загрузите файл')
else:
    st.image(file)
    if st.button('Распознать'):
        try:
            image_data = file.read()

            if not image_data:
                raise HTTPException(status_code=400, detail='Файл кошулган жок')


            img = Image.open(io.BytesIO(image_data)).convert("RGB")
            img_tensor = transforms(img).unsqueeze(0).to(device)


            with torch.no_grad():
                y_pred = model(img_tensor)
                pred_class = y_pred.argmax(dim=1).item()
                class_name = classes[pred_class]

                st.success(f"Answer: {class_name}")

        except Exception as e:
            st.warning(f'{e}')



