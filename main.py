from datasets.deepglobe import DeepGlobeDataset
from transformers import SegformerForSemanticSegmentation
import torch
from torch import nn
from torch.optim import AdamW
from torchvision import transforms
from torch.utils.data import DataLoader
import torch.nn.functional as F

from pathlib import Path  # for file handling (optional but more efficient)
import matplotlib.pyplot as plt
import cv2
from itertools import islice



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# This is to ensure it runs on differnet file systems
# Must have the immidiate next folder after root as Path just attaches to,
# the root diretory folder on which execution is done
train_dir = Path("data") / "DeepGlobe_Road" / "train"
test_dir = Path("data") / "DeepGlobe_Road" / "test"

dataset = DeepGlobeDataset(train_dir)

batch_size = 4

train_loader = DataLoader(
    dataset = dataset,
    batch_size = batch_size,
    shuffle = True
)

# # Python provides these __len__ and __getitem__ part of so called magic methods/ dunder methods
# print(f"total samples: {len(dataset)}")  # Python converts this to dataset.__len__()
# image, mask = dataset[0]  # Similarly this converts to dataset.__getitem__(0)



batch_size = 2

train_loader = DataLoader(
    dataset = dataset,
    batch_size = batch_size,
    shuffle = True
)


model = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512",
    num_labels = 2,
    ignore_mismatched_sizes = True
    ).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = AdamW(
    model.parameters(),
    lr = 1e-4
)

model.train()

epoch  = 1

for images, masks in (train_loader, 25):  # stops after 25th batch
  images = images.to(device)
  masks = masks.to(device)

  optimizer.zero_grad()

  outputs = model(pixel_values = images)

  logits = F.interpolate(  # Resizing cause segFormer gives 256x256 default while our truth stands at
      outputs.logits,
      size = masks.shape[-2:],
      mode = "bilinear",
      align_corners = False  # Else keeps the corners fixed at their values which might change output during resizing
  )

  loss = criterion(logits, masks.long())  # Here masks needs to convert to long cause resizing gives long and masks is in tensor
  loss.backward()
  optimizer.step()

  if epoch % 10 == 0:
    print(f"Loss: {loss.item():.4f}")

  epoch += 1

print(f"Loss: {loss.item():.4f}")

model.eval()

with torch.no_grad():

  images, masks = next(iter(train_loader))
  images = images.to(device)
  
  outputs = model(pixel_values = images)
  logits = F.interpolate(
      outputs.logits,
      size = masks.shape[-2:],
      mode = "bilinear",
      align_corners = False
  )
  prediction = torch.argmax(logits, dim = 1)  # Because if we use outputs.logits its 256x256 we need 1024 to compare to others

  plt.figure(figsize = (8, 4))

plt.subplot(1, 3, 1)
plt.imshow(images[0].permute(1,2,0).cpu())
plt.title("Satellite")

plt.subplot(1,3,2)
plt.imshow(masks[0], cmap = 'grey')
plt.title("Mask")

plt.subplot(1,3,3)
plt.imshow(prediction[0].cpu(), cmap = 'grey')
plt.title("Prediction")

plt.show()