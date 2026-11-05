from transformers import SegformerForSemanticSegmentation

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import torch.nn.functional as F

from itertools import islice
from datasets import DeepGlobeDataset
from pathlib import Path
from metrics import calculation_metric

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_dir = Path("data") / "DeepGlobe_Road" / "train"
test_dir = Path("data") / "DeepGlobe_Road" / "test"

dataset = DeepGlobeDataset(train_dir)

batch_size = 4

train_loader = DataLoader(
    dataset = dataset,
    batch_size = batch_size,
    shuffle = True
)


result = []
losses = []
IoU = []
Dice = []
Precision = []

road_weights = [18,19,20,21]


epochs  = 1

for road_weight in road_weights:

  model = SegformerForSemanticSegmentation.from_pretrained(  # Else ur trianign over a trained model thats
          "nvidia/segformer-b0-finetuned-ade-512-512",       # not same as training a fresh model on that road_weight
          num_labels = 2,
          ignore_mismatched_sizes = True
      ).to(device)

  weight = torch.tensor([1.0, road_weight]).to(device)
  criterion = nn.CrossEntropyLoss(weight = weight)
  optimizer = AdamW( model.parameters(),lr = 1e-4)

  print(f"Training in weight: {weight}")

  model.train()

  print(f"Entering training with road_weight: {road_weight}")
  for epoch in range(epochs):

    i = 1 # Just a counter of no of batches

    for images, masks in islice(train_loader, 25):  # stops after 25th batch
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

      if i % 5 == 0:
        print(f"At Batch no.{i}: {loss.item():.4f}")

      i += 1

  model.eval()

  with torch.no_grad():

    images, masks = next(iter(train_loader))
    images = images.to(device)
    masks = masks.to(device)

    outputs = model(pixel_values = images)
    logits = F.interpolate(
        outputs.logits,
        size = masks.shape[-2:],
        mode = "bilinear",
        align_corners = False
    )
    prediction = torch.argmax(logits, dim = 1)  # Because if we use outputs.logits its 256x256 we need 1024 to compare to others
    metric = calculation_metric(prediction, masks)

    result.append({
      "road_weight" : road_weight,
      "IoU" : metric["IoU"],
      "Dice": metric["Dice"],
      "Precision" : metric["Precision"],
      "Recall" : metric["Recall"]
    })
  print(f"Final loss at weight {road_weight} : {loss.item():.4f}")