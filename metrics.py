import torch
import torch.nn as nn

def calculation_metric(prediction, masks):

  batch = masks.shape[0]

  iou_list = []
  dice_list = []
  precision_list = []
  recall_list = []

  for i in range(batch):

    pred = prediction[i]
    target = masks[i]

    tp = ((pred == 1) & (target == 1)).sum().float()
    fp = ((pred == 1) & (target == 0)).sum().float()
    fn = ((pred == 0) & (target == 1)).sum().float()

    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    iou = tp / (tp + fp + fn + 1e-6)
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-6)

    precision_list.append(precision)
    recall_list.append(recall)
    iou_list.append(iou)
    dice_list.append(dice)

  return {
      "IoU" : torch.stack(iou_list).mean().item(),  # since list is [tensor(..), tensor(..), ..] torhc.stack converts to
      "Dice": torch.stack(dice_list).mean().item(),  #torch.tensor(.., .. ,...) and then item fetches the integer part
      "Precision" : torch.stack(precision_list).mean().item(),
      "Recall" : torch.stack(recall_list).mean().item()
  }


class DiceLoss(nn.Module):
  def __init__(self, smooth = 1e-6):
    super().__init__()
    self.smooth = smooth

  def forward(self, logits, target):
  
    probs = torch.softmax(logits, dim=1)[:, 1]   # Probability of road class
    target = target.float()

    intersection = (probs * target).sum(dim=(1,2))
    union = probs.sum(dim=(1,2)) + target.sum(dim=(1,2))

    dice = (2 * intersection + self.smooth) / (union + self.smooth)

    return 1 - dice.mean()