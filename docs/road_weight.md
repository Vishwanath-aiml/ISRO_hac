# Road Weight Tuning

The model initially learns to predict almost every pixel as background because background dominates the image. This minimizes the loss but results in poor road extraction.

To address this class imbalance, the road class in `CrossEntropyLoss` was assigned a higher weight.

### Iteration 1

Road weights tested:

```python
[5, 10, 20, 50, 70, 100]
```

Observation:
- Low weights did not sufficiently emphasize road pixels.
- Very high weights caused the model to over-predict roads.
- Weight **20** achieved the best overall IoU.

### Iteration 2

A finer search was performed around the best value:

```python
[18, 19, 20, 21]
```

Observation:
- Weight **20** consistently produced the best balance between Precision, Recall, Dice, and IoU among the tested values.

### Final Decision

The road class weight was fixed to:

```python
weight = torch.tensor([1.0, 20.0])
```

Reason:
Weight **20** provided the best trade-off between detecting road pixels and avoiding excessive false positives, giving the highest IoU in the conducted experiments.