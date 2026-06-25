from data.deepglobe import DeepGlobeDataset
from pathlib import Path

# This is to ensure it runs on differnet file systems
# Must have the immidiate next folder after root as Path just attaches to,
# the root diretory folder on which execution is done
train_dir = Path("data") / "DeepGlobe_Road" / "train"
test_dir = Path("data") / "DeepGlobe_Road" / "test"

dataset = DeepGlobeDataset(train_dir)

# Python provides these __len__ and __getitem__ part of so called magic methods/ dunder methods
print(f"total samples: {len(dataset)}")  # Python converts this to dataset.__len__()
image, mask = dataset[0]  # Similarly this converts to dataset.__getitem__(0)
print(image.shape)
print(mask.shape)
