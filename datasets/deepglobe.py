from pathlib import Path  # for file handling (optional but more efficient)
import cv2
from torch.utils.data import Dataset
import torch
from torchvision import transforms

class DeepGlobeDataset(Dataset):

    """A Loader that loads the image "paths" into the RAM to be worked upon, its a general base
       class and hence doesnt contain divisions for train or test.
       It does not load iamge until <name>[idx] is run, this is called LAZY LOADING
       
       It ensures it does not overload ur RAM with images not yet required else 6k images
       will fill ur RAM and slow the system."""
    
    def __init__(self, data_dir : str):

        self.transform = transforms.ToTensor()
        self.data_dir = Path(data_dir)   # Main Data directory (folder)
        self.image_files = sorted(self.data_dir.glob("*_sat.*"))  # Contains the images

    def __len__(self):  # Defines the Length i.e. total no of images in that folder
        return len(self.image_files)
    
    def __getitem__(self, idx : int):  # To get the sat, mask pair for a given index (idx)  
        image_path = self.image_files[idx]        
        # The parent returns the folder, name returns fie name.
        mask_path = image_path.parent / image_path.name.replace("_sat.jpg", "_mask.png")

        image = cv2.imread(str(image_path))
        # Since default is RGB so it wastes memory for the mask which is in grayscale
        image = self.transform(image)  # Converting the defualt nparray datatype to Tensor
        
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask = self.transform(mask).squeeze(0)
        # the shape is 1,1024,1024 which messes backprop henc squeeze(0) to remove
        # squeeze() removes all places with dim = 1

        return image, mask