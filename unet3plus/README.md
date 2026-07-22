# Presentation of U-Net 3+ for apple, branch, and leaf detection

The U-Net 3+, a considerable improvement over the classic U-Net, provides several advantages 
in detecting images of apples, branches, and leaves:

- **Fewer parameters**: U-Net 3+ is devised to be lighter in terms of parameters compared 
to the classic U-Net version. This reduction in parameters results in more efficient
and more manageable models.
  
- **Increased Precision**: Due to its innovative architecture, U-Net 3+ offers a greater 
level of precision in detection tasks. This implies more accurate identification 
of apples, branches, and leaves in your images.
  
- **Speed**: Despite the increased complexity, U-Net 3+ is designed for faster training 
than the classic version of U-Net. This efficiency is evident in terms of the time required
for model training and speed of prediction.

# U-Net 3+ Architecture

An implementation of the full-scale connected UNET3+ architecture as described by
Huang et al. in 2020.

# Comparation with UNET

| Features | U-Net | U-Net 3+ |
|----------|-------|---------|
| Architecture | Based on the encoder-decoder for semantic segmentation. Contains a contracting path (encoder) and a symmetric expanding path (decoder). | Modifies U-Net architecture to add multi-level encoder-decoder connections in addition to U-shaped connections. |
| Encoder-Decoder Connections | A single level - each layer in the encoder is connected to the corresponding layer in the decoder via a scale connection. | Multi-level - each layer in the encoder is connected to all the layers in the decoder bridging features at different scales. |
| Usage | U-Net is quite general and can be used for a wide variety of segmentation tasks as long as there are plenty of training data. | Optimized for detailed and precise semantic segmentation, especially when dealing with medical images where there may be diverse levels of objects to segment. |
| Complexity | Less complex and faster to train than U-Net 3+ due to its less elaborate architecture. | More complex and potentially slower to train than U-Net because of its multi-level connections. |


#### TODO : add muti head attention layer

- **Adding multi-head attention layers**: We plan to enhance our U-Net 3+ by incorporating 
multi-head attention layers. 
These layers will allow our model to focus on specific and complex sections of the images 
(particularly complex apples, branches, and leaves), thereby improving the precision and 
efficiency of our model.
# Usage with PyTorch
```python
import torch
from unet import UNet_3Plus
from torchvision.functional import F

net = UNet_3Plus(in_channels=3, out_channels=4)
net.to(device)
net.eval()

img = torch.from_numpy(BasicDataset.preprocess(None, full_img, scale_factor, is_mask=False))
img = img.unsqueeze(0)
img = img.to(device=device, dtype=torch.float32)
output = net(img)
probs = F.softmax(output, dim=1)[0]
full_mask = probs.cpu()).squeeze() # can keep mask in gpu if you want
# full_mass is the same mask with simple unet version
```
# Usage with Pickvision
please refer to the Pickvision documentation to use unet3plus with tesorrt modèles 
# Weights
- **Download the weights to unet3plus pytorch model :** : /mnt/robotique outdoor/genration2/weights/unet3.pt

- **Generate weights to Pickvision model from pytorch model**

