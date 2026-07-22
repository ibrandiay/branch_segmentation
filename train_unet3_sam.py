"""
Auto supervised learning unet3
Supervision is done with sam

@author: ibra
"""
import torch.nn as nn
from tqdm import tqdm
from unet import Unet3Plus
import os
from unet.unet3plus.msssim_loss import *
import argparse
import numpy as np
from PIL import Image
from unet.utils.data_loading import BasicDataset
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry


def unet3_dice_loss(img: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
	"""
	:return: the dice loss for adding to the  small segmentation loss
	"""
	assert img.shape == target.shape, "img and target must have the same shape"
	assert smooth > 0, "smooth must be greater than 0"
	img = img.contiguous().view(-1)
	target = target.contiguous().view(-1)
	intersection = (img * target).sum()
	dice = (2. * intersection + smooth) / (img.sum() + target.sum() + smooth)
	return (1 - dice).to(torch.float32)


class AllLoss(torch.nn.Module):
	def __init__(self, los1=None, los2=None, los3=None):
		super(AllLoss, self).__init__()
		self.los1 = los1
		self.los2 = los2
		self.los3 = los3
	
	def forward(self, pred, target):
		return self.los1(pred, target).to('cuda') + self.los2.to('cuda')  # + self.los3.to('cuda')


def train_unet3(dir_imgs,
                epochs,
                lr,
                dir_checkpoint) -> None:
	"""
	Trains the Unet3 model.

	:param dir_imgs: The directory of the images.
	:param epochs: The number of epochs to train the model.
	:param lr: The learning rate to use.
	:param dir_checkpoint: The directory of the checkpoints.
	:return: None
	"""
	assert os.path.exists(dir_imgs), "Path {} not found !!!".format(dir_imgs)
	assert os.path.exists(dir_checkpoint), "Path {} not found !!!".format(dir_checkpoint)
	print("Training Unet3")
	model = Unet3Plus(in_channels=3, n_classes=500)
	# 2048 is sam hard coded for classes number
	# https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/build_sam.py
	model.train()
	criterion = nn.CrossEntropyLoss().to('cuda')
	sam = sam_model_registry["vit_h"](checkpoint="/mnt/labellisation/weights/sam_vit_h_4b8939.pt").to('cuda:0')
	
	data = os.listdir(dir_imgs)
	data_num = len(data)
	all_sam_masks = []
	optimizer = torch.optim.Adam(model.parameters(), lr=lr)
	mask_generator = SamAutomaticMaskGenerator(sam)
	for epoch in range(epochs):
		for i in tqdm(range(data_num)):
			print(f"Epoch {epoch + 1}/{epochs}")
			file = data[i]
			if file.endswith(".png"):
				imgs = Image.open(os.path.join(dir_imgs, file))
				print("image path", os.path.join(dir_imgs, file))
				imgs = imgs.convert("RGB").resize((720, 720))
				imgs_copy = imgs.copy()
				masks = mask_generator.generate(np.array(imgs))
				for i in tqdm(range(len(masks))):
					mask = masks[i]['segmentation']
					mask = torch.Tensor(mask)
					all_sam_masks.append(mask)
				g_true_masks = torch.stack(all_sam_masks, dim=0)
				rest = 500 - len(g_true_masks)
				if rest > 0:
					g_true_masks = torch.cat((g_true_masks, torch.zeros(rest, 720, 720)), dim=0)
				else:
					g_true_masks = g_true_masks[:500]
				
				g_true_masks = g_true_masks.unsqueeze(0)
				print("gt", g_true_masks.shape)
				img_unet = torch.from_numpy(BasicDataset.preprocess(None, imgs_copy, 1, is_mask=False))
				img_unet = img_unet.unsqueeze(0)
				img = img_unet.to(device='cuda:0', dtype=torch.float32)
				del img_unet
				model.to('cuda:0')
				unet_prob = model(img)
				losses = []
				print('shap', unet_prob[0].shape)
				for i in range(5):
					loss = criterion(unet_prob[i], g_true_masks.to('cuda:0')) + \
					       unet3_dice_loss(unet_prob[i], g_true_masks.to('cuda:0'))
					print(loss)
					losses.append(loss)
				loss = sum(losses)
				optimizer.zero_grad()
				loss.backward()
				optimizer.step()
		torch.save(model.state_dict(), dir_checkpoint + f"unet3_sam_{epoch}.pt")
		print(f"Model saved to {dir_checkpoint}")


def ArgPasser() -> argparse.Namespace:
	"""
	Parses the arguments passed to the script.
	:return: argparse.Namespace
	"""
	parser = argparse.ArgumentParser(description="Train the Unet3_Sam")
	parser.add_argument("--dir_img", type=str,
	                    default="/mnt/labellisation/test/imgs_/",
	                    help="The directory of the images.")
	parser.add_argument("--epochs", type=int, default=1000, help="Number of epochs to train the model.")
	parser.add_argument("--lr", type=float, default=0.0001, help="The learning rate to use.")
	parser.add_argument("--device", type=str, default="cuda", help="The device to use.")
	parser.add_argument("--dir_checkpoint", type=str, default='/mnt/d/ibra/checkpoints3/',
	                    help="The directory of the checkpoints.")
	return parser.parse_args()


if __name__ == "__main__":
	unet_passer = ArgPasser()
	assert os.path.exists(unet_passer.dir_img), "Path {} not found !!!".format(unet_passer.dir_img)
	epochs = unet_passer.epochs
	lr = unet_passer.lr
	img = unet_passer.dir_img
	dir_checkpoint = unet_passer.dir_checkpoint
	train_unet3(dir_imgs=img, epochs=epochs, lr=lr, dir_checkpoint=dir_checkpoint)
	print("Done training Unet3+. !!!")
