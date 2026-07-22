"""
Copyright (c) MAF AGROBOTICS, Inc. and its affiliates. All Rights Reserved

Validation phase after training the unet model

@author: Ibra Ndiaye
@date: 15/12/2023
"""

from PIL import Image
import numpy as np
from tqdm import tqdm
import torch
import cv2
from torch.nn.functional import one_hot
import os
from unet import unet3_dice_loss, loss_entropy, dice_loss, iou_loss, BasicDataset, Unet3Plus


class Unet3PlusValidation:
	"""
	validation principle:
	1. load the model
	2. load the dataset( sam dataset to train)
	3. load the dataloader
	4. compute the loss
	5. compute the metrics
	6. all images who have prediction score < threshold will be removed from dataset and relabel or
	          change of a nether image
	7. all images who have prediction score > 0.99 will be removed from dataset because the model
	     will learn anything from those images
	8. save the new dataset
	9. auto label new images and merge them with the original dataset
	10. new train the model with the new dataset
	"""
	
	def __init__(self, model_path, image_path, mask_path):
		self.model = Unet3Plus(in_channels=3, n_classes=2)
		self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
		self.model.load_state_dict(torch.load(model_path, map_location=self.device), strict=False)
		# dataset = BasicDataset(image_path, mask_path, 1)
		# self.dataloader = DataLoader(dataset,
		#                              batch_size=1,
		#                              num_workers=1)
		self.model.eval().cuda()
		self.img = os.listdir(image_path)
		self.img = [os.path.join(image_path, i) for i in self.img]
	
	def eval(self):
		for i, data in tqdm(enumerate(self.img), total=len(self.img)):
			image = Image.open(data)
			render = np.array(image.convert('RGB'), dtype=np.uint8)
			image = np.array(image, dtype=np.float32).transpose((2, 0, 1))/255
			image = torch.as_tensor(image).unsqueeze(0).contiguous().float().cuda()
			y = Image.open(self.img[i].replace("bon_imgs", "bon_mask")).convert('L')
			y = torch.as_tensor(np.array(y, dtype=np.float32)).unsqueeze(0).contiguous().long()
			y[y == 255] = 1
			y[y != 1] = 0
			y = one_hot(y, 2).squeeze(1).permute(0, 3, 1, 2).long().cuda()
			print(y.shape)
			print(image.shape)
			pred = self.model(image)
			pred = torch.softmax(pred, dim=1)
			loss = unet3_dice_loss(pred, y) + loss_entropy(pred, y.float()) + iou_loss(pred, y)
			print('loss ', loss.cpu().detach().numpy())
			if loss.cpu().detach().numpy() > 0.85:
				print("loss > 0.55")
				full_pred = torch.argmax(pred, dim=1)
				full_pred = full_pred.cpu().detach().numpy()
				full_pred = full_pred.squeeze()
				full_pred = full_pred.astype('uint8')
				full_pred = (full_pred == 1)
				full_pred = full_pred.astype('uint8')
				path_to_save = ""
				name_img = path_to_save + os.path.basename(data) + ".png"
				name_mask = path_to_save + os.path.basename(data) + ".jpg"
				cv2.imwrite(name_img, render[..., ::-1])
				cv2.imwrite(name_mask, full_pred*255)

