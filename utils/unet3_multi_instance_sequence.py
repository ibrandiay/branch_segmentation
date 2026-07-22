"""
Copyright (c) Maf Agrobotics , Inc. all rights reserved.

one instance unet3 model for multi weights in inference
@author: Ibra Ndiaye
@date: 08/12/2023
"""

import torch
import numpy as np
from PIL import Image
from unet import Unet3Plus, BasicDataset
from torch.nn import functional as F
from unet.config.param import threshold_branch, threshold_leaf, threshold_apple
import cv2
from unet.utils.imgs_sampling import rescale_size, MaskConflict
from cucim import skimage as sk
import cupy as cp
from numba import njit


class Unet3MultiInstanceInferSequential:
	"""
	one instance unet3 model for multi weights in inference
	"""
	
	def __init__(self, model_path_branch, model_path_leaf, model_path_apple, img_path):
		super(Unet3MultiInstanceInferSequential, self).__init__()
		self.model_path_branch = model_path_branch
		self.model_path_leaf = model_path_leaf
		self.image_size = 720
		self.n_classes = 2
		self.branch_weights = Unet3Plus(in_channels=3, n_classes=self.n_classes)
		self.branch_weights.load_state_dict(torch.load(model_path_branch, map_location='cpu'), strict=False)
		self.leaf_weights = Unet3Plus(in_channels=3, n_classes=self.n_classes)
		self.leaf_weights.load_state_dict(torch.load(model_path_leaf, map_location='cpu'), strict=False)
		self.apple_weights = Unet3Plus(in_channels=3, n_classes=self.n_classes)
		self.apple_weights.load_state_dict(torch.load(model_path_apple, map_location='cpu'), strict=False)
		self.img_path = img_path
		self.branch_mask = None
		self.leaf_mask = None
		self.apple_mask = None
		self.background_mask = torch.zeros(self.image_size, self.image_size).float().cuda()
	
	@torch.no_grad()
	def infer(self):
		img = Image.open(self.img_path)
		img = rescale_size(img)
		img = torch.from_numpy(BasicDataset.preprocess(None, img, scale=1, is_mask=False))
		img = img.unsqueeze(0).cuda().float()
		outputs = []
		for model in [self.branch_weights, self.leaf_weights, self.apple_weights]:
			output = model.cuda()(img)
			model.cpu()
			output = F.softmax(output, dim=1).squeeze(0)
			output = F.interpolate(output.unsqueeze(0), (self.image_size, self.image_size), mode='bilinear', align_corners=True)
			outputs.append(output[:, 1, ...])
		return tuple(outputs)
	
	def unify_mask(self, img=None):
		masks = torch.stack([self.background_mask, self.apple_mask, self.leaf_mask, self.branch_mask], dim=0)
		return MaskConflict(img=img, mask=masks.unsqueeze(0)).fix

	def __call__(self, *args, **kwargs):
		self.branch_mask, self.leaf_mask, self.apple_mask = self.infer()
		print("background_mask", self.background_mask.shape)
		print("apple_mask", self.apple_mask.shape)
		print("leaf_mask", self.leaf_mask.shape)
		print("branch_mask", self.branch_mask.shape)
		self.branch_mask = torch.where(self.branch_mask > threshold_branch, 1., 0.).squeeze(0)
		self.leaf_mask = torch.where(self.leaf_mask > threshold_leaf, 1., 0.).squeeze(0)
		self.apple_mask = torch.where(self.apple_mask > threshold_apple, 1., 0.).squeeze(0)
		img = cv2.imread(self.img_path)
		img = cv2.resize(img, (self.image_size, self.image_size))
		render = img.copy()
		img = img.transpose((2, 0, 1))
		img = torch.from_numpy(img).float().unsqueeze(0).cuda()
		mask1, mask2, mask3 = self.unify_mask(img)
		mask_rgb = torch.zeros(1, 3, self.image_size, self.image_size).float().cuda()
		mask1, mask3 = mask1.unsqueeze(0), mask3.unsqueeze(0)
		mask1, mask3 = mask1.repeat(3, 1, 1).unsqueeze(0), mask3.repeat(3, 1, 1).unsqueeze(0)
		mask_rgb[:, 0, ...] = self.apple_mask
		mask_rgb[:, 1, ...] = self.leaf_mask
		mask_rgb[:, 2, ...] = self.branch_mask
		mask_rgb[mask1 >= 1] = torch.zeros(1).float().cuda()
		mask_rgb[mask3 < 1] = torch.zeros(1).float().cuda()
		masks = mask_rgb*255
		mask_cv2 = masks.squeeze(0).cpu().numpy().transpose((1, 2, 0)).astype(np.uint8)[..., ::-1]
		mask_cv2 = cv2.addWeighted(render, 0.5, mask_cv2, 0.5, 0)
		all_img = np.vstack([render, mask_cv2])
		cv2.imshow('mask_rgb', all_img)
		cv2.waitKey(0)