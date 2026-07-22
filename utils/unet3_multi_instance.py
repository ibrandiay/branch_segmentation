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
import cv2
import asyncio
from torch.nn import functional as F
import torch.multiprocessing as mp


class Unet3MultiInstanceInfer:
	"""
	one instance unet3 model for multi weights in inference
	"""
	
	def __init__(self, model_path, device):
		super(Unet3MultiInstanceInfer, self).__init__()
		self.device = device
		self.model_path = model_path
		self.image_size = 416
		self.branch_weights = Unet3Plus(in_channels=3, n_classes=2)
		self.leaf_weights = Unet3Plus(in_channels=3, n_classes=2)
		self.read_model()
		self.branch_weights.to(device=self.device)
		self.leaf_weights.to(device=self.device)
	
	def read_model(self):
		self.branch_weights.load_state_dict(torch.load('weights/unet3_b41.pt', map_location=self.device),
		                                    strict=False)
		self.leaf_weights.load_state_dict(torch.load('weights/unet3_f11.pt', map_location=self.device),
		                                  strict=False)
	async def infer(self, x):
		loop = asyncio.get_event_loop()
		self.imgs = x
		out_branch = loop.run_in_executor(None, self.exec_infer, 'branch')
		out_leaf = loop.run_in_executor(None, self.exec_infer, 'leaf')
		await asyncio.gather(out_branch, out_leaf)
		return out_branch, out_leaf
	
	def prepross_image(self, image):
		assert image is not None, "Image is None, please check your image"
		if not isinstance(image, Image.Image):
			image = Image.fromarray(image)
		img = image.resize((self.image_size, self.image_size), Image.BILINEAR)
		img = BasicDataset.preprocess(None, img, None, is_mask=False)
	
	@torch.no_grad()
	def exec_infer(self, action=None):
		img = torch.from_numpy(BasicDataset.preprocess(None,
		                                               self.imgs, scale=1, is_mask=False))
		img = img.unsqueeze(0)
		img = img.to(device=self.device, dtype=torch.float32)
		assert action is not None, "Action is None, please check your action"
		if action == 'branch':
			output = self.branch_weights(img)
		elif action == 'leaf':
			output = self.leaf_weights(img)
		else:
			output = self.apple_weights(img)
		output = F.sigmoid(output).squeeze(0)
		output = F.interpolate(output.unsqueeze(0), (self.image_size, self.image_size),
		                       mode='bilinear', align_corners=True)
		return output


class Unet3MultiInstanceInferMultiprocess:
	"""
	one instance unet3 model for multi weights in inference
	"""
	
	def __init__(self, model_path_branch, model_path_leaf, model_path_apple, img_path):
		super(Unet3MultiInstanceInferMultiprocess, self).__init__()
		unet3 = Unet3Plus(in_channels=3, n_classes=2)
		self.model_path_branch = model_path_branch
		self.model_path_leaf = model_path_leaf
		self.model_path_apple = model_path_apple
		self.image_size = 720
		self.branch_weights = unet3
		self.leaf_weights = unet3
		self.apple_weights = unet3
		self.branch_weights.load_state_dict(torch.load(model_path_branch, map_location='cpu'), strict=False)
		self.leaf_weights.load_state_dict(torch.load(model_path_leaf, map_location='cpu'), strict=False)
		self.apple_weights.load_state_dict(torch.load(model_path_apple, map_location='cpu'), strict=False)
		self.img_path = img_path
	
	@torch.no_grad()
	def infer(self):
		img = Image.open(self.img_path)
		img = torch.from_numpy(BasicDataset.preprocess(None, img, scale=1, is_mask=False))
		img = img.unsqueeze(0)
		img = img.cuda().float().share_memory_()
		mp.set_start_method('spawn')
		queue = mp.Queue()
		processes = []
		targets = ['branch', 'leaf', 'apple']
		for target in targets:
			process = mp.Process(target=self.exec_infer, args=(queue, target, img), daemon=True)
			process.start()
			processes.append(process)
		
		for process in processes:
			process.join()
			val = queue.get()
			val = F.softmax(val, dim=1).squeeze(0)
			val = F.interpolate(val.unsqueeze(0), (self.image_size, self.image_size),
			                    mode='bilinear', align_corners=True)
			val = val.squeeze().cpu().detach().numpy()
			val = (val > 0.5).astype(np.uint8)[1] * 255
			del process
			yield val

	
	def __call__(self, *args, **kwargs):
		all_mask1, all_mask2, all_mask3 = [self.infer() for _ in range(3)]
		img = cv2.imread(self.img_path)
		img = cv2.resize(img, (self.image_size, self.image_size))
		img_rgb = np.zeros((self.image_size, self.image_size, 3))
		img_rgb[..., 0] = np.where(next(all_mask1) > 0, 255, 0)
		img_rgb[..., 1] = np.where(next(all_mask2) > 0, 255, 0)
		img_rgb[..., 2] = np.where(next(all_mask3) > 0, 255, 0)
		img_rgb = img_rgb.astype(np.uint8)
		img_rgb = cv2.addWeighted(img, 0.5, img_rgb, 0.5, 0)
		
		# show the image
		cv2.imshow('image', img)
		cv2.imshow('render', img_rgb)
		cv2.waitKey(0)
	
	def exec_infer(self, queue, option=None, img=None):
		if option == 'branch': queue.put(self.branch_weights.cuda()(img))
		if option == 'leaf': queue.put(self.leaf_weights(img.cpu()))
		if option == 'apple': queue.put(self.apple_weights.cuda()(img))
		return
