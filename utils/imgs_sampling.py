"""
Copyright (c) MAF AGROBOTICS, Inc. and its affiliates. All Rights Reserved

Sampling images for inference

@author: Ibra Ndiaye
@date: 19/12/2022
"""
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms
import torch.nn.functional as F


def sample_images(img: Image or np.ndarray or torch.Tensor) -> torch.Tensor:
	"""
		Sample images for inference
		
		first form: img will be sampled from input = [1, 3, w, h] ==> [B, 3, 320, 320] where B = batch size
		second form: img will be sampled from input = [1, 3, w, h] ==> [B, 3, 720, 720] where B = batch size
		
	
		@param img: The input image to be sampled
		@return: The sampled image
	"""
	assert img is not None, "Image is None"
	if isinstance(img, Image.Image): img = transforms.ToTensor()(img)
	if isinstance(img, np.ndarray): img = torch.from_numpy(img)
	img.float().cuda()
	if len(img.shape) == 3: img = img.unsqueeze(0)
	assert len(img.shape) == 4, "Image must be a 4D tensor"
	
	img = transforms.Resize(size=(960, 960),
	                        interpolation=transforms.InterpolationMode.BILINEAR)(img)
	f = form(img.shape[2:])
	# assert f is not None, "Image must be a 4D tensor"
	''' output = [B, 3, 320, 320] '''
	# compute b:
	# print( "shape de img", img.shape)
	img = img.view(-1, 3, 320, 320)
	return img


def form(size=None):
	"""
	form1: w>720 and h>720
	form2: w<720 and h<720
	form3: w<720 and h>720
	form4: w>720 and h<720
	@param size:
	@return: int
	"""
	if size[0] > 720 and size[1] > 720: return 1
	if size[0] < 720 and size[1] < 720: return 2
	if size[0] < 720 < size[1]: return 3
	if size[0] > 720 > size[1]: return 4
	return


def rescale_size(img: Image.Image or np.ndarray) -> Image.Image:
	"""			self.input_queue.put(image)

	:param img: the image to be rescaled
	:return: the rescaled image
	"""
	data_type: type = type(img)
	print("type de img", data_type)
	if isinstance(img, np.ndarray): img = Image.fromarray(img)
	assert isinstance(img, Image.Image), "Image must be a PIL Image"
	w, h = img.size
	best_value = [960, 720, 512, 480, 320]
	if w < 320 or h < 320:
		ratio = min(320 / w, 320 / h)
		w = int(w * ratio)
		h = int(h * ratio)
		''' find the best walue  for w, and h '''
		for i in range(len(best_value)):
			if w < best_value[i] and h < best_value[i]:
				w = best_value[i]
				h = best_value[i]
				break
		else:
			w = 320
		return img.resize((w, w), Image.BILINEAR)
	''' w, or h must be multiple of 32 '''
	ratio = min(960 / w, 960 / h)
	w = int(w * ratio)
	h = int(h * ratio)
	'''find the best walue  for w, and h '''
	for i in range(len(best_value)):
		if w < best_value[i] and h < best_value[i]:
			w = best_value[i]
			h = best_value[i]
			
			break
	else:
		h = 720
	return img.resize((h, h), Image.BILINEAR)


def rescale_output(img, image_size):
	assert img is not None, "output is None, please check your output model format"
	return F.interpolate(img.unsqueeze(0), (image_size, image_size),
	                     mode='bilinear', align_corners=True)


class MaskConflict:
	"""
	To fix the conflict between different mask values in the same image:
	apple, leaf, branch
	"""
	
	def __init__(self, mask=None):
		assert mask is not None, "mask is None"
		assert mask.dim() == 4, "mask must be 4D with shape [batch_size, channels, height, width]"
		assert mask.shape[1] == 3, "mask must have 3 channels: apple, leaf, branch"
		self.mask = mask.cuda()
	
	@property
	def fix(self):
		conflicts: torch.Tensor = torch.sum(self.mask, dim=1) > 1
		conflicts = conflicts.unsqueeze(1).expand_as(self.mask)
		self.mask[conflicts] = 0
		
		return self.mask, conflicts
