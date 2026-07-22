"""
This script is used to label the images in the dataset.
The input is the image file, and the output is a mask file in png format.
The mask file is saved in the other folder.
we use SAM to generate the mask, and use our unet model to classify the class ok each pixel.
all class is : 0:background, 1:apple, 2:leave, 3: branch


@Author: Ibra Ndiaye
@Date: 2023-05-28
"""
import torch.nn.functional as F
import numpy as np
import mmcv
import cv2
from unet import UNet
import pycocotools.mask as maskUtils
from unet import BasicDataset
from unet import iou_contour, label_image
from PIL import Image
import os
import torch
from yolo import Yolo7
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import torch.multiprocessing as mp
import torch.distributed as dist
from tqdm import tqdm

os.environ['MASTER_ADDR'] = 'localhost'
os.environ['MASTER_PORT'] = '12355'
imsize = (640, 640)
netyolo, netunet = None, None


def init_unet_model() -> torch.nn.DataParallel:
	net_unet = UNet(n_channels=3, n_classes=4)
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	net_unet.to(device=device)
	PathUnet = '.pt'
	net_unet = torch.nn.DataParallel(net_unet, device_ids=[0])
	net_unet.load_state_dict(torch.load(PathUnet, map_location=device), strict=False)
	return net_unet


def init_yolo() -> Yolo7:
	PathYolo = '.pt'
	NetYolo = Yolo7(PathYolo)
	return NetYolo


def unet_sam(image=None, mask_generator=None) -> list:
	"""
	generate the mask from the image with sam and unet combined
	@param image:
	@param mask_generator:
	@return:
	"""
	global netyolo, netunet
	# read the image
	image = mmcv.imread(image)
	# resize the image
	image = mmcv.imresize(image, imsize)
	imageyolo = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
	imag_pilo = Image.fromarray(imageyolo.copy())
	# resize the image in 1024*1024
	imag_pilo = imag_pilo.resize((1024, 1024))
	img = torch.from_numpy(BasicDataset.preprocess(None, imag_pilo, 1, False))
	img = img.unsqueeze(0)
	img = img.to(device='cuda', dtype=torch.float32)
	with torch.no_grad():
		output = netunet.module(img).cpu()
		output = F.interpolate(output, imsize, mode='bilinear')
		maskunet = output.argmax(dim=1)
		maskunet = maskunet[0].long().squeeze().numpy()
	maskunet = np.resize(maskunet, imsize)
	detection = netyolo([imageyolo.copy()])[0]
	detection = detection.cpu().numpy()
	anns = {'annotations': mask_generator.generate(imageyolo)}
	bitmasks = []
	already_masked = np.zeros((imsize[0], imsize[1]), dtype=np.uint8)
	for ann in anns['annotations']:
		sam_mask = maskUtils.decode(ann['segmentation'])
		sam_mask = F.interpolate(torch.from_numpy(sam_mask).unsqueeze(0).unsqueeze(0).float(),
		                         size=(imsize[0], imsize[1]), mode='nearest').squeeze().numpy().astype(np.uint8)
		box = ann['bbox']
		pointsam = [box[0], box[1], box[0] + box[2], box[1] + box[3]]
		for i in detection:
			# comput Area of box
			x1, y1, x2, y2, conf, cls = i
			area = (x2 - x1) * (y2 - y1)
			areasam = (pointsam[2] - pointsam[0]) * (pointsam[3] - pointsam[1])
			epsilon = 0.6
			loss = abs(area - areasam) / areasam
			if iou_contour(pointsam, [x1, y1, x2, y2]) > 0.6 and loss < epsilon:
				bitmasks.append(sam_mask.reshape(imsize[0], imsize[1]))
				# sum with already_masked
				already_masked = np.sum([already_masked, sam_mask.reshape(imsize[0], imsize[1])], axis=0)
				break
		else:
			maskunet_new = maskunet.copy()
			# convert to 1D array
			maskunet_new = maskunet_new.flatten()
			sam_mask = sam_mask.flatten()
			if np.all(sam_mask == 0): continue
			maskunet_new[sam_mask == 0] = 0
			maskunet_new = maskunet_new[np.logical_and(maskunet_new != 0, maskunet_new != 1)]
			if maskunet_new.size == 0:
				if np.any(already_masked[sam_mask.reshape(imsize[0], imsize[1]) == 1] != 1): continue
				already_masked = np.sum([already_masked, sam_mask.reshape(imsize[0], imsize[1])], axis=0)
				bitmasks.append(sam_mask.reshape(imsize[0], imsize[1]))
				continue
			_, value_counts = np.unique(maskunet_new, return_counts=True)
			if value_counts.size == 0: continue
			top_index = np.argmax(value_counts)
			if np.any(already_masked[sam_mask.reshape(imsize[0], imsize[1]) == 1] != 0):
				# compte the number of pixel a 1 in the mask
				nb_pixel = np.sum(already_masked[sam_mask.reshape(imsize[0], imsize[1]) == 1])
				if nb_pixel > 0.4 * np.sum(sam_mask.reshape(imsize[0], imsize[1]) == 1): continue
			already_masked = np.sum([already_masked, sam_mask.reshape(imsize[0], imsize[1])], axis=0)
			is_leaf = _[top_index] if _[top_index] != 1 else 0
			# begin vote
			vtp = np.zeros(3)  # class 0:background, 1:apple, 2:leave, 3: branch
			if is_leaf == 2:
				areasam = (pointsam[2] - pointsam[0]) * (pointsam[3] - pointsam[1])
				crop = imageyolo[pointsam[1]:pointsam[3], pointsam[0]:pointsam[2]]
				hist = cv2.calcHist([crop], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
				hist = cv2.normalize(hist, hist).flatten()
				color = np.argmax(hist)
				if 0 <= color <= 900:
					vtp[0] += 20
				else:
					vtp[2] = 10
			elif is_leaf == 3:
				vtp[1] += 10
			elif is_leaf == 0:
				vtp[2] += 10
			if vtp[0] > vtp[1] and vtp[0] > vtp[2]:
				sam_mask[sam_mask == 1] = 2
				bitmasks.append(sam_mask.reshape(imsize[0], imsize[1]))
			elif vtp[1] > vtp[0] and vtp[1] > vtp[2]:
				sam_mask[sam_mask == 1] = 3
				bitmasks.append(sam_mask.reshape(imsize[0], imsize[1]))
			elif vtp[2] > vtp[0] and vtp[2] > vtp[1]:
				sam_mask[sam_mask == 1] = 2
				bitmasks.append(sam_mask.reshape(imsize[0], imsize[1]))
	del anns
	return bitmasks


def main(rank, args=(None, None)):
	global netyolo, netunet
	netyolo = init_yolo()
	netunet = init_unet_model()
	print('rank', rank)
	dist.init_process_group(backend="nccl", rank=rank, world_size=1, init_method=None)
	SAM_MODEL_PATH = 'weights/sam_vit_h_4b8939.pt'
	ImagePath = '/home/ibra/Documents/DATA/images/rep1/'
	FileForProcess0, FileForProcess1 = None, None
	if args > 1:
		files = os.listdir(ImagePath)
		files = [f for f in files if f.endswith('.jpg') or f.endswith('.png')]
		# remove file that are not image
		files = [f for f in files if f.endswith('.jpg') or f.endswith('.png')]
		FileForProcess0 = files[:len(files) // 2]
		FileForProcess1 = files[len(files) // 2:]
	else:
		FileForProcess0 = os.listdir(ImagePath)
		FileForProcess0 = [f for f in FileForProcess0 if f.endswith('.jpg') or f.endswith('.png')]
	sam = sam_model_registry["vit_h"](checkpoint=SAM_MODEL_PATH).to('cpu') # put 'cuda' if you have a gpu
	mask_generator = SamAutomaticMaskGenerator(
		model=sam,
		points_per_side=32,
		points_per_batch=64,
		pred_iou_thresh=0.45,
		stability_score_thresh=0.45,
		crop_n_layers=1,
		crop_n_points_downscale_factor=1,
		min_mask_region_area=100,
		output_mode="coco_rle")
	if rank == 0:
		# load the image
		for file in tqdm(FileForProcess0, desc='process 0'):
			mask = unet_sam(image=ImagePath + file, mask_generator=mask_generator)
			print('mask generated')
			final_mask = np.zeros((mask[0].shape[0], mask[0].shape[1]), dtype=np.uint8)
			for i in range(len(mask)):
				if np.any(mask[i]):
					final_mask[mask[i] == 1] = 1
					final_mask[mask[i] == 2] = 2
					final_mask[mask[i] == 3] = 3
					continue
				final_mask = np.sum([final_mask, mask[i]], axis=0)
			mask = final_mask.astype(np.uint8)
			mask_rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
			mask_rgb[mask == 1] = [255, 0, 0]
			mask_rgb[mask == 2] = [0, 255, 0]
			mask_rgb[mask == 3] = [0, 0, 255]
			img = cv2.imread(ImagePath + file)
			img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
			img = cv2.resize(img, (mask.shape[1], mask.shape[0]))
			krita_file = label_image(img, mask_rgb)
			PathToSave = '/home/ibra/Documents/DATA/images/mask/' + str(file)[:-4] + '.ora'
			krita_file.save(PathToSave)
			print('mask saved', PathToSave)
	elif rank == 1:
		# load the image
		for file in tqdm(FileForProcess1, desc='process 1'):
			mask = unet_sam(image=ImagePath + file, mask_generator=mask_generator)
			print('mask generated')
			final_mask = np.zeros((mask[0].shape[0], mask[0].shape[1]), dtype=np.uint8)
			for i in range(len(mask)):
				if np.any(mask[i]):
					final_mask[mask[i] == 1] = 1
					final_mask[mask[i] == 2] = 2
					final_mask[mask[i] == 3] = 3
					continue
				final_mask = np.sum([final_mask, mask[i]], axis=0)
			mask = final_mask.astype(np.uint8)
			mask_rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
			mask_rgb[mask == 1] = [255, 0, 0]
			mask_rgb[mask == 2] = [0, 255, 0]
			mask_rgb[mask == 3] = [0, 0, 255]
			img = cv2.imread(ImagePath + file)
			img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
			img = cv2.resize(img, (mask.shape[1], mask.shape[0]))
			krita_file = label_image(img, mask_rgb)
			PathToSave = 'masks/' + str(file[:-4]) + '.ora'
			krita_file.save(PathToSave)
			print('mask saved', PathToSave)


if __name__ == '__main__':
	# lunch the main function in a process, and wait for it to finish
	# process nbr is a number of gpu available or nbr of cpu core available
	# warning; each process will use 8 workers ie 8 cpu core or 8 kernel of gpu ( 8 workers per gpu)
	# args = (Nproc, )
	mp.spawn(main, args=(1,), nprocs=1, join=True)
