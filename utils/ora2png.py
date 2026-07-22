"""
This program allow to genarate mask starting from ora file
Use Pqt5 to create a GUI to select the ora file and save the mask

Author: Ibra Ndiaye
Date: 24/05/2023
"""
import sys

import cv2
import numpy as np
import os
import glob
import argparse
from tqdm import tqdm
import uuid
from unet import (data_augmentation,
                  crop_image,
                  mask_normalize,
                  check_path,
                  extrait_mask_from_ora_file,
                  convert_mask_to_binary)


class MaskGenerator:
	def __init__(self, path, mask, batch, augmentation, resize, size, output):
		self.path = path
		self.mask = mask
		self.batch = batch
		self.augmentation = augmentation
		self.resize = resize
		self.size = int(size)
		self.output = output
		self.maskGenerator(self.path, self.mask, self.batch, self.augmentation, self.resize, self.size, self.output)
	
	@staticmethod
	@check_path
	def maskGenerator(path, mask, batch, augmentation, resize, size, output):
		"""
		Generate mask from ora file
		"""
		masks = glob.glob(mask + "/*.ora")
		# save the mask in the output folder
		if not os.path.exists(output):
			os.makedirs(output)
		for maskL in tqdm(masks):
			# read the mask
			img0, mask0 = extrait_mask_from_ora_file(maskL)
			if img0 is None: continue
			img0 = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
			mask0 = mask_normalize(mask0)
			mask0 = convert_mask_to_binary(mask0)
			mask1, mask2 = mask0.copy(), mask0.copy()
			img1, img2 = img0.copy(), img0.copy()
			#data augmentation
			if augmentation:
				img1, mask1 = data_augmentation(img1, mask1)
				img2, mask2 = data_augmentation(img2, mask2)
			# #resize image and mask
			img0 = cv2.resize(img0, (size, size))
			mask0 = cv2.resize(mask0, (size, size))
			img1 = cv2.resize(img1, (size, size))
			mask1 = cv2.resize(mask1, (size, size))
			img2 = cv2.resize(img2, (size, size))
			mask2 = cv2.resize(mask2, (size, size))
			#
			# save the mask0 , mask1 and mask2, img0, img1, img2
			name0 = maskL.split("/")[-1].split(".")[0] + ".png"
			name1 = str(uuid.uuid4()) + ".png"
			name2 = str(uuid.uuid4()) + ".png"
			cv2.imwrite(output + "/" + "masks/" + name0, mask0)
			cv2.imwrite(output + "/" + "images/" + name0, img0)
			cv2.imwrite(output + "/" + "masks/" + name1, mask1)
			cv2.imwrite(output + "/" + "images/" + name1, img1)
			cv2.imwrite(output + "/" + "masks/" + name2, mask2)
			cv2.imwrite(output + "/" + "images/" + name2, img2)
			tqdm.write("Mask generated")
			# decoupe image and mask in batch
			
			img0, mask0 = crop_image(img0, mask0)
			img1, mask1 = crop_image(img1, mask1)
			img2, mask2 = crop_image(img2, mask2)

			# img0 have 16 images and mask0 have 16 masks, we save them with a unique name for each image and mask
			name0 = [str(uuid.uuid4()) + ".png" for i in range(len(img0))]
			name1 = [str(uuid.uuid4()) + ".png" for i in range(len(img1))]
			name2 = [str(uuid.uuid4()) + ".png" for i in range(len(img2))]
			for i in range(len(img0)):
				cv2.imwrite(output + "/" + "mask2/" + name0[i], mask0[i])
				cv2.imwrite(output + "/" + "img_crop/" + name0[i], img0[i])
			for i in range(len(img1)):
				cv2.imwrite(output + "/" + "mask2/" + name1[i], mask1[i])
				cv2.imwrite(output + "/" + "img_crop/" + name1[i], img1[i])
			for i in range(len(img2)):
				cv2.imwrite(output + "/" + "mask2/" + name2[i], mask2[i])
				cv2.imwrite(output + "/" + "img_crop/" + name2[i], img2[i])
			tqdm.write("Mask crop and image crop generated")
				
			
if __name__ == "__main__":
	parser = argparse.ArgumentParser(description='Mask Generator from file krita/ora to mask png to\
										train semantic segmentation multi-class model like Unet, Segnet, etc.')
	parser.add_argument('--path', type=str, default='/mnt/labellisation/segmentation/images_ora/', help='path to the images folder')
	parser.add_argument('--mask', type=str, default='/mnt/labellisation/segmentation/images_ora/', help='path to the mask folder')
	parser.add_argument('--batch', type=int, default=1, help='batch size')
	parser.add_argument('--augmentation', type=bool, default=True, help='data augmentation')
	parser.add_argument('--resize', type=bool, default=True, help='resize image and mask')
	parser.add_argument('--size', type=int, default=1024, help='size of image and mask')
	parser.add_argument('--output', type=str, default='/mnt/labellisation/segmentation', help='path to the output folder')
	
	args = parser.parse_args()
	MaskGenerator(args.path, args.mask, args.batch, args.augmentation, args.resize, args.size, args.output)
	print("ALL DONE !!!")
