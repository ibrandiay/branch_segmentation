import numpy as np
import cv2
import os
from tqdm import tqdm
from PIL import Image


def rgb_or_gray(image):
	if len(image.shape) == 3:
		print('rgb')
		return True
	else:
		return False


def read_image(path):
	image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
	return image


def convert_to_gray(image):
	gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
	return gray



def convert_to_rgb(image):
	rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
	return rgb


def save_gray_image(image, path):
	pil_img = Image.fromarray(image)
	pil_img.convert('L')
	# normalize the image to binary( 0, 255)
	pil_img = pil_img.point(lambda x: 0 if x < 128 else 255, 'L')
	pil_img.save(path)
# assert len(image.shape) == 2, 'not a gray image'
# #img = cv2.resize(image, (320, 320))
# cv2.imwrite(path, img, )


if __name__ == '__main__':
	path = '/home/ibra/Documents/DATA/segmentation/validation/apple/bon_mask/'
	path_to_save = '/home/ibra/Documents/DATA/segmentation/validation/apple/bon_mask/'
	all_mask = os.listdir(path)
	print(len(all_mask))
	for i in tqdm(range(len(all_mask))):
		# test endwith
		if not all_mask[i].endswith('.png'):
			print('not png', all_mask[i])
			os.remove(path + all_mask[i])
			continue
		img = read_image(path + all_mask[i])
		if rgb_or_gray(img):
			#gray = convert_to_gray(img)
			save_gray_image(img, path_to_save + all_mask[i])
			print(all_mask[i])
		else:
			print(" already gray")
			save_gray_image(img, path_to_save + all_mask[i])