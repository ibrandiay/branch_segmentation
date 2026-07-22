"""
	ALL RIGHTS RESERVED, MAF AGROBOTICS, INC.

All the functions used to process the data[ krita, images, masks, ora, ]

@author: ibra Ndiaye
@date: 15/04/2024
"""
import os
import string
import random
import cv2
import numpy as np
from PIL import Image
import torch.nn.functional as F
import torch
import zipfile
import uuid as uuid
from tqdm import tqdm


def convert_boxe_to_contour(xyxy):
	"""
	convert box to contour
	"""
	contour = np.array([[xyxy[0], xyxy[1]], [xyxy[2], xyxy[1]], [xyxy[2], xyxy[3]], [xyxy[0], xyxy[3]]])
	return contour


def draw_sphere(image=None, detection=None):
	for xyxy in detection:
		# if xyxy is not vector of 4 element we skip it
		centre = (int((xyxy[0] + xyxy[2]) // 2), int((xyxy[1] + xyxy[3]) // 2))
		radius = max(abs(int(centre[0] - xyxy[0])), abs(int(centre[1] - xyxy[1])))
		# draw a ellipse horizontal
		cv2.ellipse(image, centre, (radius, radius // 2), 0, 0, 360, (0, 255, 0), 2)
		# draw a ellipse vertical
		cv2.ellipse(image, centre, (radius // 2, radius), 0, 0, 360, (225, 255, 0), 2)
		# compute theta and phi
		theta, phi = shere_rotation(centre, radius)
		try:
			# draw theta and phi with a line and angle orientation
			assert theta < 180 and phi < 180, 'theta and phi must be in radian'
			cv2.line(image, centre, (int(centre[0] + radius * np.cos(theta)), int(centre[1] + radius * np.sin(theta))),
			         (0, 0, 255), 2)
			cv2.line(image, centre, (int(centre[0] + radius * np.cos(phi)), int(centre[1] + radius * np.sin(phi))),
			         (0, 0, 255),
			         2)
		except AssertionError:
			pass
	
	return image


def shere_rotation(centre=None, raduis=None):
	"""
	compute theta and phi of a sphere
	"""
	theta = np.arccos(centre[1] / raduis)
	phi = np.arccos(centre[0] / (raduis * np.sin(theta)))
	# convert in radian
	theta = theta * 180 / np.pi
	phi = phi * 180 / np.pi
	return theta, phi


def draw_box(mask=None, color=None, detection=None):
	# draw a circle on the  binary mask
	for xyxy in detection:
		# if xyxy is not vector of 4 element we skip it
		centre = (int((xyxy[0] + xyxy[2]) // 2), int((xyxy[1] + xyxy[3]) // 2))
		radius = max(abs(int(centre[0] - xyxy[0])), abs(int(centre[1] - xyxy[1])))
		cv2.circle(mask, centre, radius, color, 2)
	return mask


def process_mask(mask=None, detection=None, apple_threshold=0.6, leaves_threshold=0.3, branche_threshod=0.4,
                 logger=False):
	"""
	process mask white 3 classes : apple, leaves, branche and background
	"""
	# apple mask pretreatment
	
	if mask is None:
		logger.error("mask is None")
		return None
	mask = mask.cpu().numpy()
	mask = np.array(mask, dtype=np.float32)
	# background mask
	background_mask = mask[0, :, :].squeeze()
	background_mask = cv2.GaussianBlur(background_mask, (5, 5), 0)
	# apple mask
	apple_mask = mask[1, :, :].squeeze()
	apple_mask = np.where(apple_mask > apple_threshold, 1, 0)
	apple_mask = (apple_mask * 255.0).astype(np.uint8)
	# dilatation + erosion + fermeture et enlever les petits trous dans les pommes
	kernel = np.ones((5, 5), np.uint8)
	apple_mask = cv2.dilate(apple_mask, kernel, iterations=1)
	apple_mask = cv2.erode(apple_mask, kernel, iterations=1)
	apple_mask = cv2.morphologyEx(apple_mask, cv2.MORPH_CLOSE, kernel)
	# find contours and remove small
	apple_mask = draw_box(mask=apple_mask, color=0, detection=detection)
	contours, hierarchy = cv2.findContours(apple_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
	cnt_normal = []
	for cnt in contours:
		if cv2.contourArea(cnt) < 70:  # 70 is the threshold
			# remove small contours
			cv2.drawContours(apple_mask, [cnt], 0, 0, -1)
		# on regarde une intersection entre le contour et une boxe
		for xyxy in detection:
			# convertir xyxy en contour
			cnt_box = np.array(
				[[xyxy[0] + 15, xyxy[1] + 15], [xyxy[2] - 15, xyxy[1] + 15], [xyxy[2] - 15, xyxy[3] - 15],
				 [xyxy[0] + 15, xyxy[3] - 15]])
			for i in range(len(cnt_box)):
				if cv2.pointPolygonTest(cnt, tuple(cnt_box[i]),
				                        measureDist=False) > -1:  # 1 is inside, 0 is on the edge, -1 is outside
					# add to cnt_normal
					cnt_normal += [cnt]
	# remove wrong contours
	contours, cnt_normal = np.array(contours), np.array(cnt_normal)
	cv2.drawContours(apple_mask, [cnt for cnt in contours if cnt not in cnt_normal], 0, 0, -1)
	
	# feuil mask
	leaves_mask = mask[2, :, :].squeeze()
	leaves_mask = np.where(leaves_mask > leaves_threshold, 1, 0)
	leaves_mask = (leaves_mask * 255.0).astype(np.uint8)
	# dilatation + erosion + fermeture et enlever les petits trous dans les pommes
	kernel = np.ones((5, 5), np.uint8)
	leaves_mask = cv2.dilate(leaves_mask, kernel, iterations=1)
	leaves_mask = cv2.erode(leaves_mask, kernel, iterations=2)
	leaves_mask = cv2.morphologyEx(leaves_mask, cv2.MORPH_CLOSE, kernel)
	contours, hierarchy = cv2.findContours(leaves_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
	for cnt in contours:
		if cv2.contourArea(cnt) < 70:
			# remove small contours
			cv2.drawContours(leaves_mask, [cnt], 0, 0, -1)
	# branch mask
	branch_mask = mask[3, :, :].squeeze()
	branch_mask = np.where(branch_mask > branche_threshod, 1, 0)
	branch_mask = (branch_mask * 255.0).astype(np.uint8)
	# dilatation + erosion + fermeture et enlever les petits trous dans les pommes
	kernel = np.ones((5, 3), np.uint8)
	branch_mask = cv2.dilate(branch_mask, kernel, iterations=1)
	branch_mask = cv2.erode(branch_mask, kernel, iterations=1)
	branch_mask = cv2.morphologyEx(branch_mask, cv2.MORPH_CLOSE, kernel)
	contours, hierarchy = cv2.findContours(branch_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
	for cnt in contours:
		if cv2.contourArea(cnt) < 100:
			# remove small contours
			cv2.drawContours(branch_mask, [cnt], 0, 0, -1)
		if cv2.contourArea(cnt) > 70:
			# joindre les branches qui sont séparées par une distance inferieur a 70 pixels
			epsilon = 0.02 * cv2.arcLength(cnt, True)
			approx = cv2.approxPolyDP(cnt, epsilon, True)
			cv2.drawContours(branch_mask, [approx], 0, 255, -1)
	return apple_mask, leaves_mask, branch_mask


def concatanate_image(list_image, rows, columns):
	"""
	concatanarte many image into one image according to a fixed number of rows and columns
	input: list of image
	output: concatanated image according to a fixed number of rows and columns
	"""
	height = list_image[0].shape[0]
	width = list_image[0].shape[1]
	Concatanated_image = np.zeros((height * rows, width * columns, 3), np.uint8)
	for i in range(rows):
		for j in range(columns):
			if i * columns + j < len(list_image):
				Concatanated_image[i * height:(i + 1) * height, j * width:(j + 1) * width] = list_image[i * columns + j]
				print(i * columns + j)
	return Concatanated_image


def generate_mask_from_concatenate_image():
	"""
	Cut an image into several small image of size 500*500
	"""
	img = cv2.imread('concatanated_image1.png')
	all_image = os.listdir('./images')
	all_image.sort()
	# all_image = all_image[100:150]
	height = 500
	width = 500
	for i in range(88):
		for j in range(10):
			new_image = img[i * height:(i + 1) * height, j * width:(j + 1) * width]  # = list_image[i * columns + j]
			print(i * 10 + j)
			if not os.path.exists('./mask0/'):
				os.makedirs('./mask0/')
			cv2.imwrite('./mask0/' + all_image[i * 10 + j] if i * 10 + j < 878 else 'rien.jpg', new_image)


def convert_png_to_jpg(image_path, mask_path):
	"""
	convert jpg to png
	"""
	for image in os.listdir(image_path):
		if image.endswith('.jpg'):
			img = cv2.imread(os.path.join(image_path, image))
			cv2.imwrite(os.path.join(image_path, image.replace('.jpg', '.png')), img)
			os.remove(os.path.join(image_path, image))
			print('image convertie', image)
	for mask in os.listdir(mask_path):
		if mask.endswith('.jpg'):
			img = cv2.imread(os.path.join(mask_path, mask))
			cv2.imwrite(os.path.join(mask_path, mask.replace('.jpg', '.png')), img)
			os.remove(os.path.join(mask_path, mask))
			print('masque convertie', mask)


def remove_image_without_mask(image_path, mask_path):
	"""
	remove image without mask
	"""
	
	for image in os.listdir(image_path):
		if image not in os.listdir(mask_path):
			os.remove(os.path.join(image_path, image))
			print('image supprimer', image)


def resize_image_mask(img, mask):
	"""
	resize images and mask to 1024*1024
	"""
	img = cv2.resize(img, (320, 1024))
	mask = cv2.resize(mask, (1024, 1024))
	return img, mask


def mask_normalize(img):
	"""
	normalize the mask from rgb to black and white with 0 and 255
	"""
	img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
	for i in range(img.shape[0]):
		for j in range(img.shape[1]):
			if img[i, j, 0] > 220 and img[i, j, 1] > 220 and img[i, j, 2] > 220:  # noir
				img[i, j, 0] = 0
				img[i, j, 1] = 0
				img[i, j, 2] = 0
			elif img[i, j, 0] > 200 and img[i, j, 1] < 120 and img[i, j, 2] < 120:  # rouge
				img[i, j, 0] = 255
				img[i, j, 1] = 0
				img[i, j, 2] = 0
			elif img[i, j, 0] < 90 and img[i, j, 1] > 200 and img[i, j, 2] < 90:  # vert
				img[i, j, 0] = 0
				img[i, j, 1] = 255
				img[i, j, 2] = 0
			elif img[i, j, 0] < 50 and img[i, j, 1] < 50 and img[i, j, 2] > 240:  # bleu
				img[i, j, 0] = 0
				img[i, j, 1] = 0
				img[i, j, 2] = 255
			else:
				img[i, j, 0] = 0
				img[i, j, 1] = 0
				img[i, j, 2] = 0
	return img


def filtre_mask(img):
	"""
		filter the mask with gaussian filter 3*3
	"""
	img = cv2.GaussianBlur(img, (3, 3), 0)
	return img


def crop_image(img, mask):
	"""
		crop image and mask to 256*256
	"""
	img0 = []
	mask0 = []
	for i in range(0, 1024, 256):
		for j in range(0, 1024, 256):
			img_crop = img[i:i + 256, j:j + 256]
			mask_crop = mask[i:i + 256, j:j + 256]
			img0.append(img_crop)
			mask0.append(mask_crop)
	return img0, mask0


def label_image(image=None, mask=None):
	"""
	label image to Krita
	"""
	try:
		assert image is not None, "empty image"
		assert mask is not None, "empty mask"
	except AssertionError as e:
		print(e)
		return None
	img = np.uint8(image / np.max(image) * 255)
	img = Image.fromarray(img)
	mask = np.uint8(mask / np.max(mask) * 255)
	mask = Image.fromarray(mask)
	img = img.convert('RGBA')
	mask = mask.convert('RGBA')
	mask_transparent = Image.new('RGBA', mask.size, (0, 0, 0, 0))
	for x in range(mask.size[0]):
		for y in range(mask.size[1]):
			if mask.getpixel((x, y)) != (0, 0, 0, 255):
				mask_transparent.putpixel((x, y), mask.getpixel((x, y)))
	
	if mask_transparent.size != img.size:
		img = img.resize(mask.size)
	Krita_file = Project.new(*img.size)
	Krita_file.add_layer(img, 'image')
	Krita_file.add_layer(mask_transparent, 'mask')
	return Krita_file


def convert_mask_to_binary(img):
	"""
	convert mask to binary image with a 4 class segmentation ( 0, 1, 2, 3)
	"""
	img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
	img_gray = np.zeros((img.shape[0], img.shape[1]), np.uint8)
	black_mask = np.logical_and(np.logical_and(img[:, :, 0] < 10, img[:, :, 1] < 10), img[:, :, 2] < 10)
	red_mask = np.logical_and(np.logical_and(img[:, :, 0] < 30, img[:, :, 1] < 30), img[:, :, 2] > 180)
	green_mask = np.logical_and(np.logical_and(img[:, :, 0] < 30, img[:, :, 1] > 180), img[:, :, 2] < 30)
	blue_mask = np.logical_and(np.logical_and(img[:, :, 0] > 180, img[:, :, 1] < 30), img[:, :, 2] < 30)
	strong_red_mask = img[:, :, 0] > 100
	strong_green_mask = img[:, :, 1] > 100
	strong_blue_mask = img[:, :, 2] > 100
	color_mask = np.logical_or(np.logical_or(red_mask, green_mask), blue_mask)
	not_black_mask = np.logical_not(black_mask)
	color_and_not_black_mask = np.logical_and(color_mask, not_black_mask)
	other_color_mask = np.logical_not(color_and_not_black_mask)
	not_color_and_not_black_mask = np.logical_not(other_color_mask)
	img_gray[color_and_not_black_mask & strong_red_mask] = 1
	img_gray[color_and_not_black_mask & strong_green_mask] = 2
	img_gray[color_and_not_black_mask & strong_blue_mask] = 3
	img_gray[not_color_and_not_black_mask & strong_red_mask] = 1
	img_gray[not_color_and_not_black_mask & strong_green_mask] = 2
	img_gray[not_color_and_not_black_mask & strong_blue_mask] = 3
	return img_gray


def segmentation(net=None, image=None) -> np.ndarray:
	"""
	Test the model on a single image and show the result
	"""
	from unet.utils.data_loading import BasicDataset
	image = Image.fromarray(image)
	net.eval()
	img = torch.from_numpy(BasicDataset.preprocess(None, image, 0.5, is_mask=False))
	img = img.unsqueeze(0)
	img = img.to(device='cuda', dtype=torch.float32)
	with torch.no_grad():
		output = net.module(img).cpu()
		output = F.interpolate(output, (image.size[1], image.size[0]), mode='bilinear')
		mask = output.argmax(dim=1)
		mask = mask[0].long().squeeze().numpy()
	mask_rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
	mask_rgb[mask == 0] = [0, 0, 0]
	mask_rgb[mask == 1] = [255, 0, 0]
	mask_rgb[mask == 2] = [0, 255, 0]
	mask_rgb[mask == 3] = [0, 0, 255]
	return mask_rgb


def rename_all_images(path):
	import uuid
	assert os.path.exists(path), "path does not exist"
	files = os.listdir(path)
	for file in files:
		if file.endswith(".ora"):
			new_name = str(uuid.uuid4()) + ".ora"
			os.rename(os.path.join(path, file), os.path.join(path, new_name))
		else:
			# os.remove(os.path.join(path, file))
			print("not open raster")
	print("All images renamed")


def remove_duplicate_images(path1, path2):
	"""
	remove doublon images in a folder and keep the first one
	"""
	import os
	files1 = os.listdir(path1)
	files2 = os.listdir(path2)
	for file1 in files1:
		for file2 in files2:
			if file1[:-4] == file2[:-4]:
				os.remove(path2 + file2)
				print('remove', file2)
	# if file1 == file2:
	# 	os.remove(path2 + file2)
	# 	print('remove', file2)
	print('All Done !!')


def move_to_folder():
	"""
	move file to another folder( now we just copy them,
	if you want to move them just uncomment the shutil.move() and comment shutil.copy())
	"""
	FilePath = ''
	import os
	# copier les 1/3 des images dans un autre dossier et les 2/3 dans un autre
	files = os.listdir(FilePath)
	import shutil
	all = len(files)
	for file in files:
		if file[-4:] == '.png':
			if all % 8 == 0:
				try:
					shutil.copy(FilePath + file, '')
					shutil.copy(FilePath + file[:-4] + '.txt', '')
				except FileNotFoundError as e:
					print(e)
					continue
			else:
				try:
					shutil.copy(FilePath + file, '')
					shutil.copy(FilePath + file[:-4] + '.txt', '')
				except FileNotFoundError as e:
					print(e)
					continue
			print(file)
		all -= 1
	print('All Done !!')


def check_path(func):
	def wrapper(*args, **kwargs):
		if not os.path.exists(args[0]):
			raise ValueError("Path {} not found !!!".format(args[0]))
		return func(*args, **kwargs)
	
	return wrapper


@check_path
def extrait_mask_from_ora_file(path=None):
	zip = zipfile.ZipFile(path)
	try:
		img = Image.open(zip.open('data/layer0.png'))
		mask = Image.open(zip.open('data/layer1.png'))
	except Exception:
		print("error in zip file")
		return None, None
	mask_np = np.array(mask)
	mask_np[mask_np[:, :, 3] == 0] = [0, 0, 0, 0]
	mask = Image.fromarray(mask_np)
	mask = mask.convert("RGB")
	# read xml config file in ora file
	import xml.etree.ElementTree as ET
	tree = ET.parse(zip.open('stack.xml'))
	root = tree.getroot()
	# Trouver le layer correspondant au masque
	mask_layer = root.find(".//layer[@name='mask']")
	# Lire les variables x et y
	x = int(mask_layer.get('x'))
	y = int(mask_layer.get('y'))
	if x or y:
		f = open('list.txt', 'w')
		f.write(path)
		f.close()
		return None, None
	mask = np.array(mask)
	img = np.array(img)
	return img, mask


def mask_blur():
	"""
	Read image and extract blur pixel.
	Returns: save image
	"""
	root = '/home/ibra/Documents/DATA/segmentation/masks_25_04/masks/'
	save = '/home/ibra/Documents/DATA/segmentation/masks_25_04/mask2/'
	all_files = os.listdir(root)
	
	for img0 in all_files:
		if img0.endswith('.png'):
			img_path = os.path.join(root, img0)
			save_path = os.path.join(save, img0)
			img = cv2.imread(img_path)
			
			if img is None:
				print(f"Failed to load image {img0}")
				continue
			
			mask = np.zeros(img.shape[:2], dtype=np.uint8)
			condition = (img[..., 0] >= 90) & (img[..., 1] < 50) & (img[..., 2] < 50)
			mask[condition] = 255
			
			cv2.imwrite(save_path, mask)
			
			# Resize mask to match image shape, unnecessary if the mask is already the correct size
			mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
			mask = np.expand_dims(mask, axis=2)
			mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)  # Add channel dimension
			
			combined_img = np.concatenate((img, mask), axis=1)
			
			while True:
				cv2.imshow('mask', combined_img)
				if cv2.waitKey(1) & 0xFF == ord('q'):
					break
			
			print('Success to save', img0)
	
	cv2.destroyAllWindows()
	print('All Done')


def extract_blur(mask_path, save_path):
	"""
	Extract blur pixel
	"""
	all_files = os.listdir(mask_path)
	
	for img0 in all_files:
		if img0.endswith('.png'):
			img_path = os.path.join(mask_path, img0)
			img = cv2.imread(img_path)
			
			if img is None:
				print(f"Failed to load image {img0}")
				continue
			mask = np.zeros(img.shape[:2], dtype=np.uint8)
			condition = (img[..., 0] >= 90) & (img[..., 1] < 20) & (img[..., 2] < 20)
			mask[condition] = 255
			cv2.imwrite(save_path + img0, mask)
			print('Success to save', img0)


def augment_data(image_dir, mask_dir, save_image_dir, save_mask_dir, num_augmentations=2):
	"""
	Apply data augmentations multiple times and save the augmented images and masks with unique names.

	Args:
	- image_dir (str): Directory containing the original images.
	- mask_dir (str): Directory containing the corresponding masks.
	- save_image_dir (str): Directory to save augmented images.
	- save_mask_dir (str): Directory to save augmented masks.
	- augmentations (albumentations.Compose): Composed augmentations to apply.
	- num_augmentations (int): Number of times to apply augmentations to each image/mask pair.
	"""
	augmentations = Compose([
		HorizontalFlip(p=0.5),
		VerticalFlip(p=0.5),
		RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
		HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
		RandomGamma(gamma_limit=(80, 120), p=0.5)
	])
	images = os.listdir(image_dir)
	masks = os.listdir(mask_dir)
	
	# Ensure the directory exists or create it
	os.makedirs(save_image_dir, exist_ok=True)
	os.makedirs(save_mask_dir, exist_ok=True)
	
	for img_name, mask_name in zip(images, masks):
		img_path = os.path.join(image_dir, img_name)
		mask_path = os.path.join(mask_dir, mask_name)
		
		img = cv2.imread(img_path)
		mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
		
		if img is None or mask is None:
			continue
		
		for i in range(num_augmentations):
			augmented = augmentations(image=img, mask=mask)
			augmented_img = augmented['image']
			augmented_mask = augmented['mask']
			
			# Generate new filenames for each augmented instance
			new_img_name = f"{os.path.splitext(img_name)[0]}_aug{i}{os.path.splitext(img_name)[1]}"
			new_mask_name = f"{os.path.splitext(mask_name)[0]}_aug{i}{os.path.splitext(mask_name)[1]}"
			
			cv2.imwrite(os.path.join(save_image_dir, new_img_name), augmented_img)
			cv2.imwrite(os.path.join(save_mask_dir, new_mask_name), augmented_mask)


def rename_image_and_mask(image_path, mask_path):
	"""
	rename image and mask
	"""
	for image in os.listdir(image_path):
		if image.endswith('.png'):
			new_name = str(uuid.uuid4()) + '.png'
			os.rename(os.path.join(image_path, image), os.path.join(image_path, new_name))
			os.rename(os.path.join(mask_path, image), os.path.join(mask_path, new_name))
			print('Renamed', image)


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


def cut_image_mask(img, mask):
	"""
		découpe en 256*256
	"""
	for i in range(0, 1024, 256):
		for j in range(0, 1024, 256):
			img_crop = img[i:i + 256, j:j + 256]
			mask_crop = mask[i:i + 256, j:j + 256]
			nom_img = 'img_' + str(np.random.randint(1000000000)) \
			          + str(random.choice(string.ascii_letters)) + '.png'
			if not os.path.exists('img_aug_crop'):
				os.makedirs('img_aug_crop')
			if not os.path.exists('mask_aug_crop'):
				os.makedirs('mask_aug_crop')
			# convert mask in gray
			# mask_crop = cv2.cvtColor(mask_crop, cv2.COLOR_BGR2GRAY)
			cv2.imwrite('img_aug_crop/' + nom_img, img_crop)
			cv2.imwrite('mask_aug_crop/' + nom_img, mask_crop)
			print('image et masque sauvegarder', nom_img)


def cut_image_mask_pil(img, mask, path_save_img, path_save_mask):
	"""
		découpe en 256*256
	Args:
		img: PIL.Image
		mask: PIL.Image
		path_save_img:
		path_save_mask:

	Returns:

	"""
	for i in range(0, 1024, 256):
		for j in range(0, 1024, 256):
			img_crop: Image = img.crop((i, j, i + 256, j + 256))
			mask_crop: Image = mask.crop((i, j, i + 256, j + 256))
			img_crop = img_crop.resize((320, 320))
			mask_crop = mask_crop.resize((320, 320))
			# img_crop = Image.fromarray(img[i:i + 256, j:j + 256]).resize((320, 320))
			# mask_crop = Image.fromarray(mask[i:i + 256, j:j + 256]).resize((320, 320))
			nom_img = 'img_' + str(np.random.randint(1000000000)) + str(random.choice(string.ascii_letters)) + '.png'
			# if not os.path.exists('img_aug_crop'):
			# 	os.makedirs('img_aug_crop')
			# if not os.path.exists('mask_aug_crop'):
			# 	os.makedirs('mask_aug_crop')
			img_crop.save(os.path.join(path_save_img, nom_img))
			mask_crop.save(os.path.join(path_save_mask, nom_img))
			print('image et masque sauvegarder', nom_img)


def remove_black(path_image, path_mask):
	all_img = os.listdir(path_mask)
	
	for i in tqdm(range(len(all_img))):
		if not all_img[i].endswith('.png'):
			print('not png', all_img[i])
			os.remove(path_image + all_img[i])
			os.remove(path_mask + all_img[i])
			continue
		img = Image.open(path_mask + all_img[i]).convert('L')  #.resize((320, 320))
		if np.sum(img) <= 200000:
			print('black', all_img[i])
			os.remove(path_image + all_img[i])
			os.remove(path_mask + all_img[i])
			continue
		print('Success to save', all_img[i])


#img.save(path_image + all_img[i])


def gray2binary(path_mask):
	all_img = os.listdir(path_mask)
	for i in tqdm(range(len(all_img))):
		if not all_img[i].endswith('.png'):
			print('not png', all_img[i])
			continue
		img = Image.open(path_mask + all_img[i]).convert('L').resize((320, 320))
		img = img.point(lambda x: 0 if x < 1 else 255, 'L')
		img.save(path_mask + all_img[i])
		print('Success to save', all_img[i])


def rename_mask(path):
	"""
	A function that renames all '.png' files in the specified path by removing the 'mask' keyword from their filenames.

	Parameters:
	path (str): The path to the directory containing the files to be renamed.

	Returns:
	None
	"""
	all_img = os.listdir(path)
	for filename in tqdm(all_img):
		if not filename.endswith('.png'):
			print('not png', filename)
			continue
		old_file = os.path.join(path, filename)
		new_file = os.path.join(path, filename.replace('mask', ''))
		os.rename(old_file, new_file)
		print('Success to save', filename + ' to ' + new_file)


def remove_missing_mask(path_img=None, path_mask=None):
	"""
	Remove missing mask
	Args:
		path_img:
		path_mask:

	Returns:

	"""
	all = os.listdir(path_mask)
	for i in tqdm(range(len(all))):
		if not all[i].endswith('.png'):
			print('not png', all[i])
			continue
		if not os.path.exists(path_img + all[i]):
			os.remove(path_mask + all[i])
			print('mask supprimer', all[i])


if __name__ == '__main__':
	path_mask = '/home/ibra/Documents/DATA/segmentation/datasets/apple/final/masks/'
	path_image = '/home/ibra/Documents/DATA/segmentation/datasets/apple/final/images/'
	path_to_save_image = '/home/ibra/Documents/DATA/segmentation/datasets/apple/img_crop/'
	path_to_save_mask = '/home/ibra/Documents/DATA/segmentation/datasets/apple/masks_crop/'
	# all = os.listdir(path_mask)
	# for i in tqdm(range(len(all))):
	# 	if not all[i].endswith('.png'):
	# 		print('not png', all[i])
	# 		continue
	# 	img = Image.open(path_image + all[i]).convert('RGB').resize((1024, 1024))
	# 	mask = Image.open(path_mask + all[i]).convert('L').resize((1024, 1024))
	# 	cut_image_mask_pil(img, mask, path_to_save_image, path_to_save_mask)
	augment_data(path_image, path_mask, path_image, path_mask)
	gray2binary(path_mask)
