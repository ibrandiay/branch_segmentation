import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from unet.utils.data_loading import BasicDataset
from unet.unet3plus.model import Unet3Plus
import cv2


def predict_img(net,
                full_img,
                device,
                scale_factor=1,
                out_threshold=0.0):
	net.eval()

	img = torch.from_numpy(BasicDataset.preprocess(None,
	                                               full_img,
	                                               scale_factor,
	                                               is_mask=False))
	img = img.unsqueeze(0)
	img = img.to(device=device, dtype=torch.float32)
	net.to(device=device)
	with torch.no_grad():
		output = net(img)

		probs = F.softmax(output, dim=1).squeeze(0)
		tf = transforms.Compose([
			transforms.ToPILImage(),
			transforms.Resize((full_img.size[1], full_img.size[0])),
			transforms.ToTensor()
		])
		full_mask = tf(probs.cpu())
	return (full_mask > out_threshold).numpy()


def get_args():
	parser = argparse.ArgumentParser(description='Predict masks from input images')
	parser.add_argument('--model', '-m', default='weights/unet3_epoch23.pt', metavar='FILE',
	                    help='Specify the file in which the model is stored')
	parser.add_argument('--mask-threshold', '-t', type=float, default=0.5,
	                    help='Minimum probability value to consider a mask pixel white')
	parser.add_argument('--scale', '-s', type=float, default=1,
	                    help='Scale factor for the input images')
	parser.add_argument('--img', '-i', default='img/16.png', help='Filenames of input images')
	return parser.parse_args()


def mask_to_image(mask: np.ndarray):
	if mask.ndim == 2:
		return Image.fromarray((mask * 255).astype(np.uint8))
	elif mask.ndim == 3:
		# return rgb image
		new_img = np.zeros((mask.shape[1], mask.shape[2], 3), dtype=np.uint8)
		mask = Image.fromarray(np.argmax(mask, axis=0).astype(np.uint8))
		color_palette = {
			0: [0, 0, 0],
			1: [255, 0, 0],
			2: [0, 255, 0],
			3: [0, 0, 255]
		}
		mask = np.array(mask, dtype=np.uint8)
		for k, v in color_palette.items():
			new_img[mask[:, :] == k] = v
		return cv2.cvtColor(new_img, cv2.COLOR_BGR2RGB)


if __name__ == '__main__':
	args = get_args()
	net = Unet3Plus(in_channels=3, n_classes=2)
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	print("device", device)
	net.load_state_dict(torch.load(args.model, map_location=device), strict=False)
	net.eval()
	net.to(device=device)
	name = args.img
	img = Image.open(name).resize((960, 960))
	img = img.convert('RGB')
	mask = predict_img(net=net,
	                   full_img=img,
	                   scale_factor=args.scale,
	                   out_threshold=args.mask_threshold,
	                   device=device)
	mask = mask.transpose((1, 2, 0))
	mask = np.argmax(mask, axis=2).astype(np.uint8) * 255
	if mask.sum() == 0:
		print('no mask')
		exit(0)
	print(mask.shape)
	mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

	# result = mask_to_image(mask)

	img2 = cv2.imread(name)
	img2 = cv2.resize(img2, (720, 720))
	# img_mask = np.array(result)
	img_mask = cv2.resize(mask, (720, 720))
	merge_alpha_compose = cv2.addWeighted(img2, 0.5, img_mask, 0.5, 0)
	merge_alpha_compose = np.vstack((cv2.resize(img_mask, (720, 720)),
	                                 cv2.resize(img2, (720, 720)),
	                                 merge_alpha_compose))
	merge_alpha_compose = cv2.resize(merge_alpha_compose, (720, 1500))
	while True:
		cv2.imshow('result', merge_alpha_compose)
		if cv2.waitKey(1) & 0xFF == ord('q'):
			break


