"""
Test unet3+ model with RealSense camera

@author: Ibra Ndiaye
"""
from eve.realsense import Realsense
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from unet.utils.data_loading import BasicDataset
from unet.unet3plus.model import Unet3Plus
import cv2


def predict_img(net=None,
				full_img=None,
				device=None,
				scale_factor=1,
				out_threshold=0.5):
	img = torch.from_numpy(BasicDataset.preprocess(None, full_img, scale_factor, is_mask=False))
	img = img.unsqueeze(0)
	# test if input is not null
	img = img.to(device=device, dtype=torch.float32)
	with torch.no_grad():
		output = net(img)
	probs = F.softmax(output, dim=1)[0]
	tf = transforms.Compose([
		transforms.ToPILImage(),
		transforms.Resize((full_img.size[1], full_img.size[0])),
		transforms.ToTensor()
	])
	full_mask = tf(probs.cpu()).squeeze()
	return full_mask


def get_args():
	parser = argparse.ArgumentParser(description='Predict masks from input images')
	parser.add_argument('--model', '-m', default='weights/unet3.pt', metavar='FILE',
						help='Specify the file in which the model is stored')
	parser.add_argument('--input', '-i', metavar='INPUT', nargs='+', help='Filenames of input images', required=False)
	parser.add_argument('--output', '-o', metavar='OUTPUT', nargs='+', help='Filenames of output images')
	parser.add_argument('--viz', '-v', action='store_true',
						help='Visualize the images as they are processed')
	parser.add_argument('--no-save', '-n', action='store_true', help='Do not save the output masks')
	parser.add_argument('--mask-threshold', '-t', type=float, default=0.4,
						help='Minimum probability value to consider a mask pixel white')
	parser.add_argument('--scale', '-s', type=float, default=1,
						help='Scale factor for the input images')
	parser.add_argument('--bilinear', action='store_true', default=False, help='Use bilinear upsampling')
	
	return parser.parse_args()


def init_realsense():
	realsense = Realsense('218622275308', (1280, 720), 30)
	return realsense


if __name__ == '__main__':
	args = get_args()
	camera = Realsense('218622275308', (1280, 720), 30)
	net = Unet3Plus(in_channels=3, n_classes=4)
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	assert device.type == 'cuda', 'Please use GPU device'
	net.load_state_dict(torch.load(args.model, map_location=device), strict=False)
	net.eval()
	while True:
		frame = camera.wait().color
		rend = frame.copy()
		full_img = Image.fromarray(frame)
		h0, w0 = full_img.size
		full_img = full_img.resize((320, 320), resample=Image.BILINEAR)
		mask = predict_img(net=net, full_img=full_img, device='cuda')
		mask = np.array(mask, dtype=np.float32)
		mask = mask > args.mask_threshold
		mask = np.argmax(mask, axis=0).astype(np.uint8)
		color_palette = {
			0: [0, 0, 0],
			1: [255, 0, 0],
			2: [0, 255, 0],
			3: [0, 0, 255]
		}
		new_img = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
		for k, v in color_palette.items():
			new_img[mask[:, :] == k] = v
		rend = cv2.resize(rend, (new_img.shape[1], new_img.shape[0]))
		new_img = cv2.addWeighted(rend, 0.5, new_img, 0.5, 0)
		
		new_img = cv2.resize(new_img, (w0, h0))
		new_img = cv2.cvtColor(new_img, cv2.COLOR_RGB2BGR)
		cv2.imshow('frame', new_img)
		if cv2.waitKey(1) & 0xFF == ord('q'):
			break
	cv2.destroyAllWindows()
