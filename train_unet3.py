"""
This file is used to train the unet 3+ model.
It is not used in the final version of the project.

Ibra Ndiaye
"""
import argparse
from tqdm import tqdm
from torch.utils.data import DataLoader
from unet.utils.data_loading import BasicDataset
from unet import Unet3Plus
# from unet.unet3plus.msssimLoss import *
from unet.unet3plus.iouloss import *
import os


# from unet.unet3plus.bceLoss import *


class AllLoss(torch.nn.Module):
	def __init__(self, los1=None, los2=None, los3=None):
		super(AllLoss, self).__init__()
		self.los1 = los1
		self.los2 = los2
		self.los3 = los3
	
	def forward(self, pred, target):
		return self.los1(pred, target) + self.los2 + self.los3


def TrainUnet3(dir_imgs,
               dir_masks,
               batch_size,
               epochs,
               lr,
               n_classes,
               class_weights,
               dir_checkpoint) -> None:
	"""
	Trains the Unet3 model.
	@param batch_size:
	@param epochs:
	@param lr:
	@param n_classes:
	@param class_weights:
	@param dir_checkpoint:
	@return:
	"""
	
	print("Training Unet3")
	model = Unet3Plus(in_channels=3,
	                  n_classes=4)
	device = 'cuda' if torch.cuda.is_available() else 'cpu'
	assert device == 'cuda', "Device is not cuda"
	# device += ':1'
	# model = torch.nn.DataParallel(model, device_ids=[1])
	dataset = BasicDataset(dir_imgs, dir_masks, 0.5)
	dataloader = DataLoader(dataset,
	                        batch_size=batch_size,
	                        num_workers=2)
	if os.listdir(dir_checkpoint):
		print(f"Checkpoint found at {dir_checkpoint}")
		answer = input(f"Delete checkpoint {dir_checkpoint} ? (y/n)")
		if answer == "y":
			try:
				os.remove(dir_checkpoint / "*.pt")
				print(f"Checkpoint {dir_checkpoint} deleted")
			except:
				print(f"Checkpoint {dir_checkpoint} not found")
				print("model will be trained from scratch")
		else:
			answer = input(f"Load previous checkpoint {dir_checkpoint} ? (y/n)")
			if answer == "y":
				all_checkpoint = os.listdir(dir_checkpoint)
				# choose the last checkpoint
				last_checkpoint = max(all_checkpoint, key=os.path.getctime)
				if last_checkpoint.endswith(".pt"):
					model.load_state_dict(torch.load(last_checkpoint,
					                                 map_location=device,
					                                 strict=False))
				else:
					raise Exception("Invalid checkpoint, please remove"
					                " the checkpoint and try again")
			else:
				raise Exception(" Incorrect choice, please try again")
	else:
		print("An empty checkpoint will be created\n")
		print("Training Unet3 from scratch")
	model.to(device=device)
	model.train()
	optimizer = torch.optim.Adam(model.parameters(), lr=lr)
	# loss_msssim = MSSSIM()
	for epoch in range(epochs):
		print(f"Epoch {epoch + 1}/{epochs}")
		bar = tqdm(dataloader)
		for batch in bar:
			imgs = batch["image"]
			true_masks = batch["mask"]
			imgs = imgs.to(device=device, dtype=torch.float32)
			mask_type = torch.float32
			true_masks = true_masks.to(device=device, dtype=mask_type)
			true_masks = true_masks.long()  # Convert to LongTensor
			true_masks = (torch.nn.functional.one_hot(true_masks.long(), num_classes=4)
			              .squeeze(1).permute(0, 3, 1, 2))
			masks_pred = model(imgs)
			losses = []
			for i in range(5):
				# loss = AllLoss(los1=loss_msssim, los2=IOU_loss(masks_pred[i].to(mask_type), true_masks),
				# 			   los3=BCE_loss(masks_pred[i], true_masks))
				loss = iou_loss(masks_pred[i].to(mask_type), true_masks)
				loss.to(device=device).to(torch.float32)
				losses.append(loss)
			loss = sum(losses)
			optimizer.zero_grad()
			loss.backward()
			optimizer.step()
			bar.set_description(f"loss: {loss.item() / 5.:.5f}")
			bar.set_description(f"Epoch {epoch + 1}/{epochs}")
			del loss
		torch.save(model.state_dict(), dir_checkpoint + f"unet3_epoch{epoch + 1}.pt")
		print(f"Checkpoint {epoch + 1} saved !")
	print("Training finished")


def ArgPasser() -> argparse.Namespace:
	"""
	Parses the arguments passed to the script.
	:return: argparse.Namespace
	"""
	parser = argparse.ArgumentParser(description="Train the Unet3 model.")
	parser.add_argument("--dir_img", type=str,
	                    default="/home/indiaye/DATA/images/",
	                    help="The directory of the images.")
	parser.add_argument("--dir_mask",
	                    type=str, default="/home/indiaye/DATA/masks/",
	                    help="The directory of the masks.")
	parser.add_argument("--epochs", type=int, default=1000, help="Number of epochs to train the model.")
	parser.add_argument("--batch_size", type=int, default=2, help="The batch size to use.")
	parser.add_argument("--lr", type=float, default=0.0001, help="The learning rate to use.")
	parser.add_argument("--val_percent", type=float, default=0.1,
	                    help="The percentage of the data to use for validation.")
	parser.add_argument("--save_cp", type=bool, default=True, help="Whether or not to save checkpoints.")
	parser.add_argument("--n_classes", type=int, default=4, help="The number of classes to use.")
	parser.add_argument("--class_weights", type=list, default=[1, 1, 1, 1], help="The class weights to use.")
	parser.add_argument("--dir_checkpoint", type=str, default="checkpoints3/", help="The directory of the checkpoints.")
	parser.add_argument("--device", type=str, default="cuda", help="The device to use.")
	return parser.parse_args()


if __name__ == "__main__":
	unet_passer = ArgPasser()
	batch_size = unet_passer.batch_size
	assert (os.path.exists(unet_passer.dir_img) and
	        os.path.exists(unet_passer.dir_mask)), ("Please check the "
	                                                "directory of the images and masks.")
	assert os.path.exists(unet_passer.dir_checkpoint), ("Please check the "
	                                                    "directory of the checkpoints.")
	epochs = unet_passer.epochs
	lr = unet_passer.lr
	img = unet_passer.dir_img
	mask = unet_passer.dir_mask
	n_classes: int = unet_passer.n_classes
	class_weights = torch.tensor(unet_passer.class_weights)
	dir_checkpoint = unet_passer.dir_checkpoint
	TrainUnet3(img, mask, batch_size, epochs, lr, n_classes, class_weights, dir_checkpoint)
	print("Done training Unet3+. !!!")
