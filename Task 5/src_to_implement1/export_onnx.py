import torch as t
from trainer import Trainer
import sys
import torchvision as tv

epoch = int(34)
#TODO: Enter your model here
import model
model = model.ResNet(num_classes=2)

crit = t.nn.BCELoss()
trainer = Trainer(model, crit)
trainer.restore_checkpoint(epoch)
trainer.save_onnx('checkpoint_{:03d}.onnx'.format(epoch))
