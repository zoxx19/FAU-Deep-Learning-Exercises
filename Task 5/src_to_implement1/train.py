import torch as t
from data import ChallengeDataset
from trainer import Trainer
from matplotlib import pyplot as plt
import numpy as np
from model import ResNet
import pandas as pd
from sklearn.model_selection import train_test_split
import os

# load the data from the csv file and perform a train-test-split
# this can be accomplished using the already imported pandas and sklearn.model_selection modules
# TODO
df = pd.read_csv('data.csv',sep=';')

stratify_key = df[["crack", "inactive"]].astype(int).astype(str).agg("-".join, axis=1)

train_df, val_df = train_test_split(df, test_size=0.3, random_state=42 , stratify=stratify_key)

# set up data loading for the training and validation set each using t.utils.data.DataLoader and ChallengeDataset objects
# TODO
train_dataset = ChallengeDataset(train_df, mode='train')
val_dataset = ChallengeDataset(val_df, mode='val')
train_loader = t.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = t.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)

# create an instance of our ResNet model
# TODO
model = ResNet(num_classes=2)
cuda = t.cuda.is_available()


# set up a suitable loss criterion (you can find a pre-implemented loss functions in t.nn)
# set up the optimizer (see t.optim)
# create an object of type Trainer and set its early stopping criterion
# TODO
criterion = t.nn.BCELoss()
optimizer = t.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)


# optimizer = t.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9, nesterov=True, weight_decay=1e-4)
trainer = Trainer(model, criterion, optimizer, train_loader, val_loader, cuda=cuda , early_stopping_patience = 30 )

os.makedirs("checkpoints", exist_ok=True)
# go, go, go... call fit on trainer
res = trainer.fit(epochs = 120)

# print the final validation F1 (macro)
print(f"Final Val F1(macro): {res[2][-1]:.4f}")

# plot the results
plt.plot(np.arange(len(res[0])), res[0], label='train loss')
plt.plot(np.arange(len(res[1])), res[1], label='val loss')
plt.yscale('log')
plt.legend()
plt.savefig('losses.png')