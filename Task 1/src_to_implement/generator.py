import os.path
import json
import scipy.misc
import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize

# In this exercise task you will implement an image generator. Generator objects in python are defined as having a next function.
# This next function returns the next generated object. In our case it returns the input of a neural network each time it gets called.
# This input consists of a batch of images and its corresponding labels.
class ImageGenerator:
    def __init__(self, file_path, label_path, batch_size, image_size, rotation=False, mirroring=False, shuffle=False):
        # Define all members of your generator class object as global members here.
        # These need to include:
        # the batch size
        # the image size
        # flags for different augmentations and whether the data should be shuffled for each epoch
        # Also depending on the size of your data-set you can consider loading all images into memory here already.
        # The labels are stored in json format and can be directly loaded as dictionary.
        # Note that the file names correspond to the dicts of the label dictionary.
        self.file_path = file_path
        self.label_path = label_path
        self.batch_size = batch_size
        self.image_size = image_size
        self.rotation = rotation
        self.mirroring = mirroring
        self.shuffle = shuffle
        with open(self.label_path, 'r') as f:
            self.labels = json.load(f)
        self.data_indices = list(self.labels.keys())
        if self.shuffle:
            np.random.shuffle(self.data_indices)
        self.current_index = 0
        self.epoch = 0



        self.class_dict = {0: 'airplane', 1: 'automobile', 2: 'bird', 3: 'cat', 4: 'deer', 5: 'dog', 6: 'frog',
                           7: 'horse', 8: 'ship', 9: 'truck'}
        #TODO: implement constructor

    def next(self):

        
        start = self.current_index
        end = start + self.batch_size
        if end <= len(self.data_indices):
            batch_files = self.data_indices[start:end]
            self.current_index = end
        else:
            batch_files = self.data_indices[start:]
            if self.shuffle:
                np.random.shuffle(self.data_indices)
            remaining = self.batch_size - len(batch_files)
            batch_files += self.data_indices[:remaining]
            self.current_index = remaining
            self.epoch +=1
           
        images = []
        labels = []

        for fname in batch_files:
            image_path = os.path.join(self.file_path, fname + ".npy")
            image = np.load(image_path)
            image_resized = resize(image, self.image_size, preserve_range=True, anti_aliasing=True).astype(np.float32)
            image_augmented = self.augment(image_resized)
            images.append(image_augmented)
            labels.append(self.labels[fname])
            
        return np.array(images), np.array(labels)
        
        #return images, labels

    def augment(self,img):
        # this function takes a single image as an input and performs a random transformation
        # (mirroring and/or rotation) on it and outputs the transformed image
        #TODO: implement augmentation function

        if self.mirroring and np.random.rand() > 0.5:
            img = np.fliplr(img)
        
        if self.rotation:
            k = np.random.choice([1,2,3])
            img = np.rot90(img,k)

        return img

    def current_epoch(self):
        # return the current epoch number
        return self.epoch

    def class_name(self, x):
        # This function returns the class name for a specific input
        #TODO: implement class name function
        return self.class_dict[x]
    def show(self):
        # In order to verify that the generator creates batches as required, this functions calls next to get a
        # batch of images and labels and visualizes it.
        #TODO: implement show method

        images , labels = self.next()

        plt.figure(figsize=(8,8))

        for i,image in enumerate(images):
            plt.subplot(4,4,i+1)
            plt.imshow(image.astype(np.uint8))
            plt.title(self.class_name(labels[i]), fontsize=10)
            plt.axis('off')

        plt.tight_layout()
        plt.show()

