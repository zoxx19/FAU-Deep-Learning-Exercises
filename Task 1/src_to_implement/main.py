import numpy as np
from pattern import Checker, Circle, Spectrum
from generator import ImageGenerator
import matplotlib.pyplot as plt
import os


checker = Checker(200, 20)
checker.draw()
checker.show()


circle = Circle(200, 50, (100, 100))
circle.draw()
circle.show()


spectrum = Spectrum(200)
spectrum.draw()
spectrum.show()


file_path = './exercise_data'
label_path = './Labels.json'
batch_size = 8
image_size = [32, 32, 3]

gen = ImageGenerator(file_path, label_path, batch_size, image_size, rotation=True, mirroring=True, shuffle=True)

images, labels = gen.next()
gen.show()

# plt.imshow(images[0].astype(np.uint8))
# plt.title(f"Label: {labels[0]}")
# plt.axis('off')
# plt.show()
