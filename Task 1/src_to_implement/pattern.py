import numpy as np
import matplotlib.pyplot as plt



class Checker:

    def __init__(self, resolution , tile_size):
        # resolution -->  number of pixels in each dimension
        # tile_size -->  number of pixel an individual tile has in each dimension
        self.resolution = resolution  
        self.tile_size = tile_size
        self.output = None

        if resolution % tile_size != 0:
            print("Warning: resolution not divisible by tile size")
        
        pass

    def draw(self):
        num_tiles = self.resolution // self.tile_size // 2
        white_tiles = np.ones((self.tile_size,self.tile_size))
        black_tiles = np.zeros((self.tile_size,self.tile_size))
        row_1 = np.hstack([black_tiles,white_tiles])
        row_2 = np.hstack([white_tiles,black_tiles])
        base_pattern = np.vstack([row_1,row_2])
        full_pattern = np.tile(base_pattern,(num_tiles,num_tiles))
        self.output = full_pattern

        return self.output.copy()

    def show(self):
        
        if self.output is None:
            print("Draw the pattern first using draw()")
            return

        plt.imshow(self.output, cmap='gray')
        plt.axis('off')
        plt.show()


class Circle: 
    def __init__(self, resolution, radius, position):
        self.resolution = resolution
        self.radius = radius
        self.position = position
        self.output = None

        pass

    def draw(self):
        cx, cy = self.position
        X, Y = np.meshgrid(np.arange(self.resolution), np.arange(self.resolution))
        mask = (X - cx)**2 + (Y - cy)**2 <= self.radius**2
        binary_circle = mask.astype(int)
        self.output = binary_circle
        return self.output.copy()
    
    def show(self):
        if self.output is None:
            print("Draw the pattern first using draw()")
            return

        plt.imshow(self.output, cmap='gray')
        plt.axis('off')
        plt.show()

class Spectrum:
    def __init__(self, resolution):
        self.resolution = resolution
        self.output = None
        pass


    def draw(self):
        res = self.resolution
        red = np.tile(np.linspace(0.0, 1.0, res), (res, 1))
        green = np.tile(np.linspace(0.0, 1.0, res).reshape(res, 1), (1, res))
        blue = np.tile(np.linspace(1.0, 0.0, res), (res, 1))
        
        spectrum = np.stack((red, green, blue), axis=2)
        self.output = spectrum
        return self.output.copy()
    
    def show(self):
        if self.output is None:
            print("Draw the pattern first using draw()")
            return

        plt.imshow(self.output)
        plt.axis('off')
        plt.show()


if __name__ == "__main__":
    print("Showing Spectrum Pattern")
    spectrum = Spectrum(resolution=256)
    spectrum.draw()
    spectrum.show()









