import numpy as np
from scipy.signal import convolve2d
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def get_kernel(size, R, W):    #создаем кольцо влияния, так же как в дискретной версии мы создавали матрицу 1 1 1
    mid = size//2  #находим центр                                                                           1 0 1 
    x = np.arange(size) - mid #центрированные координаты                                                    1 1 1
    
    xx, yy = np.meshgrid(x, x)  #находим для каждой точки ее горизонтальную координату - xx
                                # и вертикальную координату - yy
    #итог - две матрицы size * size 
    
    dist = np.sqrt(xx**2 + yy**2)/mid #здесь мы получаем матрицу в которой каждая точка - расстояние до центра, причем она нормированна
    
    kernel = np.exp((-(dist-R)**2)/(2 * W**2))
    kernel = kernel / np.sum(kernel)  #нормализация
    
    return kernel
    
    
def Growth(u, mu, sigma):
    G = 2 * np.exp((-(u-mu)**2)/(2*sigma**2)) - 1
    return G


size = 100
kernel_size = 30
R = 0.5  #мы хотим чтобы именно на этом расстоянии было максимальное влияние на клетку
W = 0.10 #среднеквадратичное отклонение от нее, то есть чем оно больше, тем больше будет значение от R до R+-W
mu = 0.15
sigma = 0.015
dt = 0.2


cells = np.random.rand(size, size)

kernel = get_kernel(kernel_size, R, W)

fig, ax = plt.subplots()
img = ax.imshow(cells, cmap='magma', vmin=0, vmax=1)
ax.axis('off')

def update(frame):
    global cells
    
    U = convolve2d(cells, kernel, mode='same', boundary='wrap') #матрица из влияний, то есть на каждом месте стоит число >=0 влияния на него соседей
    G = Growth(U, mu, sigma)
    
    
    cells = cells + dt * G
    
    cells = np.clip(cells, 0, 1)
    
    img.set_array(cells)
    return img


ani = animation.FuncAnimation(fig, update, frames =200, interval=50)
plt.show()
    