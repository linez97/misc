import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

import copy

import pandas as pd

multi_x_buffer = None
multi_y_buffer = None

x_buf = np.ndarray(1000, dtype=int)
y_buf = np.ndarray(1000, dtype=int)

x_windows = None #= circular_rolling_window(x_buf, 10)
y_windows = None #= circular_rolling_window(y_buf, 10)

x_data = []
y_data = []

fig, ax = plt.subplots()
#line, = ax.plot(x_buf[:100], y_buf[:100])
ax.set_ylim(-100000, 100000)
ax.set_xlim(-100000, 100000)

START_PLOT_ANIMATION = False

def generate_data(data_points: int, x_magnitude:int = 1, x_offset: int = 0, y_offset: int = 0, m: float = 1.0, noise_level: float = 0.0):
    global x_buf
    low = int(x_offset - x_magnitude/2)
    high = int(x_offset + x_magnitude/2)
    x_buf = np.random.randint(low, high=high, size=data_points)
    for index, val in enumerate(x_buf):
        random_noise = (np.random.random() - 0.5) * noise_level 
        y_buf[index] = (val * m + y_offset) * (1 + random_noise)

def write_data_to_file(path):
    
    #Creazione di 5 serie equamente spaziate sul semicerhio del 1o e 2o quadrante 
    # m1 = tan(pi/6) => m = 0.577,
    # m2 = tan(pi/6 * 2) => 1.732
    # m3 = tan(pi/6 * 2.7) => 6.31 --> tan(pi/2) è indefinita
    # m4 = tan(pi/6 * 4) => -1.732
    # m2 = tan(pi/6) => m = 0.577
    
    # altri parametri di generazione:
    # Lungheezza serie = 1000pti
    #  
    #       | mx    | cx    | x_offs    | noise     | x_mag
    # f1    | 0.577 | 1000  | 1025      | 0.15      | 100
    # f2    | 1.732 | -256  | 5610      | 0.20      | 250
    # f3    | 6.31  | -10000| +10       | 0.02      | 30
    # f4    | -1.732| 36    | -1000     | 0.05      | 2500
    # f5    | -0.577| 0     | 0         | 0.03      | 50

    FILE_DATA_LEN = 1000

    generate_data(FILE_DATA_LEN, 1000, 1025, 1000, 0.577, 0.15)
    x_f1 = copy.deepcopy(x_buf)
    y_f1 = copy.deepcopy(y_buf)

    generate_data(FILE_DATA_LEN, x_magnitude=2500, x_offset=5610, y_offset=-256, m=1.732, noise_level=0.20)
    x_f2 = copy.deepcopy(x_buf)
    y_f2 = copy.deepcopy(y_buf)

    generate_data(FILE_DATA_LEN, x_magnitude=300, x_offset=10, y_offset=-10000, m=6.31, noise_level=0.02)
    x_f3 = copy.deepcopy(x_buf)
    y_f3 = copy.deepcopy(y_buf)

    generate_data(FILE_DATA_LEN, x_magnitude=25000, x_offset=-1000, y_offset=36, m=-1.732, noise_level=0.05)
    x_f4 = copy.deepcopy(x_buf)
    y_f4 = copy.deepcopy(y_buf)

    generate_data(FILE_DATA_LEN, x_magnitude=5000, x_offset=0, y_offset=0, m=-0.577, noise_level=0.03)
    x_f5 = copy.deepcopy(x_buf)
    y_f5 = copy.deepcopy(y_buf)

    #Write to a file
    f = None
    try:
        f = open(path, 'x')
        f.close()
    except:
        pass

    f = open(path, 'w')

    for i in range(len(x_f1)):
        f.write(f"{x_f1[i]}\t{y_f1[i]}\t{x_f2[i]}\t{y_f2[i]}\t{x_f3[i]}\t{y_f3[i]}\t{x_f4[i]}\t{y_f4[i]}\t{x_f5[i]}\t{y_f5[i]}\n")
    
    f.close()

def read_data_from_file(path):
    
    global x_data, y_data

    first_line = True
    SEPARATOR_CHAR = '\t'
    with open(path, 'r') as f:
        line = f.readline()
        while line != "":
            if first_line:
                x_data = [[] for i in range(len(line.split(sep=SEPARATOR_CHAR))//2)]
                y_data = [[] for i in range(len(line.split(sep=SEPARATOR_CHAR))//2)]
                first_line = False

            array = line.split(sep=SEPARATOR_CHAR)
            for i in range(0, len(x_data)):
                x_data[i].append(array[i * 2])
                y_data[i].append(array[i * 2 + 1])
            line = f.readline()

def rolling_window(a, window):
    # http://www.mail-archive.com/numpy-discussion@scipy.org/msg29450.html
    shape = a.shape[:-1] + (a.shape[-1] - window + 1, window)
    strides = a.strides + (a.strides[-1],)
    return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)

def circular_rolling_window(a, windowsize):
    pseudocircular = np.pad(a, pad_width=(0, windowsize-1), mode='wrap')
    return rolling_window(pseudocircular, windowsize)

#def animate_plot(i):
#    counter = i % len(x_windows)
#
#    line.set_xdata(x_windows[counter])
#    line.set_ydata(y_windows[counter])
#
#    return line, 

if __name__ == "__main__":
     
    plt.grid(True)

    #----Animation_testing--------------------------------------------------
    generate_data(1000, x_magnitude=100, x_offset=0, y_offset= 10000, m=3.5, noise_level=0.10)
    x_windows = circular_rolling_window(x_buf, 10)
    y_windows = circular_rolling_window(y_buf, 10)
    #-----------------------------------------------------------------------

    write_data_to_file('test_data.txt')
    read_data_from_file('test_data.txt')

    x_data = np.array(x_data, dtype='int')
    y_data = np.array(y_data, dtype='int')

    #calculate best_fit
    best_fit_array = [[] for i in range(len(x_data))]
    for i in range(len(best_fit_array)):
        best_fit_array[i] = (np.polyfit(x_data[i], y_data[i], deg=1))
        print(f"Series {i} --> m:{(best_fit_array[i][0]):.3f} c:{(best_fit_array[i][1]):.3f}")


    best_fit_line_x = (-100000, 100000)
    best_fit_line_y = [[] for i in range(len(best_fit_array))]
    for i in range(len(best_fit_line_y)):
        best_fit_line_y[i] = (best_fit_line_x[0] * best_fit_array[i][0] + best_fit_array[i][1], 
                                best_fit_line_x[1] * best_fit_array[i][0] + best_fit_array[i][1])

    for i in range(len(best_fit_line_y)):
        ax.plot(best_fit_line_x, best_fit_line_y[i], "--")

    data_lines = []
    for i in range(len(x_data)):
        data_lines.append(ax.plot(x_data[i], y_data[i], "o"))


#    if(START_PLOT_ANIMATION):
#        ani = animation.FuncAnimation(fig, animate_plot, interval=20, blit=True, save_count=50)

    plt.show()
    #draw_loop()
