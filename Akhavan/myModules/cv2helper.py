import cv2
import matplotlib.pyplot as plt
import numpy as np


def imgshow(im):
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(10, 7))
    plt.imshow(im)
    plt.axis(False)


def RGB_Histogram(im, plt_color_order=False):
    """Enter image for calculation histogram, for OpenCV channels (BGR) or plt channels
    (RGB) output histogram channels will be order RGB"""
    if not plt_color_order and im.ndim != 2:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    intensity_range = dtype2level(im)
    if im.ndim == 2:
        im = im.reshape(im.shape[0], im.shape[1], 1)
        print(im.shape)

    number_channels = im.shape[-1]
    histogram = np.zeros((number_channels, intensity_range))
    for channel in range(number_channels):
        h = []
        for intensity in range(intensity_range):
            h.append(np.count_nonzero(im[..., channel] == intensity))
        histogram[channel, :] = np.array(h)

    colors = range(intensity_range)
    plt.figure(figsize=(10, 7))
    if histogram.shape[0] == 3:  # plot histogram of color images
        if plt_color_order:  # plt color order channels means RGB order
            plt.plot(colors, histogram[0, :], c="r", label="Red Channel")  # Red Channel
            plt.plot(
                colors, histogram[1, :], c="g", label="Green Channel"
            )  # Green Channel
            plt.plot(
                colors, histogram[2, :], c="b", label="Blue Channel"
            )  # Blue Channel
            plt.title("histogran plt color channel order")

        else:  # cv2 color order channels means BGR order
            plt.plot(
                colors, histogram[2, :], c="b", label="Blue Channel"
            )  # Blue Channel
            plt.plot(
                colors, histogram[1, :], c="g", label="Green Channel"
            )  # Green Channel
            plt.plot(colors, histogram[0, :], c="r", label="Red Channel")  # Red Channel
            plt.title("histogran OpenCV color channel order")
        plt.legend()

    else:  # plot histogram of grayscale images
        plt.plot(colors, histogram[0], c=".5")  # Red Channel
        plt.title("histogran for GrayScale image")

    plt.xlabel("Intensity")
    plt.ylabel("Number of pixel")
    plt.show()

    return histogram


def dtype2level(tensor):
    """Convert ndarray dtype to number of levels in each dtype"""
    dType = str(tensor.dtype)
    c = 0
    d = dType[c]
    while d.isalpha():
        c += 1
        d = dType[:c]

    log_levels = int(dType[c - 1 :])
    return 2**log_levels
