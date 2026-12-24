import cv2
import matplotlib.pyplot as plt
import numpy as np


def imgshow(im, title=None):

    if type(im) is not tuple:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(10, 7))
        plt.title(title)
        plt.imshow(im)
        plt.axis(False)
    else:
        plt.figure(figsize=(10, 7))
        sub = len(im)
        for i in range(sub):
            im_ = cv2.cvtColor(im[i], cv2.COLOR_BGR2RGB)
            plt.subplot(1, sub, i + 1)
            plt.title(title[i])
            plt.imshow(im_)
            plt.axis(False)


def RGB_Histogram(im, plt_color_order=False, request_plot=True):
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
    if request_plot:
        if histogram.shape[0] == 3:  # plot histogram of color images
            if plt_color_order:  # plt color order channels means RGB order
                plt.plot(
                    colors, histogram[0, :], c="r", label="Red Channel"
                )  # Red Channel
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
                plt.plot(
                    colors, histogram[0, :], c="r", label="Red Channel"
                )  # Red Channel
                plt.title("histogran OpenCV color channel order")
            plt.legend()

        else:  # plot histogram of grayscale images
            plt.plot(colors, histogram[0], c=".5")  # Red Channel
            plt.title("histogran for GrayScale image")

        plt.xlabel("Intensity")
        plt.ylabel("Number of pixel")
        plt.show()

    return histogram


def imgpdf(im, plt_color_order=False, request_plot=True):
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

    pdf = histogram / (im.shape[0] * im.shape[1])  # probability density function
    cdf = pdf.copy()

    for i in range(histogram.shape[0]):
        cdf[i, :] = np.cumsum(pdf[i, :])  # cumulative probability density function

    # print(pdf.shape, cdf.shape)
    colors = range(intensity_range)
    plt.figure(figsize=(10, 5))
    if request_plot:
        if histogram.shape[0] == 3:  # plot histogram of color images
            if plt_color_order:  # plt color order channels means RGB order
                plt.subplot(1, 2, 1)  # PDF
                plt.plot(colors, pdf[0, :], c="r", label="Red Channel")  # Red Channel
                plt.plot(
                    colors, pdf[1, :], c="g", label="Green Channel"
                )  # Green Channel
                plt.plot(colors, pdf[2, :], c="b", label="Blue Channel")  # Blue Channel
                plt.title("PDF plt color channel order")

                plt.legend()

                plt.subplot(1, 2, 2)  # CDF
                plt.plot(colors, cdf[0, :], c="r", label="Red Channel")  # Red Channel
                plt.plot(
                    colors, cdf[1, :], c="g", label="Green Channel"
                )  # Green Channel
                plt.plot(colors, cdf[2, :], c="b", label="Blue Channel")  # Blue Channel
                plt.title("CDF plt color channel order")

                plt.legend()

            else:  # cv2 color order channels means BGR order
                plt.subplot(1, 2, 1)  # PDF
                plt.plot(colors, pdf[2, :], c="b", label="Blue Channel")  # Blue Channel
                plt.plot(
                    colors, pdf[1, :], c="g", label="Green Channel"
                )  # Green Channel
                plt.plot(colors, pdf[0, :], c="r", label="Red Channel")  # Red Channel
                plt.title("PDF OpenCV color channel order")

                plt.legend()

                plt.subplot(1, 2, 2)  # CDF
                plt.plot(colors, cdf[2, :], c="b", label="Blue Channel")  # Blue Channel
                plt.plot(
                    colors, cdf[1, :], c="g", label="Green Channel"
                )  # Green Channel
                plt.plot(colors, cdf[0, :], c="r", label="Red Channel")  # Red Channel
                plt.title("CDF OpenCV color channel order")

                plt.legend()

        else:  # plot histogram of grayscale images
            plt.subplot(1, 2, 1)
            plt.plot(colors, pdf[0], c=".5")  # Red Channel
            plt.title("PDF for GrayScale image")

            plt.subplot(1, 2, 2)
            plt.plot(colors, cdf[0], c=".5")  # Red Channel
            plt.title("CDF for GrayScale image")

        plt.xlabel("Intensity")
        plt.ylabel("Number of pixel")
        plt.show()

    return pdf, cdf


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
