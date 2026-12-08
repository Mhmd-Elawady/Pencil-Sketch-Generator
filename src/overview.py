"""
overview.py
-----------
Optional Matplotlib figure that shows every processing step side by side.
This keeps the behaviour of the original script (python main.py --overview).
"""

from . import image_processor as ip
from . import sketch_generator as sg


def show_overview(path, params=None):
    import matplotlib.pyplot as plt          # imported here: the GUI does not need Matplotlib

    params = params or ip.SketchParams()
    image = ip.load_image(path)
    results = sg.run_pipeline(image, params)

    panels = [(image[:, :, ::-1], "Original Image"),          # BGR -> RGB for Matplotlib
              (results["gray"], "Grayscale"),
              (results["blurred"], "Gaussian Blur"),
              (results["sobel_x"], "Sobel X"),
              (results["sobel_y"], "Sobel Y"),
              (results["sobel_combined"], "Combined Sobel"),
              (results["canny"], "Canny Edge Detection"),
              (results["sketch"], "Pencil Sketch")]

    plt.figure(figsize=(16, 9))
    for i, (img, title) in enumerate(panels):
        plt.subplot(2, 4, i + 1)
        plt.imshow(img, cmap=None if img.ndim == 3 else "gray")
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    plt.show()