import os

import matplotlib.pyplot as plt

STYLE_PATH = os.path.join(os.path.dirname(__file__), "behlux.mplstyle")


def use():
    """Apply the shared behLux plotting rcParams (labels, ticks, fonts, ...)."""
    plt.style.use(STYLE_PATH)
