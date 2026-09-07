from matplotlib import rcParams

PARAMS = {
    'axes.labelsize': 15,
    'font.size': 15,
    'legend.fontsize': 14,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'xtick.labelsize': 15,
    'ytick.labelsize': 15,
    'text.usetex': True,  # to use TeX in your labels
    'font.family': 'serif',
    'axes.titlesize': 15,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.size': 6,
    'xtick.minor.size': 3,
    'ytick.major.size': 6,
    'ytick.minor.size': 3,
}


def set_style():
    rcParams.update(PARAMS)
