"""
Modules related to pure numerical functions of two variables.
"""

FITTING_TAGS = {
    'f': 0,
    'xdfdx': 1,
    'ydfdy': 2,
    'y2ddfdyy': 3,
    'xdfdx-xyddfdxy': 4,
}
"""Integer tags indicating which data type to fit to."""