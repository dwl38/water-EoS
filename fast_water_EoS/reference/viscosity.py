"""
Viscosity of liquid and gaseous water, taken from IAPWS R12-08 ("Release on
the IAPWS Formulation 2008 for the Viscosity of Ordinary Water Substance").
"""

import numpy as np
from ..misc import broadcast_and_flatten
from ..constants import CRITICAL_VOLUME, CRITICAL_TEMPERATURE


class IAPWSViscosity:
    """Represents the viscosity of liquid and gaseous water, taken from IAPWS
    R12-08 ("Release on the IAPWS Formulation 2008 for the Viscosity of
    Ordinary Water Substance"), expressed in units of mPa⋅s. This
    implementation neglects the critical enhancement term, which is only
    significant near the critical point (i.e. temperatures between 645.91 K to
    650.77 K and densities between 245.8 kg/m³ to 405.3 kg/m³)."""

    _IAPWS_COEFFS_0 = [
    #   [i,    H_i    ]
        [0,  1.67752  ],
        [1,  2.20462  ],
        [2,  0.6366564],
        [3, -0.241605 ],
    ]
    _IAPWS_COEFFS_1 = [
    #   [i, j,    H_ij    ]
        [0, 0,  0.520094  ],
        [1, 0,  0.0850895 ],
        [2, 0, -1.08374   ],
        [3, 0, -0.289555  ],
        [0, 1,  0.222531  ],
        [1, 1,  0.999115  ],
        [2, 1,  1.88797   ],
        [3, 1,  1.26613   ],
        [5, 1,  0.120573  ],
        [0, 2, -0.281378  ],
        [1, 2, -0.906851  ],
        [2, 2, -0.772479  ],
        [3, 2, -0.489837  ],
        [4, 2, -0.25704   ],
        [0, 3,  0.161913  ],
        [1, 3,  0.257399  ],
        [0, 4, -0.0325372 ],
        [3, 4,  0.0698452 ],
        [4, 5,  8.72102e-3],
        [3, 6, -4.35673e-3],
        [5, 6, -5.93264e-4],
    ]


    def _cast_to_xy(self, V, T):
        V, T = broadcast_and_flatten(V, T)
        return CRITICAL_VOLUME / V, CRITICAL_TEMPERATURE / T


    def __call__(self, V, T):
        """Returns the viscosity `µ(V, T)`, in units of mPa⋅s, at the
        specified volume and temperature. The output is always returned as a
        1D ndarray, regardless of the inputs' shapes."""
        x, y = self._cast_to_xy(V, T)

        g = 0.0
        for i, h in self._IAPWS_COEFFS_0:
            g += h * np.power(y, i)
        mu_0 = 100.0 / (g * np.sqrt(y))

        f = 0.0
        for i, j, h in self._IAPWS_COEFFS_1:
            f += h * np.power(y - 1.0, i) * np.power(x - 1.0, j)
        mu_1 = np.exp(x * f)

        return 0.001 * mu_0 * mu_1


    def vol_gradient(self, V, T):
        """Returns the volume gradient of the viscosity `dµ/dV`, in units of
        mPa⋅s/Å³, at the specified volume and temperature. The output is
        always returned as a 1D ndarray, regardless of the inputs' shapes."""
        x, y = self._cast_to_xy(V, T)

        f = 0.0
        dfdx = 0.0
        for i, j, h in self._IAPWS_COEFFS_1:
            f += h * np.power(y - 1.0, i) * np.power(x - 1.0, j)
            if j > 0:
                dfdx += (h * j * np.power(y - 1.0, i)
                         * np.power(x - 1.0, j - 1))
        
        dlnmudx = -(f + (x * dfdx))
        return self(V, T) * dlnmudx * (x**2) / CRITICAL_VOLUME


    def temp_gradient(self, V, T):
        """Returns the temperature gradient of the viscosity `dµ/dT`, in units
        of mPa⋅s/K, at the specified volume and temperature. The output is
        always returned as a 1D ndarray, regardless of the inputs' shapes."""
        x, y = self._cast_to_xy(V, T)

        g = 0.0
        dgdy = 0.0
        for i, h in self._IAPWS_COEFFS_0:
            g += h * np.power(y, i)
            if i > 0:
                dgdy += h * i * np.power(y, i - 1)

        dfdy = 0.0
        for i, j, h in self._IAPWS_COEFFS_1:
            if i > 0:
                dfdy += (h * i * np.power(y - 1.0, i - 1)
                         * np.power(x - 1.0, j))

        dlnmudy = (0.5 / y) + (dgdy / g) - (x * dfdy)
        return self(V, T) * dlnmudy * (y**2) / CRITICAL_TEMPERATURE
    
