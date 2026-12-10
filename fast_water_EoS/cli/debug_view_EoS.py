#! /usr/bin/env python

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def main() -> None:

    #-------------------------------------------------------------------------
    # Generate program description, parse input arguments, and load params

    parser = argparse.ArgumentParser(
        prog='debug_view_EoS',
        description='Debug program for viewing EoS files',
        usage='%(prog)s EoS_file',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        'EoS_file',
        help='file containing EoS model parameters',
    )
    args = parser.parse_args()

    if not Path(args.EoS_file).is_file():
        raise RuntimeError(f'File "{args.EoS_file}" not found!')
    loaded = np.load(args.EoS_file)
    if 'object_type' not in loaded:
        raise RuntimeError('Invalid file!')
    print('-----')

    #-------------------------------------------------------------------------
    # Visualize

    if loaded['object_type'] == 'FreeEnergySurface':
        EXPECTED_FIELDS = [
            ('method', str),
            ('dof', float),
            ('N_models', int),
            ('fixed_preset', bool),
            ('V_ref', float),
            ('U_offset', float),
            ('unc_multiplier', float),
        ]
    elif loaded['object_type'] == 'DeltaFreeEnergySurface':
        EXPECTED_FIELDS = [
            ('N_models', int),
            ('V_ref', float),
            ('U_offset', float),
            ('unc_multiplier', float),
        ]
    else:
        raise RuntimeError(f'File "{args.EoS_file}" not recognized')
        
    for field, t in EXPECTED_FIELDS:
        print(f'{field} = {t(loaded[field])}')

    if 'f_coeffs' in loaded:

        xknots = loaded['f_xknots']
        yknots = loaded['f_yknots']
        coeffs = loaded['f_coeffs']
        
        fig, ax = plt.subplots(1, 2)
        ax[0].set_xlim(0.0, 2.0)
        ax[0].set_ylim(0.0, 2.0)
        ax[0].hlines(xknots, 0.0, 2.0, colors='r', linestyles='solid')
        ax[0].vlines(yknots, 0.0, 2.0, colors='r', linestyles='solid')
        ax[0].set_xlabel(r'$y$ (Reduced inverse temperature)')
        ax[0].set_ylabel(r'$x$ (Reduced density)')
        ax[0].set_title('Knot sequences')
        art = ax[1].matshow(coeffs)
        fig.colorbar(art, ax=ax[1], label=r'$c_{ij}$')
        ax[1].set_xlabel('j')
        ax[1].set_ylabel('i')
        ax[1].xaxis.set_label_position('top')
        ax[1].set_title('Coefficients')
        plt.show()

    print('-----')
    loaded.close()

#=============================================================================
# Run from src

if __name__ == "__main__":
    main()