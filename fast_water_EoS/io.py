import yaml
import json
import numpy as np
from pathlib import Path
from .free_energy_surface import FreeEnergySurface
from .delta_free_energy_surface import DeltaFreeEnergySurface
from .observable_surface import ObservableSurface


_MANDATORY_FIELDS = ['V', 'T', 'p', 'p_err', 'U', 'U_err']
_OPTIONAL_FIELDS = ['Cv', 'Cv_err', 'gamma', 'gamma_err']
_ALL_FIELDS = _MANDATORY_FIELDS + _OPTIONAL_FIELDS


def read_thermo_data_file(file):
    """Reads a file, presumably containing thermodynamic data from NVT
    simulations.

    Parameters
    ----------
    file : str or pathlib.Path
        The file to read from.

    Returns
    -------
    V : ndarray of floats of shape (N_data,)
        Volumes
    T : ndarray of floats of shape (N_data,)
        Temperatures
    p : ndarray of floats of shape (N_data,)
        Pressures
    p_err : ndarray of floats of shape (N_data,)
        Pressure uncertainties
    U : ndarray of floats of shape (N_data,)
        Internal total energies
    U_err : ndarray of floats of shape (N_data,)
        Internal total energy uncertainties
    Cv : ndarray of floats of shape (N_data,)
        Isochoric heat capacities
    Cv_err : ndarray of floats of shape (N_data,)
        Isochoric heat capacity uncertainties
    gamma : ndarray of floats of shape (N_data,)
        Isochoric thermal pressure coefficients
    gamma_err : ndarray of floats of shape (N_data,)
        Isochoric thermal pressure coefficient uncertainties

    Notes
    -----
    File format is expected to be one of the following:
    
    - **YAML or JSON file.** File extension ending in ".yaml", ".yml", or
      ".json". Should represent a dictionary with all of the fields "V", "T",
      "p", "p_err", "U", and "U_err" present, which should all be lists or
      otherwise iterables of floats of the same length. The fields "Cv",
      "Cv_err", "gamma", and "gamma_err" may optionally be present.

    - **Plaintext DAT file.** File extension ending in ".dat" or ".txt". The
      first two lines will be ignored as comments, and all remaining lines
      will be interpreted as space-separated values, in the following order:
      ```
        # Filename, title, other comments, etc.
        #   V     T     p   p_err   U   U_err  Cv  Cv_err gamma gamma_err
          xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx
          xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx xxxxx
         ...   ...   ...   ...   ...   ...   ...   ...   ...   ...
      ```
      where the final four columns are optional. Note that data fields are
      positional, i.e. the first column is always interpreted as volume and
      the second column as temperature etc. regardless of what the header
      says!

    - **Numpy archive.** File extension ending in ".npz". Should contain the
      fields "V", "T", "p", "p_err", "U", and "U_err", which are all expected
      to be 1D ndarrays of floats of the same shape. The fields "Cv",
      "Cv_err", "gamma", and "gamma_err" may optionally be present.

    Any unrecognized file format raises an IOError. Missing fields will be
    returned as arrays of NaN values.
    """
    fp = Path(file)
    if not fp.is_file():
        raise IOError(f'{file} not found!')
    extension = fp.suffix

    if extension.lower() in ('.yaml', '.yml', '.json', '.npz'):

        if extension.lower() in ('.yaml', '.yml'):
            with open(file, 'r') as stream:
                loaded = yaml.safe_load(stream)
        elif extension.lower() == '.json':
            with open(file, 'r') as stream:
                loaded = json.load(stream.read())
        elif extension.lower() == '.npz':
            loaded = np.load(file)

        present = {field: True for field in _MANDATORY_FIELDS}
        for field in _MANDATORY_FIELDS:
            if field not in loaded:
                raise IOError(f'Field "{field}" missing!')
        for field in _OPTIONAL_FIELDS:
            present[field] = (field in loaded)
        
        N_data = None
        results = list()
        for field in _ALL_FIELDS:
            if present[field]:
                sanitized = np.asarray(loaded[field]).astype(float)
                if N_data is None:
                    N_data = len(sanitized)
                if sanitized.shape != (N_data,):
                    raise IOError(f'Field "{field}" has wrong shape: '
                                  f'{sanitized.shape}')
                results.append(sanitized)
            else:
                results.append(np.full(N_data, np.nan))

        return tuple(results)
        
    elif extension.lower() in ('.dat', '.txt'):

        N_present_fields = None
        N_mandatory_fields = len(_MANDATORY_FIELDS)
        N_all_fields = len(_ALL_FIELDS)

        present_data = list()
        with open(file, 'r') as stream:
            stream.readline()
            stream.readline()
            for line in stream:
                tokens = line.split()
                if N_present_fields is None:
                    N_present_fields = len(tokens)
                    if (N_present_fields < N_mandatory_fields):
                        raise IOError('Too few tokens found!')
                row = [float(token) for token in tokens]
                present_data.append(row)
        present_data = np.asarray(present_data, dtype=float)
        N_data = present_data.shape[0]
        full_data = np.empty((N_all_fields, N_data), dtype=float)
        full_data[:N_present_fields,:] = present_data.T
        full_data[N_present_fields:,:] = np.nan
        return tuple(full_data)

    else:
        raise IOError(f'File format "{extension}" not recognized!')


def read_EoS_file(file) -> (FreeEnergySurface | DeltaFreeEnergySurface
                            | ObservableSurface):
    """Reads a file, presumably containing an Equation of State model.

    Parameters
    ----------
    file : str or pathlib.Path
        The file to read from.

    Returns
    -------
    fes : FreeEnergySurface or DeltaFreeEnergySurface or ObservableSurface
        The Equation of State model.
    """
    fp = Path(file)
    if not fp.is_file():
        raise IOError(f'{file} not found!')
    loaded = np.load(file)
    if 'object_type' not in loaded:
        raise IOError('Invalid file!')
    object_type = str(loaded['object_type'])
    loaded.close()
    if object_type == 'FreeEnergySurface':
        fes = FreeEnergySurface()
    elif object_type == 'DeltaFreeEnergySurface':
        fes = DeltaFreeEnergySurface()
    elif object_type == 'ObservableSurface':
        fes = ObservableSurface()
    else:
        raise IOError('Unrecognized file type!')
    fes.load_from_file(file)
    return fes

