"""Read ONE prepared skull at a time. No resizing, RF normalization or rotation."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset


def plain(value):
    # Convert MATLAB-loaded numeric metadata into comparable JSON values.
    if isinstance(value, dict):
        return {k:plain(v) for k,v in value.items() if not k.startswith('__')}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def signature(data):
    metadata = {k:plain(data[k]) for k in ['acquisition','prep','q']}
    # The original acquisition file location varies between installations.
    metadata["acquisition"].pop("reference_file", None)
    return hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()


class SkullDataset(Dataset):
    def __init__(self, rows, data_folder, expected_signature):
        self.rows = rows
        self.data_folder = Path(data_folder)
        self.expected_signature = expected_signature

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        file = self.data_folder / row['filename']
        names = ['signal_input','path_valid','skull_mask','sos_target','sample_id',
                 'subject_id','complete','acquisition','prep','q','tx_elements',
                 'rx_elements','shot_ids','offsets','raw_dt_s','x_m','y_m']
        d = loadmat(file, variable_names=names, simplify_cells=True)
        if not d['complete'] or int(d['sample_id']) != int(row['sample_id']):
            raise ValueError(f'Incomplete or mismatched sample: {file}')
        if int(d['subject_id']) != int(row['subject_id']):
            raise ValueError(f'Subject mismatch: {file}')
        if signature(d) != self.expected_signature:
            raise ValueError(f'Preparation/acquisition settings differ: {file}')

        # 1. Restore logical MATLAB axes -> PyTorch axes.
        rf = np.asarray(d['signal_input'],dtype=np.float32)  # [L,2,R,S]
        valid = np.asarray(d['path_valid'],dtype=bool)       # [S,R]
        mask = np.asarray(d['skull_mask'],dtype=np.float32)  # [X,Y]
        target = np.asarray(d['sos_target'],dtype=np.float32)
        if rf.shape != (1626,2,11,128) or valid.shape != (128,11):
            raise ValueError(f'Unexpected RF shape: {file}')
        if mask.shape != (920,920) or target.shape != mask.shape:
            raise ValueError(f'Unexpected spatial shape: {file}')
        if not np.isin(mask,[0,1]).all() or not mask.any():
            raise ValueError(f'Empty or nonbinary mask: {file}')
        if not np.isfinite(target).all() or not (target>0).all():
            raise ValueError(f'Invalid SoS target: {file}')
        rf = rf.transpose(3,2,1,0).copy()                    # [S,R,2,L]
        if not valid.any() or not np.isfinite(rf[valid]).all():
            raise ValueError(f'No valid paths or nonfinite valid RF: {file}')
        rf[~valid] = 0                                     # Keep validity separately.

        # 2. Physical geometry uses saved 1-based MATLAB element indices.
        p = d['acquisition']
        shots = np.asarray(d['shot_ids'],dtype=int)
        offsets = np.asarray(d['offsets'],dtype=int)
        tx = np.asarray(d['tx_elements'],dtype=int)
        rx = np.asarray(d['rx_elements'],dtype=int)
        expected_tx = 1+(shots-1)*int(p['tx_stride'])
        expected_rx = (expected_tx[:,None]-1+int(p['N'])//2+offsets[None,:])%int(p['N'])+1
        if not np.array_equal(shots,np.arange(1,129)) or not np.array_equal(offsets,np.arange(-5,6)):
            raise ValueError('Keep all shots and offsets in their saved order.')
        if not np.array_equal(tx,expected_tx) or not np.array_equal(rx,expected_rx):
            raise ValueError('TX/RX circular indexing mismatch.')
        if not np.allclose(d['raw_dt_s'],float(p['dt']),rtol=0,atol=1e-15):
            raise ValueError('Shot sampling intervals differ.')
        positions = np.asarray(p['positions'],dtype=np.float32).T  # [256,2], metres
        tx_xy = np.broadcast_to(positions[tx-1,None,:],(128,11,2))
        rx_xy = positions[rx-1]                                 # [128,11,2]
        geometry = np.concatenate([tx_xy,rx_xy],axis=-1)/0.11   # [S,R,4]
        if not np.isfinite(geometry).all():
            raise ValueError('Nonfinite element coordinates.')
        x = np.asarray(d['x_m'],dtype=np.float64)
        y = np.asarray(d['y_m'],dtype=np.float64)
        expected_axis = (np.arange(920)-460)*float(p['dx'])
        if not np.allclose(x,expected_axis,atol=1e-12,rtol=0) or not np.allclose(y,expected_axis,atol=1e-12,rtol=0):
            raise ValueError('Spatial coordinates/orientation mismatch.')

        # 3. One fixed SoS scale. Target outside bone is excluded by the loss.
        return dict(rf=torch.from_numpy(rf), geometry=torch.from_numpy(geometry.copy()),
                    valid=torch.from_numpy(valid.copy()), mask=torch.from_numpy(mask[None].copy()),
                    target=torch.from_numpy(((target-2500)/1000)[None].copy()),
                    sample_id=int(d['sample_id']),subject_id=int(d['subject_id']),
                    x_m=torch.from_numpy(x.copy()),y_m=torch.from_numpy(y.copy()))
