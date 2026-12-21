"""MATLAB companion: infer selected samples using the chosen run's frozen code."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat, savemat
from torch.utils.data import DataLoader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('request', type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding='utf-8-sig'))
    checkpoint = Path(request['checkpoint']).resolve()
    sys.path.insert(0, str(checkpoint.parent / 'code'))
    from dataset import SkullDataset
    from training_tools import read_split, source_signature, precision_context
    import model as architecture

    torch.set_num_threads(4)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert state['settings']['code_sha256'] == source_signature(checkpoint.parent / 'code')
    rows, info = read_split(checkpoint.parent)
    assert state['manifest_sha256'] == info['manifest_sha256']
    assert request['split'] in ['train', 'val', 'test']
    assert request['split'] != 'test' or request['allow_final_test']
    ids = np.atleast_1d(request['sample_ids']).astype(int).tolist()
    selected = [r for r in rows if r['split'] == request['split'] and int(r['sample_id']) in ids]
    assert len(selected) == len(set(ids)), 'Samples must belong to the selected split.'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bf16 = state['settings']['use_bf16']
    assert not bf16 or (device.type == 'cuda' and torch.cuda.is_bf16_supported())
    network = getattr(architecture, state['settings']['model'])().to(device)
    network.load_state_dict(state['model'])
    network.eval()
    loader = DataLoader(SkullDataset(selected, info['data_folder'], info['signature']),
                        batch_size=1, shuffle=False, num_workers=0)
    output = Path(request['output_folder'])
    output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for batch in loader:
            with precision_context(device, bf16):
                prediction = network(*(batch[k].to(device) for k in ['rf', 'geometry', 'valid', 'mask']))
            sos = prediction[0, 0].float().cpu().numpy() * 1000 + 2500
            mask = batch['mask'][0, 0].numpy().astype(bool)
            sos[~mask] = np.nan
            sample_id = int(batch['sample_id'][0])
            file = output / f'prediction_{sample_id:04d}.mat'
            # Optional independent comparison with a previously exported preview.
            comparison = request.get('reference_prediction', '')
            if comparison:
                reference = loadmat(comparison, simplify_cells=True)
                assert int(reference['sample_id']) == sample_id
                np.testing.assert_allclose(sos, reference['predicted_sos_m_s'], rtol=1e-5, atol=0.01, equal_nan=True)
            savemat(file, dict(predicted_sos_m_s=sos, mask=mask,
                    x_m=batch['x_m'][0].numpy(), y_m=batch['y_m'][0].numpy(),
                    sample_id=sample_id, subject_id=int(batch['subject_id'][0]),
                    checkpoint=str(checkpoint), epoch=state['epoch'],
                    manifest_sha256=info['manifest_sha256']))
            print(f'Saved {file}', flush=True)


if __name__ == '__main__':
    main()
