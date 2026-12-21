"""Evaluate one chosen checkpoint. Validation is the default; test is opt-in."""
# %% 1. Editable settings
from pathlib import Path
from datetime import datetime
import hashlib
import json
import torch
from torch.utils.data import DataLoader
from dataset import SkullDataset
from training_tools import read_split,evaluate_loader,write_csv,source_signature
from model import AttentionModel

FOLDER=Path(__file__).resolve().parent
CHECKPOINT=FOLDER.parent/'best.pt'
EVALUATION_SPLIT='val'                # Change to 'test' ONLY after model selection.
ALLOW_FINAL_TEST=False                # Must also be True to evaluate test.
SAVE_PREVIEWS=3                       # PNG + prediction MAT for first 3 samples.


def main():
    # %% 2. Load the run's frozen split, not a newly generated split
    if CHECKPOINT is None: raise ValueError('Set CHECKPOINT to your chosen best.pt file.')
    if EVALUATION_SPLIT not in ['val','test']: raise ValueError('Choose val or test.')
    if EVALUATION_SPLIT=='test' and not ALLOW_FINAL_TEST:
        raise ValueError('Final test is disabled. Select a model using validation first.')
    torch.set_num_threads(4)
    checkpoint=Path(CHECKPOINT)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)  # Trusted local checkpoint.
    assert state['settings']['code_sha256']==source_signature(FOLDER), 'Model/reader code changed; use the saved run/code copy.'
    rows,info=read_split(checkpoint.parent)
    assert state['manifest_sha256']==info['manifest_sha256']
    assert state['settings']['model']==AttentionModel.__name__, 'Wrong model folder.'
    selected=[r for r in rows if r['split']==EVALUATION_SPLIT]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_bf16=state['settings']['use_bf16']
    if use_bf16 and (device.type!='cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('This run used BF16; evaluate on a compatible CUDA GPU.')
    data=SkullDataset(selected,info['data_folder'],info['signature'])
    loader=DataLoader(data,batch_size=1,shuffle=False,num_workers=0,
                      generator=torch.Generator().manual_seed(43))
    model=AttentionModel().to(device)
    model.load_state_dict(state['model'])
    output=checkpoint.parent/f'evaluation_{EVALUATION_SPLIT}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    output.mkdir(exist_ok=False)

    # %% 3. Save per-skull/per-subject metrics and physically labeled previews
    summary,sample_rows,subject_rows=evaluate_loader(model,loader,device,use_bf16,selected,output,SAVE_PREVIEWS)
    write_csv(output/'samples.csv',sample_rows)
    write_csv(output/'subjects.csv',subject_rows)
    report=dict(checkpoint=str(checkpoint),epoch=state['epoch'],split=EVALUATION_SPLIT,
                manifest_sha256=info['manifest_sha256'],metrics=summary)
    (output/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    print('Saved:',output)


if __name__=='__main__':
    main()
