"""Readable training loop. Run this file manually; it never evaluates test data."""
# %% 1. Editable settings
from pathlib import Path
import csv
import json
import random
import shutil
from datetime import datetime
import numpy as np
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import SkullDataset
from training_tools import (read_split,to_device,bone_mae,precision_context,
                            evaluate_loader,write_csv,plot_history,source_signature)
from model import AttentionModel

FOLDER=Path(__file__).resolve().parent
SPLIT_FOLDER=FOLDER.parent
EPOCHS=50  # Number of epochs completed in the reference run.
BATCH_SIZE=1
LEARNING_RATE=0.001
WEIGHT_DECAY=0.0001
PATIENCE=20
SEED=42
NUM_WORKERS=0                      # Easy Windows debugging; increase later if needed.
USE_BF16=False                     # Optional GPU mixed precision.
RUNS_FOLDER=FOLDER/'runs'
RUN_LABEL='training'
RESUME_CHECKPOINT=None
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'


def main():
    # %% 2. Reproducible split, random seeds, and data loading
    torch.set_num_threads(4)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True,warn_only=True)  # CUDA pooling may vary in last digits.
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device=torch.device(DEVICE)
    if USE_BF16 and (device.type!='cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('BF16 requires a supported CUDA GPU.')
    rows,info=read_split(SPLIT_FOLDER)
    train_rows=[r for r in rows if r['split']=='train']
    val_rows=[r for r in rows if r['split']=='val']
    # No test dataset or test DataLoader is constructed here.
    train_data=SkullDataset(train_rows,info['data_folder'],info['signature'])
    val_data=SkullDataset(val_rows,info['data_folder'],info['signature'])
    order_generator=torch.Generator().manual_seed(SEED)  # Independent of model initialization.
    train_loader=DataLoader(train_data,batch_size=BATCH_SIZE,shuffle=True,
                            num_workers=NUM_WORKERS,generator=order_generator)
    val_loader=DataLoader(val_data,batch_size=1,shuffle=False,num_workers=NUM_WORKERS,
                          generator=torch.Generator().manual_seed(SEED+1))
    model=AttentionModel().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE,weight_decay=WEIGHT_DECAY)
    settings=dict(epochs=EPOCHS,batch_size=BATCH_SIZE,learning_rate=LEARNING_RATE,
                  weight_decay=WEIGHT_DECAY,patience=PATIENCE,seed=SEED,
                  num_workers=NUM_WORKERS,use_bf16=USE_BF16,device=DEVICE,
                  target_center=2500,target_scale=1000,coordinate_scale_m=0.11,
                  model=AttentionModel.__name__,torch_version=str(torch.__version__),run_label=RUN_LABEL,
                  code_sha256=source_signature(FOLDER))
    run=Path(RUNS_FOLDER)/(RUN_LABEL+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True,exist_ok=False)
    (run/'settings.json').write_text(json.dumps(settings,indent=2))
    shutil.copy2(SPLIT_FOLDER/'manifest.csv',run/'manifest.csv')
    shutil.copy2(SPLIT_FOLDER/'split_info.json',run/'split_info.json')
    code=run/'code'
    code.mkdir()
    for name in ['model.py','common_layers.py','dataset.py','train.py','training_tools.py','evaluate.py']:
        shutil.copy2(FOLDER/name,code/name)
    print('Run folder:',run,flush=True)
    print('Parameters:',sum(p.numel() for p in model.parameters()))
    history=[]
    best=float('inf')
    bad_epochs=0
    first_epoch=1

    # %% 3. Optional resume (only load checkpoints you created and trust)
    if RESUME_CHECKPOINT is not None:
        old=torch.load(RESUME_CHECKPOINT,map_location='cpu',weights_only=False)
        assert old['manifest_sha256']==info['manifest_sha256'], 'Resume split changed.'
        for key in settings:
            if key not in ['epochs','device','torch_version']:
                assert old['settings'][key]==settings[key], f'Resume setting changed: {key}'
        assert EPOCHS>old['epoch'], 'Increase EPOCHS to continue this run.'
        best_file=Path(RESUME_CHECKPOINT).parent/'best.pt'
        best_saved=torch.load(best_file,map_location='cpu',weights_only=False)
        assert best_saved['best']==old['best'], 'Best checkpoint and resume point differ.'
        shutil.copy2(best_file,run/'best.pt')
        model.load_state_dict(old['model'])
        optimizer.load_state_dict(old['optimizer'])
        first_epoch=old['epoch']+1
        best=old['best']
        bad_epochs=old['bad_epochs']
        history=old['history']
        random.setstate(old['python_rng'])
        np.random.set_state(old['numpy_rng'])
        torch.set_rng_state(old['torch_rng'])
        if torch.cuda.is_available() and old['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(old['cuda_rng'])
        order_generator.set_state(old['order_rng'])

    # %% 4. Train on skulls; choose checkpoints using validation subjects
    for epoch in range(first_epoch,EPOCHS+1):
        model.train()
        train_sum=0.0
        train_count=0
        for batch in tqdm(train_loader,desc=f'Epoch {epoch}/{EPOCHS}'):
            data=to_device(batch,device)
            optimizer.zero_grad(set_to_none=True)
            with precision_context(device,USE_BF16):
                prediction=model(data['rf'],data['geometry'],data['valid'],data['mask'])
                errors=bone_mae(prediction.float(),data['target'],data['mask'])
                loss=errors.mean()
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss.')
            loss.backward()
            optimizer.step()
            train_sum+=float(errors.detach().sum())*1000
            train_count+=len(errors)
        summary,_,_=evaluate_loader(model,val_loader,device,USE_BF16,val_rows)
        val_mae=summary['overall']['mae_m_s']
        improved=val_mae<best
        if improved:
            best=val_mae
            bad_epochs=0
        else: bad_epochs+=1
        history.append(dict(epoch=epoch,train_mae_m_s=train_sum/train_count,val_mae_m_s=val_mae,
                            val_rmse_m_s=summary['overall']['rmse_m_s']))

        # %% 5. Save model, optimizer and RNG states for an epoch-boundary resume
        state=dict(epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),
                   best=best,bad_epochs=bad_epochs,history=history,settings=settings,
                   manifest_sha256=info['manifest_sha256'],
                   python_rng=random.getstate(),numpy_rng=np.random.get_state(),
                   torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                   order_rng=order_generator.get_state())
        temporary=run/'last.partial.pt'
        torch.save(state,temporary)
        temporary.replace(run/'last.pt')
        if improved:
            # Keep optimizer and random states in last.pt for resuming only.
            keys = ('model', 'settings', 'epoch', 'manifest_sha256', 'best')
            torch.save({key: state[key] for key in keys}, run/'best.partial.pt')
            (run/'best.partial.pt').replace(run/'best.pt')
        write_csv(run/'metrics.csv',history)
        plot_history(history,run/'loss_curves.png')
        print(f'Epoch {epoch}: training {history[-1]["train_mae_m_s"]:.2f}, '
              f'validation {val_mae:.2f}, best {best:.2f} m/s',flush=True)
        if bad_epochs>=PATIENCE:
            print('Early stopping: no validation improvement.')
            break
    print('Finished. Evaluate best.pt on validation; leave test untouched until model selection.')
    return run


if __name__=='__main__':
    main()
