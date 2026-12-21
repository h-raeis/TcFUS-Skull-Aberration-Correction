"""Small explicit calculations used by train.py and evaluate.py."""
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import torch
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import savemat


def source_signature(folder):
    # Catch accidental model/reader edits when resuming or evaluating a checkpoint.
    digest=hashlib.sha256()
    for name in ['model.py','common_layers.py','dataset.py','training_tools.py']:
        digest.update(name.encode())
        digest.update((Path(folder)/name).read_bytes())
    return digest.hexdigest()


def read_split(split_folder):
    folder=Path(split_folder)
    info=json.loads((folder/'split_info.json').read_text())
    digest=hashlib.sha256((folder/'manifest.csv').read_bytes()).hexdigest()
    if digest!=info['manifest_sha256']:
        raise ValueError('The frozen split manifest changed.')
    with (folder/'manifest.csv').open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    groups={part:{int(r['subject_id']) for r in rows if r['split']==part} for part in ['train','val','test']}
    assert not groups['train']&groups['val'] and not groups['train']&groups['test'] and not groups['val']&groups['test']
    assert len({r['sample_id'] for r in rows})==len(rows)
    root = next(parent for parent in folder.resolve().parents
                if (parent / 'model' / 'reference_run').is_dir())
    info['data_folder'] = str(root / info['data_folder'])
    return rows,info


def to_device(batch,device):
    # IDs and axes stay on CPU; only the five model/loss inputs go to the GPU.
    return {k:batch[k].to(device) for k in ['rf','geometry','valid','mask','target']}


def bone_mae(prediction,target,mask):
    # One loss per skull, then equal average across skulls. Background has no vote.
    counts=mask.sum((1,2,3))
    if (counts==0).any():
        raise ValueError('Cannot calculate bone loss for an empty mask.')
    return ((prediction-target).abs()*mask).sum((1,2,3))/counts


def precision_context(device,use_bf16):
    return torch.autocast('cuda',dtype=torch.bfloat16) if use_bf16 else nullcontext()


def summarize(records):
    # Each subject receives equal weight, regardless of the number of slices.
    subjects=defaultdict(list)
    for row in records:
        subjects[row['subject_id']].append(row)
    subject_rows=[]
    for subject,values in sorted(subjects.items()):
        mae=float(np.mean([r['mae_m_s'] for r in values]))
        mse=float(np.mean([r['mse_m2_s2'] for r in values]))
        subject_rows.append(dict(subject_id=subject,
                                 samples=len(values),mae_m_s=mae,rmse_m_s=float(np.sqrt(mse)),mse_m2_s2=mse))
    summary = {"overall": {
        "subjects": len(subject_rows),
        "samples": len(records),
        "mae_m_s": float(np.mean([row["mae_m_s"] for row in subject_rows])),
        "rmse_m_s": float(np.sqrt(np.mean([row["mse_m2_s2"] for row in subject_rows]))),
    }}
    return summary,subject_rows


def write_csv(file,rows):
    if not rows:
        return
    with Path(file).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_history(history,file):
    fig,ax=plt.subplots(figsize=(7,4))
    epochs=[r['epoch'] for r in history]
    ax.plot(epochs,[r['train_mae_m_s'] for r in history],label='Training: skull average')
    ax.plot(epochs,[r['val_mae_m_s'] for r in history],label='Validation: subject average')
    ax.set(xlabel='Epoch',ylabel='Bone MAE (m/s)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(file,dpi=140)
    plt.close(fig)


def save_preview(batch,prediction,file):
    # Input arrays are [X,Y]. Transpose ONLY for plotting x horizontally, y vertically.
    mask=batch['mask'][0,0].cpu().numpy().astype(bool)
    target=batch['target'][0,0].cpu().numpy()*1000+2500
    predicted=prediction[0,0].float().cpu().numpy()*1000+2500
    target=np.where(mask,target,np.nan)
    predicted=np.where(mask,predicted,np.nan)
    x=batch['x_m'][0].numpy()*1000
    y=batch['y_m'][0].numpy()*1000
    dx=x[1]-x[0]
    dy=y[1]-y[0]
    extent=[x[0]-dx/2,x[-1]+dx/2,y[0]-dy/2,y[-1]+dy/2]
    lo=float(np.nanmin(target))
    hi=float(np.nanmax(target))
    if hi<=lo: hi=lo+1
    fig,axes=plt.subplots(1,4,figsize=(14,4))
    maps=[mask,target,predicted,np.abs(predicted-target)]
    titles=['Input skull mask','Target SoS (m/s)','Predicted SoS (m/s)','Absolute error (m/s)']
    for i,(ax,image,title) in enumerate(zip(axes,maps,titles)):
        kwargs=dict(vmin=lo,vmax=hi) if i in [1,2] else {}
        im=ax.imshow(image.T,origin='lower',extent=extent,**kwargs)
        ax.set(title=title,xlabel='x (mm)',ylabel='y (mm)')
        fig.colorbar(im,ax=ax,shrink=0.7)
    fig.tight_layout()
    fig.savefig(file,dpi=150)
    plt.close(fig)
    savemat(Path(file).with_suffix('.mat'),dict(predicted_sos_m_s=predicted,
        skull_mask=mask,x_m=x/1000,y_m=y/1000,sample_id=int(batch['sample_id'][0]),
        subject_id=int(batch['subject_id'][0])))


@torch.no_grad()
def evaluate_loader(model,loader,device,use_bf16,rows,output_folder=None,preview_count=0):
    model.eval()
    records=[]
    for batch in tqdm(loader,desc='Evaluating',leave=False):
        data=to_device(batch,device)
        with precision_context(device,use_bf16):
            prediction=model(data['rf'],data['geometry'],data['valid'],data['mask'])
        prediction=prediction.float()
        counts=data['mask'].sum((1,2,3))
        mae=bone_mae(prediction,data['target'],data['mask'])*1000
        mse=(((prediction-data['target'])*1000).square()*data['mask']).sum((1,2,3))/counts
        if not torch.isfinite(mae).all() or not torch.isfinite(mse).all():
            raise ValueError('Nonfinite validation/evaluation metrics.')
        for j in range(len(mae)):
            sample=int(batch['sample_id'][j])
            subject=int(batch['subject_id'][j])
            records.append(dict(sample_id=sample,subject_id=subject,
                                mae_m_s=float(mae[j]),mse_m2_s2=float(mse[j]),rmse_m_s=float(mse[j].sqrt())))
        # Evaluation uses batch size 1 so each saved file is one clearly named skull.
        if output_folder is not None and len(records)<=preview_count:
            save_preview(batch,prediction,Path(output_folder)/f"sample_{int(batch['sample_id'][0]):04d}.png")
    summary,subject_rows=summarize(records)
    return summary,records,subject_rows
