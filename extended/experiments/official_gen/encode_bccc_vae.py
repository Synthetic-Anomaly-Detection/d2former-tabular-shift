"""Finish the official TabSyn VAE stage for bccc_off: the trained encoder (tabsyn/vae/ckpt/bccc_off/encoder.pt)
was saved, but the official code encoded all training rows in one batch and ran out of GPU memory.
This reproduces exactly the official encoding step (same preprocess(), same Encoder_model and constants as
tabsyn/vae/main.py) in mini-batches and writes train_z.npy, so the latent-diffusion stage can continue.
Run from the tabsyn repo root."""
import json, sys, numpy as np, torch
sys.path.insert(0, '.')
from tabsyn.vae.model import Encoder_model
from utils_train import preprocess
NUM_LAYERS, D_TOKEN, N_HEAD, FACTOR = 2, 4, 1, 32          # constants of tabsyn/vae/main.py
name = 'bccc_off'; dev = 'cuda'
info = json.load(open(f'data/{name}/info.json'))
X_num, X_cat, categories, d_numerical = preprocess(f'data/{name}', task_type=info['task_type'])
Xn = torch.tensor(X_num[0]).float(); Xc = torch.tensor(X_cat[0])
enc = Encoder_model(NUM_LAYERS, d_numerical, categories, D_TOKEN, n_head=N_HEAD, factor=FACTOR).to(dev)
enc.load_state_dict(torch.load(f'tabsyn/vae/ckpt/{name}/encoder.pt', map_location=dev)); enc.eval()
out = []
with torch.no_grad():
    for i in range(0, len(Xn), 2048):
        out.append(enc(Xn[i:i+2048].to(dev), Xc[i:i+2048].to(dev)).cpu().numpy())
z = np.concatenate(out); np.save(f'tabsyn/vae/ckpt/{name}/train_z.npy', z); print('train_z', z.shape)
