"""Optional visual export from the stored binary originals."""
from pathlib import Path
import numpy as np
from PIL import Image
from generate import decode
folder=Path('originals')
folder.mkdir(exist_ok=True)
data=np.load('originals.npz')
for i,(x,text) in enumerate(zip(data['images'],data['messages'])):
    file=folder/f'{i:03d}_{text}.png'
    Image.fromarray(x*255).save(file)
    with Image.open(file) as im:
        assert decode(np.asarray(im)/255.)==text
