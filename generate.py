"""Generate exact floating-point observations on demand and measure raw decoding."""
import csv, string, hashlib
import numpy as np
import qrcode, zxingcpp
from scipy.ndimage import gaussian_filter

SEED = 1762026
SIGMA = [2, 2.5, 3, 3.5, 4]
ETA = [0, .02, .04, .06]

def messages():
    rng = np.random.default_rng(SEED)
    alphabet = list(string.ascii_uppercase + string.digits)
    codes = [''.join(rng.choice(alphabet,12)) for _ in range(100)]
    assert len(set(codes)) == 100
    return codes

def clean(msg):
    qr = qrcode.QRCode(version=1, error_correction=qrcode.constants.ERROR_CORRECT_M, border=4)
    qr.add_data(msg)
    qr.make(fit=False)
    return np.kron(1.-np.array(qr.get_matrix()),np.ones((6,6)))

def decode(x):
    pixels = np.rint(255*np.clip(x,0,1)).astype('uint8')
    hit = zxingcpp.read_barcode(pixels,formats=zxingcpp.BarcodeFormat.QRCode)
    return hit.text if hit else ''

def cases(i,x):
    for j,s in enumerate(SIGMA):
        blurred = gaussian_filter(x,s,mode='wrap')
        for l,eta in enumerate(ETA):
            noise = np.random.default_rng([SEED,i,j,l]).normal(0,eta,x.shape)
            yield j,l,blurred+noise

def run():
    codes = messages()
    images = np.stack([clean(m) for m in codes])
    assert images.shape == (100,174,174)
    assert all(decode(x)==m for x,m in zip(images,codes))
    # Store binary originals and regenerate noisy inputs from seeds to save space.
    np.savez_compressed('originals.npz',images=images.astype('uint8'),messages=codes)
    counts = np.zeros((5,4),int)
    with open('cases.csv','w',newline='') as f:
        w = csv.writer(f)
        w.writerow('i message j l sigma eta decoded correct mse sha256_float64_le'.split())
        for i,x in enumerate(images):
            for j,l,b in cases(i,x):
                assert np.isfinite(b).all()
                result = decode(b)
                ok = int(result==codes[i])
                counts[j,l] += ok
                w.writerow([i,codes[i],j,l,SIGMA[j],ETA[l],result,ok,
                            np.mean((np.clip(b,0,1)-x)**2),hashlib.sha256(b.astype('<f8').tobytes()).hexdigest()])
    print(counts,counts.sum())
    return counts

if __name__=='__main__':
    run()
