"""Run python qr_pilot.py to reproduce the Phase 1 feasibility check.
Tested with numpy==2.3.5 scipy==1.17.0 qrcode==8.2 zxing-cpp==3.2.2
This separate pilot uses MATH176-0 through MATH176-9.
"""
import csv
import numpy as np
import qrcode
import zxingcpp
from scipy.ndimage import gaussian_filter
from scipy.fft import rfft2, irfft2

steps = [0, 1, 5, 10, 20, 50, 100, 200]

def decode(x):
    img = np.rint(255*np.clip(x, 0, 1)).astype('uint8')
    result = zxingcpp.read_barcode(img, formats=zxingcpp.BarcodeFormat.QRCode)
    return result.text if result else ''

def pilot():
    rows = []
    for i in range(10):
        msg = f'MATH176-{i}'
        qr = qrcode.QRCode(version=1, error_correction=qrcode.constants.ERROR_CORRECT_M, border=4)
        qr.add_data(msg)
        qr.make(fit=False)
        x = np.kron(1.-np.array(qr.get_matrix()), np.ones((6, 6)))
        assert decode(x) == msg
        for j, sigma in enumerate([2, 2.5, 3, 3.5, 4]):
            def blur(a):
                return gaussian_filter(a, sigma, mode='wrap')
            impulse = np.zeros_like(x)
            impulse[0, 0] = 1
            h = rfft2(blur(impulse)).real
            b = blur(x) + np.random.default_rng([176, i, j]).normal(0, .04, x.shape)
            # Periodic Gaussian convolution is symmetric. Sum the Landweber
            # updates in Fourier space for step size 1 and initial image b.
            B = rfft2(b)
            def restore(k):
                gain = np.zeros_like(h)
                np.divide(-np.expm1(k*np.log1p(-np.minimum(h*h, 1-1e-15))), h,
                          out=gain, where=h!=0)
                return irfft2(B*(1+(1-h)*gain))
            direct = b.copy()
            for _ in range(5):
                direct += blur(b-blur(direct))
            np.testing.assert_allclose(restore(5), direct, atol=1e-10)
            for k in steps:
                y = restore(k)
                rows.append(dict(message=msg, sigma=sigma, k=k, success=int(decode(y)==msg),
                                 mse=np.mean((x-np.clip(y,0,1))**2)))
    with open('pilot.csv','w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print('sigma', steps)
    for sigma in sorted({r['sigma'] for r in rows}):
        print(sigma,[sum(r['success'] for r in rows if r['sigma']==sigma and r['k']==k) for k in steps])
    pairs = [[r for r in rows if r['message']==m and r['sigma']==s]
             for m,s in sorted({(r['message'],r['sigma']) for r in rows})]
    recovered = [p for p in pairs if not p[0]['success'] and any(r['success'] for r in p)]
    print('Recovered, earlier than minimum MSE:',len(recovered),
          sum(next(r['k'] for r in p if r['success']) < min(p,key=lambda r:r['mse'])['k'] for p in recovered))

if __name__ == '__main__':
    pilot()
