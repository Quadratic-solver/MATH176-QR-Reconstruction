# Early stopping in QR reconstruction
Extract all files together. Use Python 3.12 in the project directory. The notebook QR_Experiment.ipynb runs these scripts in sequence. For a command-line run use

```
python -m pip install -r requirements.txt
python generate.py
python experiment.py
python figures.py
```

The last command also creates summary.csv. To inspect the supplied results immediately, run only the last command after installing dependencies. A full run overwrites generated data, results and figures. A few minutes may be needed. The four parallel workers can be reduced in experiment.py on smaller machines.

## Methods
Set u(0) = b, the noisy blurred image. One Landweber step adds Aᵀ(b − Au) to u. The periodic Gaussian blur A is symmetric with spectral norm 1, so a step of 1 is in the stability interval (0,2). FFTs diagonalize periodic convolution. Thus each Fourier coefficient U is updated as U + h(B − hU), where h is the real Fourier multiplier of the Gaussian kernel. No matrix inversion is required. verify() checks all eight checkpoints against spatial Gaussian filtering at all blur widths for message 0 with noise 0.04. Tolerance is 1e-10 in absolute pixel intensity.

Raw input and unsharp masking (2b − Ab) use the identical damaged image. Every hash and raw decoding outcome is checked against Phase 2. The known blur gives the reconstruction methods information that may be unavailable in a real photograph.

## Interpreting outputs
Each results.csv row is one case. Read columns and sharp encode 1 for an exact match, 0 for a wrong message and −1 for no read. MSE columns use clipped floating-point output. Stop is the first checkpoint returning any payload or 200 if none. A separate run continues through all checkpoints for comparison. Ties for minimum MSE use the earliest checkpoint. The gap is the iteration count at lowest sampled MSE minus that at first read, among initially unsuccessful cases correctly recovered by early stopping. This retrospective measure requires the reference image. The actual stopping rule never sees that reference.

early_s and fixed_s are wall seconds per input for stopping at first read vs decoding only after 200 updates. Both include transforms, iteration, pixel conversion and decoding. Both exclude generating the input and preparing the shared kernel. The early strategy attempts a scan at 0, 1, 5, 10, 20, 50, 100 and 200 until a read. The order of the two timed methods alternates. Timings are single paired runs under concurrent load and will vary by machine. The full checkpoint survey is outside these timers.

## Dataset
Each row in cases.csv identifies one raw test input. Indices i (payload), j (Gaussian blur width in pixels) and l (noise standard deviation on a 0–1 scale) start at zero. The seed sequence is [1762026,i,j,l]. The same 100 messages recur across conditions. Blank decoded fields indicate no read. Correct requires an exact match. MSE includes the border and uses clipped floating-point values before 8-bit rounding.

The 100 original images are stored as binary uint8 arrays (0 black, 1 white). To avoid distributing about 484 MB of floating-point data, reconstruct observations as needed. Never pass the uint8 originals directly to the Gaussian filter.
```python
import numpy as np
from generate import cases
data = np.load('originals.npz')
for i, x in enumerate(data['images'].astype(float)):
    for j, l, b in cases(i, x):
        # b is the unclipped observation for all methods
        pass
```
The SHA-256 column fingerprints the unclipped row-major little-endian float64 bytes. Floating-point libraries may differ across platforms. Blur uses SciPy gaussian_filter with periodic boundaries and default truncation. QR version 1, correction M, 6 pixels per module and 4 border modules. One software decoder is used. These results cover synthetic degradation only.

Software sources
- https://pypi.org/project/qrcode/
- https://pypi.org/project/zxing-cpp/
- https://numpy.org/
- https://scipy.org/

## Report checks and pilot
Running figures.py also runs analyze.py and report_checks.py. Table I is summary.csv (divide correct by 20 to obtain percentages). Table II is table_II.csv. See paired_checks.txt for within-case comparisons. The original timing results vary on rerun.
The separate 10-message pilot is in pilot/. Run it from that folder with python qr_pilot.py. It does not enter the 2,000-case analysis.
Optional: run python export_qr.py to view all 100 original images as separate PNG files in originals/. Their contents are random text, not links.
