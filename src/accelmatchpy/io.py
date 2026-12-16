"""Read PEER AT2 acceleration records in units of g; return SI arrays."""
from pathlib import Path
import re
import numpy as np

_G = 9.80665
_NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?'


def read_at2(source):
    """Read path or binary/text file-like object; return (time_s, acceleration_m_s2, dt_s).

    Supports PEER acceleration AT2 files explicitly labelled in units of g,
    with NPTS/DT in modern key=value or older two-column format. Rejects
    missing/extra samples, missing units, and nonfinite values.
    """
    raw = source.read() if hasattr(source,'read') else Path(source).read_bytes()
    try:
        text = raw.decode('ascii') if isinstance(raw,bytes) else raw
    except UnicodeError as e:
        raise ValueError('AT2 must be ASCII text') from e
    lines = text.splitlines()
    if len(lines)<5 or not re.search(r'\bUNITS\s+OF\s+G\b',lines[2],re.I):
        raise ValueError('Expected AT2 acceleration explicitly in units of g')
    header=lines[3]
    n=re.search(r'\bNPTS\s*=\s*(\d+)',header,re.I)
    h=re.search(r'\bDT\s*=\s*('+_NUMBER+')',header,re.I)
    if n and h:
        n,dt=int(n.group(1)),float(h.group(1).upper().replace('D','E'))
    else:
        m=re.fullmatch(r'\s*(\d+)\s+('+_NUMBER+r')\s+NPTS\s*,\s*DT\s*',header,re.I)
        if not m: raise ValueError('Missing NPTS/DT header')
        n,dt=int(m.group(1)),float(m.group(2).upper().replace('D','E'))
    if n<2 or n>5_000_000 or not np.isfinite(dt) or dt<=0 or not np.isfinite((n-1)*dt):
        raise ValueError('Invalid AT2 length or time step')
    tokens=' '.join(lines[4:]).split()
    if len(tokens)!=n: raise ValueError(f'Expected {n} samples, got {len(tokens)}')
    if not all(re.fullmatch(_NUMBER,t) for t in tokens): raise ValueError('Invalid numeric AT2 sample')
    a=np.array([float(t.upper().replace('D','E')) for t in tokens])*_G
    if not np.all(np.isfinite(a)): raise ValueError('Nonfinite AT2 acceleration')
    return np.arange(n)*dt,a,dt
