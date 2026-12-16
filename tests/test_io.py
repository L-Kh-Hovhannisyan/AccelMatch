from io import BytesIO, StringIO
import numpy as np
import pytest
from accelmatchpy import read_at2

@pytest.mark.parametrize('header',['3 0.01 NPTS, DT','NPTS= 3, DT= .01 SEC','NPTS=3, DT=1.0D-2 SEC'])
def test_at2(header,tmp_path):
    b=f'PEER\nEvent\nACCELERATION TIME HISTORY IN UNITS OF G\n{header}\n1 -2 3e-1\n'
    p=tmp_path/'a.AT2';p.write_text(b)
    for src in (p,StringIO(b),BytesIO(b.encode())):
        t,a,dt=read_at2(src)
        np.testing.assert_allclose(t,[0,.01,.02]);np.testing.assert_allclose(a,9.80665*np.array([1,-2,.3]));assert dt==.01

@pytest.mark.parametrize('units,header,body',[('CM/S2','3 .01 NPTS, DT','1 2 3'),('G','3 .01 NPTS, DT','1 2'),('G','3 .01 NPTS, DT','1 2 3 4'),('G','3 .01 NPTS, DT','1 NaN 3'),('G','3 0 NPTS, DT','1 2 3'),('G','3 .01 NPTS, DT','1 2 3x')])
def test_bad(units,header,body):
    with pytest.raises(ValueError):read_at2(StringIO(f'PEER\nEvent\nACCELERATION TIME HISTORY IN UNITS OF {units}\n{header}\n{body}'))
