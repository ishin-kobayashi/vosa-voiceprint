"""Build SpatialNetFusion constants from the FP32 graph and the shared layout."""
import numpy as np

W = 5 << 26
HEADER = 2232


def digits(values):
    residual = values.astype('d')
    out = np.zeros((len(values), 16), dtype='<f2')
    for col, exponent in enumerate((0, 10, 14)):
        out[:, col] = residual * 2.**exponent
        residual -= out[:, col].astype('d') * 2.**(-exponent)
    if not np.isfinite(out).all() or np.max(abs(residual)) >= 1e-8:
        raise ValueError("Cannot encode bias")
    return out


def recurrent(index, weight, bias, projection, offset):
    # Gate order matches the 22 prefetch addresses in spatial_net_fusion.cpp.
    n_if = 64 if index in (0, 10, 11, 13, 15) else 32
    n_go = 64 if index in (0, 10) else 32
    cols = digits(bias)
    native = cols[:, :3].astype('d') @ np.exp2([0., -10., -14.])
    axes = np.zeros((128, 16), dtype='<f2')
    axes[:, :3] = np.exp2([0., -10., -14.])
    mat = weight.view('<f2').copy()
    mat[:27648] /= n_if
    mat[27648:] /= n_go
    data = np.concatenate([mat[:9216], digits(1+native[:192]/n_if).ravel(),
                           mat[9216:27648], digits(1+native[192:]/n_go).ravel(),
                           mat[27648:], projection.view('<f2'), axes.ravel()])
    return np.concatenate([digits(offset).ravel().view('f'), offset, data.view('f')])


def extend(gates, ops, rw, rows):
    plan = np.fromfile('w.bin', '<f4')
    assert len(gates) == 22
    blocks = [plan]
    for i, addr in enumerate(sorted(gates)):
        j = addr - W + HEADER
        blocks.append(recurrent(i, *gates[addr], plan[j+27648:j+29952], plan[j-48:j]))

    def pack(a):
        k, n = a.shape
        return a.reshape(k//16, 16, n//16, 16).transpose(0, 2, 3, 1).astype('<f2').ravel().view('f')

    # Append low parts before scaling the high parts in place.
    for base in (337165096, 337162696):
        for j, off in enumerate((0, 9504, 23712, 42624, 66240, 94560)):
            k, n = (96, 48*(j+1)) if base == 337165096 else (48, 96)
            start = base + off//2 - W + HEADER
            high = plan[start:start+k*n//2].view('<f2')
            for row in ops:
                if row[0] != 1 or tuple(row[5:7]) != (k, n):
                    continue
                pos = row[3]-W
                a = rw[pos:pos+k*n].reshape(k, n)
                if pack(a).tobytes() == high.tobytes():
                    break
            else:
                raise ValueError((base, j))
            blocks.append(pack((a-a.astype('e').astype('f'))*1024))
            high *= 1024

    ids = iter(i for i, r in enumerate(ops) if r[0] == 2 and r[6] == 48)
    seen = set()
    for row in rows:
        if row[0] not in (21, 22, 23):
            continue
        j = next(ids)
        addr = int(row[3])
        if row[0] != 21 or addr >= 338066968 or addr in seen:
            continue
        seen.add(addr)
        pos, g = ops[j+5, 3]-W, ops[j, 3]-W
        a = rw[pos:pos+11520].reshape(240, 48).copy()
        a *= np.tile(rw[g:g+48], 5)[:, None]
        blocks.append(pack((a-a.astype('e').astype('f'))*1024))
    assert len(seen) == 10
    np.concatenate(blocks).tofile('w.bin')
