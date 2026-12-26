"""ros_sim.py - simulated building, robot run, laser scans and odometry for the ROS 2 baselines (numpy only)."""
import heapq

import numpy as np

W, H, RES = 21.0, 14.0, 0.05


def building(rng):
    """3 x 2 rooms with random doors and boxes. Returns boxes N x 4 (x0, y0, x1, y1) and the room centres."""
    t, b = 0.1, [(0, 0, W, 0.1), (0, H - 0.1, W, H), (0, 0, 0.1, H), (W - 0.1, 0, W, H)]
    door = lambda lo, hi: rng.uniform(lo + 1.0, hi - 2.4)
    X = [0.0, rng.uniform(5.8, 7.6), rng.uniform(13.0, 15.2), W]                 # unequal rooms: equal ones look alike
    Y = [0.0, rng.uniform(6.0, 8.0), H]
    for x in X[1:3]:
        for y0, y1 in zip(Y, Y[1:]):
            d = door(y0, y1)
            b += [(x - t, y0, x + t, d), (x - t, d + 1.4, x + t, y1)]
    for x0, x1 in zip(X, X[1:]):
        d = door(x0, x1)
        b += [(x0, Y[1] - t, d, Y[1] + t), (d + 1.4, Y[1] - t, x1, Y[1] + t)]
    mid = [((x0 + x1) / 2, (y0 + y1) / 2) for x0, x1 in zip(X, X[1:]) for y0, y1 in zip(Y, Y[1:])]
    for mx, my in mid:
        for _ in range(2):
            w, h = rng.uniform(0.4, 1.4, 2)
            cx, cy = (m + rng.choice([-1, 1]) * rng.uniform(1.3, 2.4) for m in (mx, my))
            b.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return np.array(b), mid


def grid(boxes, grow=0.0, res=RES):
    g = np.zeros((int(round(H / res)), int(round(W / res))), bool)
    yy, xx = (np.indices(g.shape) + 0.5) * res
    for x0, y0, x1, y1 in boxes:
        dx, dy = np.maximum(np.maximum(x0 - xx, xx - x1), 0), np.maximum(np.maximum(y0 - yy, yy - y1), 0)
        g |= dx ** 2 + dy ** 2 <= grow ** 2
    return g


def route(g, a, b, res):
    s, t = (tuple(int(v / res) for v in (p[1], p[0])) for p in (a, b))
    q, best, par = [(0.0, s)], {s: 0.0}, {s: None}
    while q:
        f, u = heapq.heappop(q)
        if u == t:
            p = [u]
            while par[p[-1]] is not None:
                p.append(par[p[-1]])
            return [((c + 0.5) * res, (r + 0.5) * res) for r, c in p[::-1]]
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            v = (u[0] + dr, u[1] + dc)
            if not (0 <= v[0] < g.shape[0] and 0 <= v[1] < g.shape[1]) or g[v]:
                continue
            c = best[u] + (dr * dr + dc * dc) ** 0.5
            if c < best.get(v, 1e9) - 1e-9:
                best[v], par[v] = c, u
                heapq.heappush(q, (c + ((v[0] - t[0]) ** 2 + (v[1] - t[1]) ** 2) ** 0.5, v))
    return None


def scan(boxes, pose, n=360, rmax=12.0):
    """Exact ray casting against axis-aligned boxes."""
    a = pose[2] + np.arange(n) * 2 * np.pi / n - np.pi
    d = np.stack([np.cos(a), np.sin(a)], 1)
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    lo = (boxes[None, :, :2] - pose[:2]) / d[:, None]
    hi = (boxes[None, :, 2:] - pose[:2]) / d[:, None]
    t0, t1 = np.minimum(lo, hi).max(2), np.maximum(lo, hi).min(2)
    r = np.where((t0 < t1) & (t0 > 0), t0, np.inf).min(1)
    return np.where(r < rmax, r, np.inf)


def make_run(rng, dt=0.05, scan_every=2, vmax=0.6):
    """Tour through all rooms and back. dict: boxes, truth N x 3, odom N x 3 (own frame), scans, scan_idx."""
    while True:
        boxes, rooms = building(rng)
        g = grid(boxes, 0.35, 0.1)
        order = [rooms[k] for k in (0, 2, 4, 5, 3, 1, 0, 2)]                     # loop closure at the end
        if any(g[int(y / 0.1), int(x / 0.1)] for x, y in rooms):
            continue
        legs = [route(g, a, b, 0.1) for a, b in zip(order, order[1:])]
        if all(legs):
            break
    path = np.array([p for leg in legs for p in leg])
    p = np.array([*path[0], np.arctan2(*(path[5] - path[0])[::-1])])
    o = np.zeros(3)
    kv, kw = 1 + rng.normal(0, 0.02), 1 + rng.normal(0, 0.02)
    bw = rng.normal(0, 0.003)
    T, O, S, I, i, v = [], [], [], [], 0, 0.0
    while i < len(path) - 1 and len(T) < 20000:
        while i < len(path) - 1 and np.linalg.norm(path[i] - p[:2]) < 0.4:
            i += 1
        e = np.arctan2(path[i][1] - p[1], path[i][0] - p[0]) - p[2]
        e = np.arctan2(np.sin(e), np.cos(e))
        w = np.clip(2.5 * e, -0.9, 0.9)
        v += np.clip(vmax * max(0.0, np.cos(e)) ** 2 - v, -0.05, 0.05)
        if len(T) % scan_every == 0:
            r = scan(boxes, p)
            S.append(np.where(np.isfinite(r), r + rng.normal(0, 0.01, r.shape), np.inf))
            I.append(len(T))
        T.append(p.copy()), O.append(o.copy())
        for q, vv, ww in ((p, v, w), (o, v * kv * (1 + rng.normal(0, 0.05)),
                                      w * kw + (bw + rng.normal(0, 0.03)) * (v > 0.05))):
            q[0] += vv * dt * np.cos(q[2] + ww * dt / 2)
            q[1] += vv * dt * np.sin(q[2] + ww * dt / 2)
            q[2] += ww * dt
    return dict(boxes=boxes, truth=np.array(T), odom=np.array(O), scans=np.array(S, np.float32), idx=np.array(I), dt=dt)


def compose(a, b):
    """SE(2) product, a and b (..., 3)."""
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    return np.stack([a[..., 0] + c * b[..., 0] - s * b[..., 1], a[..., 1] + s * b[..., 0] + c * b[..., 1],
                     a[..., 2] + b[..., 2]], -1)


def inverse(a):
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    return np.stack([-c * a[..., 0] - s * a[..., 1], s * a[..., 0] - c * a[..., 1], -a[..., 2]], -1)


def write_map(boxes, folder):
    g = grid(boxes)
    img = np.where(g, 0, 254).astype(np.uint8)[::-1]
    (folder / "map.pgm").write_bytes(b"P5\n%d %d\n255\n" % (img.shape[1], img.shape[0]) + img.tobytes())
    (folder / "map.yaml").write_text(f"image: {folder / 'map.pgm'}\nmode: trinary\nresolution: {RES}\norigin: [0.0, 0.0, "
                                     "0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
