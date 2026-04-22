import numpy as np

def render_points(P, W=256, H=256):
    # Background: White
    img = np.ones((H, W, 3), dtype=np.uint8) * 255
    ny, nx, _ = P.shape

    def to_pixel(p):
        if not np.all(np.isfinite(p)):
            return 0, 0
    
    # --- CONFIGURATION ---
        scale = 200  # Increase this to make the cloth bigger
    # These offsets are in "world units"
    # p[0] is roughly 0.0 to 0.6 (nx * dx)
    # p[1] is roughly -0.4 to 0.0 (-ny * dx)
        offset_x = 0.3  # Horizontal shift: move this LEFT to push cloth RIGHT
        offset_y = -0.2 # Vertical shift: move this DOWN to push cloth UP
    # ---------------------

        sx = int((p[0] - offset_x) * scale + (W / 2))
    # We subtract p[1] because image Y increases downwards, 
    # but world Y increases upwards
        sy = int((p[1] - offset_y) * scale + (H / 2))
    
        px = max(0, min(W - 1, sx))
        py = max(0, min(H - 1, H - 1 - sy)) # Flip Y for standard Cartesian-to-Image
        return int(px), int(py)

    # Draw grid lines (Structural springs)
    for y in range(ny):
        for x in range(nx):
            p1 = to_pixel(P[y, x])
            if x < nx - 1:
                p2 = to_pixel(P[y, x + 1])
                _draw_line(img, p1, p2, (200, 200, 200))
            if y < ny - 1:
                p2 = to_pixel(P[y + 1, x])
                _draw_line(img, p1, p2, (200, 200, 200))

    # Draw mass points
    for y in range(ny):
        for x in range(nx):
            px, py = to_pixel(P[y, x])
            img[py, px] = (0, 0, 0)

    return img

def _draw_line(img, p1, p2, color):
    x0, y0 = p1
    x1, y1 = p2
    H, W, _ = img.shape
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    err = dx + dy
    while True:
        if 0 <= x0 < W and 0 <= y0 < H:
            img[y0, x0] = color
        if x0 == x1 and y0 == y1: break
        e2 = 2 * err
        if e2 >= dy: err += dy; x0 += sx
        if e2 <= dx: err += dx; y0 += sy