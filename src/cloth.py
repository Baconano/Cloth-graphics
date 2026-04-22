import numpy as np

class Cloth:
    def __init__(self, nx, ny, dx=0.02, gravity=(0, -9.8, 0)):
        self.nx, self.ny, self.dx = nx, ny, dx
        X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
        # Initializing cloth in the XY plane, hanging "down" in negative Y
        self.pos = np.stack([X*dx, -Y*dx, np.zeros_like(X)], axis=-1).astype(np.float32)
        self.prev = self.pos.copy()
        self.acc = np.zeros_like(self.pos)
        self.gravity = np.array(gravity, np.float32)
        
        # Pinning the top two corners
        self.pins = [(0, 0), (0, nx - 1)]
        
        self.spring_types = {
            'struct': ([(1, 0), (0, 1), (-1, 0), (0, -1)], 1.0),
            'shear':  ([(1, 1), (-1, 1), (1, -1), (-1, -1)], np.sqrt(2)),
            'bend':   ([(2, 0), (0, 2), (-2, 0), (0, -2)], 2.0)
        }
        self.k = 5000.0

    def _springs(self, deltas, scale):
        forces = np.zeros_like(self.pos)
        k_scaled = self.k * scale
        damping_constant = 1.5 

        for name, (offsets, dist_mult) in self.spring_types.items():
            rest_len = self.dx * dist_mult
            for ox, oy in offsets:
                # Get neighbor positions via rolling
                neighbor_pos = np.roll(self.pos, shift=(-oy, -ox), axis=(0, 1))
                neighbor_deltas = np.roll(deltas, shift=(-oy, -ox), axis=(0, 1))
                
                # Mask to prevent forces from "wrapping" around the edges
                mask_valid = np.ones((self.ny, self.nx), dtype=bool)
                if ox > 0: mask_valid[:, -ox:] = False
                elif ox < 0: mask_valid[:, :-ox] = False
                if oy > 0: mask_valid[-oy:, :] = False
                elif oy < 0: mask_valid[:-oy, :] = False

                diff = neighbor_pos - self.pos
                dist = np.linalg.norm(diff, axis=-1, keepdims=True)
                
                # Avoid division by zero and respect the mask
                active = (dist > 1e-6) & mask_valid[..., None]
                
                direction = diff / (dist + 1e-8)
                spring_f = k_scaled * (dist - rest_len) * direction
                
                # Damping based on relative velocity
                rel_vel = neighbor_deltas - deltas
                damping_f = damping_constant * rel_vel
                
                forces += np.where(active, spring_f + damping_f, 0)
        return forces

    def _pin(self):
        for r, c in self.pins:
            self.pos[r, c] = self.prev[r, c]

    def _collide_sphere(self, c, r):
        center = np.array(c, dtype=np.float32)
        diff = self.pos - center
        dist = np.linalg.norm(diff, axis=-1, keepdims=True)
        mask = dist < r
        
        if np.any(mask):
            new_pos = center + (diff / (dist + 1e-8)) * (r + 0.005)
            self.pos = np.where(mask, new_pos, self.pos)
            self.prev = np.where(mask, new_pos, self.prev)

    def _collide_plane(self, n, h):
        n = np.array(n, dtype=np.float32)
        dist = np.sum(self.pos * n, axis=-1, keepdims=True) - h
        mask = dist < 0
        
        if np.any(mask):
            new_pos = self.pos - dist * n
            self.pos = np.where(mask, new_pos, self.pos)
            self.prev = np.where(mask, new_pos, self.prev)

    def step(self, dt):
        sub_steps = 5
        sub_dt = dt / sub_steps
        
        for _ in range(sub_steps):
            deltas = self.pos - self.prev
            forces = self._springs(deltas, scale=1.0)
            
            accel = self.gravity + forces
            # Verlet Integration
            new_pos = self.pos + 0.98 * deltas + accel * (sub_dt**2)
            
            self.prev = self.pos.copy()
            self.pos = new_pos
            
            # Update sphere position if you want it to move, 
            # otherwise static is fine as defined here:
            self._collide_sphere((0.3, -0.4, 0.1), 0.15)
            self._collide_plane((0, 1, 0), -0.8)
            self._pin()