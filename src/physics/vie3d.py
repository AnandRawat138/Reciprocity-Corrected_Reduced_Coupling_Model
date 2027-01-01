"""3-D vector volume integral operator for dielectric scatterers, Galerkin with piecewise constant polarisation on cubic cells.

Time convention exp(+j w t). Unknown: contrast source p = chi * E (three components per cell), chi = eps_r - 1.
    p/chi - K p = E_inc,     K = (k^2 + grad grad) (g * .),     g = exp(-j k R)/(4 pi R)
The Galerkin matrix of K depends on the cell lag only and K(-r) = K(r) = K(r)^T, so A = A^T without conjugation.
Near lags: the static part is the demagnetising tensor of two cubes in closed form (Newell, Williams and Dunlop 1993); the dynamic
remainder has an integrable 1/R singularity and is integrated with a graded rule. Far lags: Gauss quadrature of the full kernel.
Lengths are in cell units; kh = k h. Fields have shape (M, 3, Nz, Ny, Nx)."""
import math
import numpy as np
try: import torch
except ImportError: torch = None   # Mie series only, e.g. in the openEMS environment

PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)); IDX = ((0, 3, 4), (3, 1, 5), (4, 5, 2))   # xx yy zz xy xz yz


def _as(y, d): return np.arcsinh(y / np.sqrt(np.maximum(d, 1e-300))) * (d > 0)
def _at(a, b): return np.where(b == 0, 0., np.arctan(a / np.where(b == 0, 1, b)))
def _f(x, y, z):
    R = np.sqrt(x*x + y*y + z*z)
    return y/2*(z*z-x*x)*_as(y, x*x+z*z) + z/2*(y*y-x*x)*_as(z, x*x+y*y) - x*y*z*_at(y*z, x*R) + (2*x*x-y*y-z*z)*R/6
def _g(x, y, z):
    R = np.sqrt(x*x + y*y + z*z)
    return x*y*z*_as(z, x*x+y*y) + y/6*(3*z*z-y*y)*_as(x, y*y+z*z) + x/6*(3*z*z-x*x)*_as(y, x*x+z*z) - z**3/6*_at(x*y, z*R) - z*y*y/2*_at(x*z, y*R) - z*x*x/2*_at(y*z, x*R) - x*y*R/3
def newell(x, y, z):
    """Demagnetising tensor (six components) between unit cubes at lag (x,y,z)."""
    o = np.zeros((6,) + np.shape(x))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for l in (-1, 0, 1):
                w = (2 if i == 0 else -1)*(2 if j == 0 else -1)*(2 if l == 0 else -1); X, Y, Z = x+i, y+j, z+l
                for c, v in enumerate((_f(X, Y, Z), _f(Y, X, Z), _f(Z, Y, X), _g(X, Y, Z), _g(X, Z, Y), _g(Y, Z, X))): o[c] += w*v
    return o/(4*np.pi)


def _kern(x, k, static):
    """(k^2 + grad grad) g at points x (...,3); static=True removes grad grad 1/(4 pi R)."""
    R = np.sqrt((x**2).sum(-1)); R = np.maximum(R, 1e-12); u = x/R[..., None]; z = 1j*k*R; e = np.exp(-z)/(4*np.pi*R)
    a = e*(k*k - (1+z)/R**2); b = e*(3 + 3*z + z*z)/R**2
    if static: a = a + 1/(4*np.pi*R**3); b = b - 3/(4*np.pi*R**3); s = k*R < 1e-2
    o = []
    for i, j in PAIRS: o.append((a if i == j else 0) + b*u[..., i]*u[..., j])
    o = np.stack(o)
    if static and s.any():   # series of the remainder: avoids cancellation at small R
        q = 1/(4*np.pi*R[s])
        for c, (i, j) in enumerate(PAIRS): o[c][s] = (k*k*q*(.5 - 2j/3*k*R[s]) if i == j else 0) + k*k*q*.5*u[s][:, i]*u[s][:, j]
    return o


def _rule(n, graded):
    t, w = np.polynomial.legendre.leggauss(n); t, w = (t+1)/2, w/2
    if graded: w = w*3*t*t; t = t**3      # points cluster at the cell corner that carries the singularity
    return t, w


def kernel_octant(kh, nz, ny, nx, near=3):
    """K for lags 0..n-1 on every axis: (6,nz,ny,nx) complex128."""
    L = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).transpose(2, 1, 0, 3).reshape(-1, 3).astype(float); K = np.zeros((6, len(L)), complex)
    m = L.max(1) <= near
    def quad(P, n, static, split):
        # int T(u) f(P+u) du with T the product of triangles on [-1,1]: eight octants, each with its own rule
        o = 0
        t, w = _rule(n, False); axes = []
        for s in (-1, 1):
            axes.append((s*t, w*(1-t)))
        for a in axes:
            for b in axes:
                for c in axes:
                    U = np.stack(np.meshgrid(a[0], b[0], c[0], indexing="ij"), -1).reshape(-1, 3); W = (a[1][:, None, None]*b[1][None, :, None]*c[1][None, None, :]).ravel()
                    for g in range(0, len(W), 64): o = o + (_kern(P[:, None] + U[None, g:g+64], kh, static)*W[g:g+64]).sum(-1)
        return o
    def quad_near(P, n):
        # octant corners at integer lags; grade towards the origin from the corner nearest to it
        o = np.zeros((6, len(P)), complex); t, w = _rule(n, True)
        for q, p in enumerate(P):
            A = []
            for d in range(3):
                X, W = [], []
                for s in (-1, 1):   # interval p..p+s: distance to 0 is smallest at one end
                    lo = p[d] if s > 0 else p[d]-1       # interval [lo, lo+1]
                    x = lo + t if lo >= 0 else lo + 1 - t   # cluster at the end nearest to the origin
                    X.append(x); W.append(w*(1-np.abs(x-p[d])))
                A.append((np.concatenate(X), np.concatenate(W)))
            U = np.stack(np.meshgrid(*[a[0] for a in A], indexing="ij"), -1).reshape(-1, 3); W = (A[0][1][:, None, None]*A[1][1][None, :, None]*A[2][1][None, None, :]).ravel(); o[:, q] = (_kern(U, kh, True)*W).sum(-1)
        return o
    K[:, m] = quad_near(L[m], 8) - newell(*L[m].T)
    far = ~m & (L.max(1) <= 8); K[:, far] = quad(L[far], 4, False, 1); far = np.flatnonzero(L.max(1) > 8)
    for a in range(0, len(far), 20000): K[:, far[a:a+20000]] = quad(L[far[a:a+20000]], 2, False, 1)
    return K.reshape(6, nz, ny, nx)


class VIE3:
    def __init__(self, chi, kh, dtype=None, kern=None, hat=None, refl=None, hatr=None):
        """refl: reflected kernel of a half-space below z = 0 (halfspace.reflected_kernel); then the lowest cells touch the interface."""
        dtype = dtype or torch.complex64; self.dtype = dtype; self.chi = chi.to(dtype); self.kh = float(kh); self.n = tuple(chi.shape); self.dev = chi.device; self.mask = chi.abs() > 0
        self.cells = self.mask.flatten().nonzero()[:, 0]; self.N = 3*len(self.cells); self.inv = (1/self.chi.flatten()[self.cells]); self.matvecs = 0
        self.kern = kernel_octant(self.kh, *self.n) if kern is None else kern; self.size = [2*a for a in self.n]
        self.refl = refl; self.hatr = hatr
        if refl is not None and hatr is None: self._reflect(refl)
        if hat is not None: self.hat = hat; return      # transform shared with another operator of the same size
        K = torch.from_numpy(self.kern).to(self.dev); nz, ny, nx = self.n; F = []
        for c, (i, j) in enumerate(PAIRS):
            f = torch.zeros(self.size, dtype=torch.complex128, device=self.dev); q = K[c]; sg = [-1 if (i != j and d in (i, j)) else 1 for d in (0, 1, 2)]   # parity in x, y, z
            for a in (0, 1):
                for b in (0, 1):
                    for d in (0, 1):
                        s = (sg[2] if a else 1)*(sg[1] if b else 1)*(sg[0] if d else 1)
                        src = q[1:] if a else q; src = src[:, 1:] if b else src; src = src[:, :, 1:] if d else src
                        src = src.flip(0) if a else src; src = src.flip(1) if b else src; src = src.flip(2) if d else src
                        f[(slice(nz+1, None) if a else slice(0, nz)), (slice(ny+1, None) if b else slice(0, ny)), (slice(nx+1, None) if d else slice(0, nx))] = s*src
            F.append(torch.fft.fftn(f).to(dtype)); del f
        self.hat = torch.stack(F)

    def _reflect(self, refl):
        nz, ny, nx = self.n; R = torch.from_numpy(refl).to(self.dev); F = []; iz = torch.cat([torch.arange(nz-1, 2*nz-1), torch.arange(0, nz-1)]).to(self.dev); lz = torch.cat([torch.arange(0, nz), torch.arange(nz+1, 2*nz)]).to(self.dev)   # lag z - z'' of the flipped source -> index z + z'
        for c, (i, j) in enumerate(PAIRS):
            f = torch.zeros(self.size, dtype=torch.complex128, device=self.dev); q = torch.zeros((2*nz, ny, nx), dtype=torch.complex128, device=self.dev); q[lz] = R[c][iz]; sx = -1 if c in (3, 4) else 1; sy = -1 if c in (3, 5) else 1
            f[:, :ny, :nx] = q; f[:, ny+1:, :nx] = sy*q[:, 1:].flip(1); f[:, :ny, nx+1:] = sx*q[:, :, 1:].flip(2); f[:, ny+1:, nx+1:] = sx*sy*q[:, 1:, 1:].flip(1, 2); F.append(torch.fft.fftn(f).to(self.dtype)); del f
        self.hatr = torch.stack(F)
    def conv(self, f):
        """K applied to full grids (M,3,nz,ny,nx); circular in x and y on the doubled grid, first nz layers returned"""
        h = torch.fft.fftn(f, s=self.size, dim=(2, 3, 4)); y = torch.stack([self.hat[a]*h[:, 0] + self.hat[b]*h[:, 1] + self.hat[d]*h[:, 2] for a, b, d in IDX], 1)
        if self.hatr is not None:
            h = torch.fft.fftn(f.flip(2), s=self.size, dim=(2, 3, 4)); r = self.hatr; y[:, 0] += r[0]*h[:, 0]+r[3]*h[:, 1]+r[4]*h[:, 2]; y[:, 1] += r[3]*h[:, 0]+r[1]*h[:, 1]+r[5]*h[:, 2]; y[:, 2] += r[2]*h[:, 2]-r[4]*h[:, 0]-r[5]*h[:, 1]
        del h; return torch.fft.ifftn(y, dim=(2, 3, 4))[:, :, :self.n[0]]
    def waves(self, W):
        """right-hand sides from lists of plane waves (halfspace.waves), z = 0 at the interface, cell averages included"""
        nz, ny, nx = self.n; c = self.cells; X = torch.stack([c % nx-(nx-1)/2, c//nx % ny-(ny-1)/2, c//(ny*nx)+.5], 1).to(torch.complex128); o = []
        for w in W:
            b = 0
            for d, a in w: d = torch.as_tensor(d, dtype=torch.complex128, device=self.dev); a = torch.as_tensor(a, dtype=torch.complex128, device=self.dev); u = self.kh*d/2; f = torch.where(u.abs() < 1e-9, torch.ones_like(u), torch.sin(u)/torch.where(u.abs() < 1e-9, torch.ones_like(u), u)).prod(); ph = f*torch.exp(-1j*self.kh*(X@d)); b = b+torch.cat([ph*a[i] for i in range(3)])
            o.append(b)
        return torch.stack(o, 1).to(self.dtype)
    def full(self, x):
        """(N,M) values on scatterer cells -> (M,3,Nz,Ny,Nx)"""
        M = x.shape[1]; o = torch.zeros(M, 3, self.mask.numel(), dtype=self.dtype, device=self.dev); o[:, :, self.cells] = x.T.reshape(M, 3, -1); return o.reshape(M, 3, *self.n)
    def pick(self, f): return f.reshape(f.shape[0], 3, -1)[:, :, self.cells].reshape(f.shape[0], -1).T
    def K(self, x):
        o = []; nz, ny, nx = self.n
        q = max(1, int(2e6//(8*nz*ny*nx)))     # right-hand sides per FFT batch: bounded memory
        for c in range(0, x.shape[1], q):
            o.append(self.pick(self.conv(self.full(x[:, c:c+q]))[:, :, :, :ny, :nx]))
        return torch.cat(o, 1)
    def A(self, x): self.matvecs += x.shape[1]; return self.inv.repeat(3)[:, None]*x - self.K(x)
    def plane(self, d, e):
        """b for unit plane waves with directions d (M,3) and polarisations e (M,3); cell averages of the phase are included."""
        d = torch.as_tensor(np.asarray(d, float), device=self.dev); e = torch.as_tensor(np.asarray(e, float), device=self.dev); nz, ny, nx = self.n
        c = self.cells; iz = c//(ny*nx); iy = c//nx % ny; ix = c % nx; X = torch.stack([ix-(nx-1)/2, iy-(ny-1)/2, iz-(nz-1)/2], 1).double()
        ph = torch.exp(-1j*self.kh*(X@d.T))*torch.sinc(self.kh*d/(2*math.pi)).prod(1); return torch.cat([ph*e[:, a] for a in range(3)]).to(self.dtype)
    def dense(self, sel=None):
        """Dense Galerkin matrix on the scatterer cells (or the subset sel of them)."""
        c = self.cells if sel is None else self.cells[sel]; nz, ny, nx = self.n; iz = c//(ny*nx); iy = c//nx % ny; ix = c % nx; K = torch.from_numpy(self.kern).to(self.dev).to(self.dtype)
        dz, dy, dx = iz[:, None]-iz, iy[:, None]-iy, ix[:, None]-ix; B = K[:, dz.abs(), dy.abs(), dx.abs()]; s = [dx.sign(), dy.sign(), dz.sign()]; n = len(c); A = torch.empty(3*n, 3*n, dtype=self.dtype, device=self.dev)
        for a in range(3):
            for b in range(3): A[a*n:(a+1)*n, b*n:(b+1)*n] = -(B[IDX[a][b]] if a == b else B[IDX[a][b]]*s[a]*s[b])
        if self.refl is not None:
            R = torch.from_numpy(self.refl).to(self.dev).to(self.dtype)[:, iz[:, None]+iz, dy.abs(), dx.abs()]; sx, sy = s[0], s[1]
            for a, b, v in ((0, 0, R[0]), (1, 1, R[1]), (2, 2, R[2]), (0, 1, R[3]*sx*sy), (1, 0, R[3]*sx*sy), (0, 2, R[4]*sx), (2, 0, -R[4]*sx), (1, 2, R[5]*sy), (2, 1, -R[5]*sy)): A[a*n:(a+1)*n, b*n:(b+1)*n] -= v
        inv = self.inv if sel is None else self.inv[sel]; A.diagonal().add_(inv.repeat(3)); return A


def mie(x, m, mu):
    """Scattering amplitudes S1, S2 and Q_ext, Q_sca of a sphere (Bohren-Huffman, exp(-i w t); magnitudes are convention free for real m)."""
    from scipy.special import spherical_jn as J, spherical_yn as Y
    N = int(x + 4*x**(1/3) + 12); n = np.arange(1, N+1); z = m*x; ps = lambda v: v*J(n, v); dp = lambda v: J(n, v) + v*J(n, v, True); xi = ps(x) + 1j*x*Y(n, x); dx = dp(x) + 1j*(Y(n, x) + x*Y(n, x, True))
    a = (m*ps(z)*dp(x) - ps(x)*dp(z))/(m*ps(z)*dx - xi*dp(z)); b = (ps(z)*dp(x) - m*ps(x)*dp(z))/(ps(z)*dx - m*xi*dp(z)); mu = np.asarray(mu, float); p0 = np.zeros_like(mu); p1 = np.ones_like(mu); S1 = S2 = 0
    for i in n:
        t = i*mu*p1 - (i+1)*p0; c = (2*i+1)/(i*(i+1)); S1 = S1 + c*(a[i-1]*p1 + b[i-1]*t); S2 = S2 + c*(a[i-1]*t + b[i-1]*p1); p0, p1 = p1, ((2*i+1)*mu*p1 - (i+1)*p0)/i
    return S1, S2, 2/x**2*np.sum((2*n+1)*(a+b).real), 2/x**2*np.sum((2*n+1)*(abs(a)**2+abs(b)**2))
