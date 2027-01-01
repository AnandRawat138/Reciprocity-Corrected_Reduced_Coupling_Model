"""Scatterers in air (z > 0) on a homogeneous half-space (z < 0) with relative permittivity es. Time convention exp(+j w t), Im kz <= 0.

Reflected dyadic (Weyl expansion, kt lateral wavenumber, kz = sqrt(k^2 - kt^2), Z = z + z'):
    K_r = -j/(8 pi^2) int d^2kt exp(-j kt.rho - j kz Z)/kz  k^2 [ rs s s + rp p+ p- ],   p(+/-) = (-/+ kz khat + kt z)/k
    rs = (kz - kz2)/(kz + kz2),  rp = (es kz - kz2)/(es kz + kz2)
It depends on rho and Z only and satisfies K_r(r,r') = K_r(r',r)^T.  Splitting rs = -b + (rs + b), rp = b + (rp - b), b = (es-1)/(es+1):
the first parts are b times the field of the mirrored source diag(-1,-1,1) p in free space (cell averages in closed form / same quadrature as the free kernel),
the remainder is a smooth Sommerfeld integral. Averages over both cells are exact in z (factor sinc^2(kz h/2)) and by Gauss rules in x, y."""
import numpy as np
from scipy.special import jv
from scipy.interpolate import CubicSpline
from src.physics.vie3d import kernel_octant


def _gl(a, b, n): t, w = np.polynomial.legendre.leggauss(n); return (b-a)/2*t+(a+b)/2, (b-a)/2*w


def _nodes(k, k2r, rho, kmax):
    """real-axis rule; substitutions remove the square-root behaviour at the branch points k and k2"""
    f = lambda span: int(40+span*rho/2.2); K, W = [], []
    th, w = _gl(0, np.pi/2, f(k)); K.append(k*np.sin(th)); W.append(w*k*np.cos(th))
    c = max(k2r, k*1.0000001) if k2r < kmax/3 else 1.5*k; th, w = _gl(0, np.pi/2, f(c-k)); K.append(k+(c-k)*np.sin(th)**2); W.append(w*(c-k)*2*np.sin(th)*np.cos(th))
    e = np.concatenate([[0], np.geomspace(.3*k, kmax-c, 12)])**.5
    for a, b in zip(e[:-1], e[1:]): t, w = _gl(a, b, f(b*b-a*a)); K.append(c+t*t); W.append(w*2*t)
    return np.concatenate(K), np.concatenate(W)


def _sommerfeld(k, es, rho, Z, kmax):
    """five scalar functions of the remainder, cell-averaged in z: (5, len(Z), len(rho))"""
    K, W = _nodes(k, k*np.sqrt(complex(es)).real, rho.max(), kmax); sq = lambda v: np.conj(np.sqrt(np.conj(v.astype(complex)))); kz = sq(k*k-K*K+0j); kz = np.where(kz.imag > 0, -kz, kz); k2 = np.sqrt(es*k*k-K*K+0j); k2 = np.where((k2.imag > 0) | ((k2.imag == 0) & (k2.real < 0)), -k2, k2)
    b = (es-1)/(es+1); rs = (kz-k2)/(kz+k2)+b; rp = (es*kz-k2)/(es*kz+k2)-b; u = kz/2; o = np.zeros((5, len(Z), len(rho)), complex); J0, J1 = jv(0, np.outer(K, rho)), jv(1, np.outer(K, rho)); x = np.outer(K, rho); J2 = np.where(x > 1e-6, 2*J1/np.maximum(x, 1e-6)-J0, 0)
    for i, z in enumerate(Z):   # exp(-j kz z) sinc^2(kz/2), written without overflow for evanescent waves
        d = 1j*kz; av = np.where(abs(kz) < 1e-3, np.exp(-d*z), (np.exp(-d*(z-1))+np.exp(-d*(z+1))-2*np.exp(-d*z))/np.where(abs(kz) < 1e-3, 1, d*d)); A = -1j/(4*np.pi)*K/kz*av*W
        for m, (c, J) in enumerate((((k*k*rs-kz*kz*rp)/2, J0), ((k*k*rs+kz*kz*rp)/2, J2), (1j*kz*K*rp, J1), (K*K*rp, J0))): o[m, i] = (A*c)@J
    return o


def reflected_kernel(kh, es, H, ny, nx, kern=None):
    """(6, 2H-1, ny, nx): xx yy zz xy xz yz of K_r for lags (x, y) >= 0 and z index iz + iz' ; K_zx = -K_xz, K_zy = -K_yz. Returns also the free kernel with 2H lags in z."""
    kern = kernel_octant(kh, 2*H, ny, nx) if kern is None else kern; b = (es-1)/(es+1); R = kern[:, 1:2*H]*(b*np.array([-1, -1, 1, -1, 1, 1]))[:, None, None, None]
    if b == 0: return R, kern
    Z = np.arange(1, 2*H).astype(float); rmax = np.hypot(ny+1, nx+1); r1 = np.concatenate([np.linspace(0, 2, 41)[:-1], np.linspace(2, 12, 81)]); r2 = np.arange(11., max(rmax+1.5, 14), .5)
    near = _sommerfeld(kh, es, r1, Z, 400.); far = [_sommerfeld(kh, es, r2[a:a+150], Z, 14.) for a in range(0, len(r2), 150)]; far = np.concatenate(far, 2); S1, S2 = CubicSpline(r1, near, axis=2), CubicSpline(r2, far, axis=2)
    Y, X = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij"); cheb = np.maximum(X, Y)
    for sel, n in ((cheb <= 4, 6), (cheb > 4, 2)):
        if not sel.any(): continue
        t, w = _gl(0, 1, n); t = np.concatenate([-t, t]); w = np.concatenate([w*(1-abs(t[:n])), w*(1-t[n:])]); yy, xx = Y[sel].astype(float), X[sel].astype(float); acc = np.zeros((6, 2*H-1, len(xx)), complex)
        for a, wa in zip(t, w):
            for c, wc in zip(t, w):
                x, y = xx+a, yy+c; r = np.hypot(x, y); F = np.where(r < 11.5, S1(np.minimum(r, 12)), S2(np.maximum(r, 11))); q = np.maximum(r, 1e-12); cf, sf = x/q, y/q; c2, s2 = cf*cf-sf*sf, 2*cf*sf
                acc += wa*wc*np.stack([F[0]+F[1]*c2, F[0]-F[1]*c2, F[3], F[1]*s2, F[2]*cf, F[2]*sf])
        R[:, :, sel] += acc
    return R, kern


def waves(es, kh, side, theta, phi, pol):
    """Field in air of a unit plane wave that arrives from direction (theta, phi) measured from +z ('above') or from -z inside the substrate ('below'), pol 's' or 'p':
    list of (k-vector/k, amplitude vector); the field is sum amp exp(-j k.r)."""
    n = np.sqrt(complex(es)); s, c = np.sin(theta), np.cos(theta); cf, sf = np.cos(phi), np.sin(phi); S = np.array([-sf, cf, 0]); neg = lambda v: -v if v.imag > 0 else v
    if side == "above":
        kt = -s; kz = complex(c); k2 = neg(np.sqrt(es-s*s+0j)); rs, rp = (kz-k2)/(kz+k2), (es*kz-k2)/(es*kz+k2); dn = np.array([kt*cf, kt*sf, -kz]); up = np.array([kt*cf, kt*sf, kz])
        if pol == "s": return [(dn, S+0j), (up, rs*S)]
        return [(dn, np.array([kz*cf*np.sign(kt or -1), kz*sf*np.sign(kt or -1), abs(kt)])), (up, rp*np.array([-kz*cf*np.sign(kt or -1), -kz*sf*np.sign(kt or -1), abs(kt)]))]
    kt = -n*s; kz = neg(np.sqrt(1-kt*kt+0j)); k2 = n*c; up = np.array([kt*cf, kt*sf, kz])
    if pol == "s": return [(up, 2*k2/(kz+k2)*S)]
    return [(up, 2*n*k2/(k2+es*kz)*np.array([-kz*cf, -kz*sf, kt]))]
