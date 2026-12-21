import numpy as np 
import matplotlib.pyplot as plt 

def phi_n(y, n, p):
    """Value of phi_p^(n) at points y, by n rounds of the de Rham recursion.
    Returns the exact values at the 2^n + 1 dyadic points."""
    q = 1 - p
    y = np.asarray(y, dtype=float)
    val = np.zeros_like(y)     # accumulated constant term
    scale = np.ones_like(y)    # accumulated multiplicative factor
    for _ in range(n):
        left = y < q
        # left branch:  phi(y) = p * phi(y/q)        -> scale *= p, y -> y/q
        # right branch: phi(y) = p + q * phi((y-q)/p) -> val += p*scale, scale *= q
        val = np.where(left, val, val + p * scale)
        scale = np.where(left, scale * p, scale * q)
        y = np.where(left, y / q, (y - q) / p)
    # after n steps y is 0 or 1 (for dyadic input points): phi(0)=0, phi(1)=1
    return val + scale * y

p = 3/5
q = 1 - p

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.ravel()

# First few values of n
for i, n in enumerate([0, 1, 2, 3, 4]):
    k = np.arange(2**n + 1)
    y = k / 2**n
    axes[i].plot(y, phi_n(y, n, p), 'k.-')
    axes[i].set_title(rf'$\phi_p^{{({n})}}$, $n={n}$ ({2**n + 1} points)')
    axes[i].set_xlabel('y'); axes[i].set_ylabel(r'$\phi_p^{(n)}(y)$')

# n = 10 : 1025 points, continuous curve emerges
n = 10
k = np.arange(2**n + 1)
y = k / 2**n
axes[5].plot(y, phi_n(y, n, p), 'k-', lw=0.8)
axes[5].plot(y, y, 'g:', lw=1, label=r'$\phi^{(0)}(y)=y$')
axes[5].set_title(rf'$\phi_p^{{({n})}}$, $n={n}$ ({2**n + 1} points)')
axes[5].set_xlabel('y'); axes[5].legend()

for ax in axes:
    ax.axvline(q, color='magenta', lw=0.5)
plt.tight_layout()
plt.show()

# --- Comparison with p = 1/2 ---
n = 5
k = np.arange(2**n + 1)
y = k / 2**n
print("max |phi^(n)(y) - y| for p=1/2 :", np.max(np.abs(phi_n(y, n, 0.5) - y)))
# -> 0 : for p = 1/2 every iterate is the identity, phi(y) = y (Lebesgue measure)


        

