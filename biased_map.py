import numpy as np 
import matplotlib.pyplot as plt 

p=1/2
q = 1 - p

a = np.linspace(0, 1, 400)
b = np.linspace(0, 1, 400) 

def fp(x):
    x = np.asarray(x)
    return np.where(x < p, x/p, (x - p)/q)

def gp(x, y):
    x = np.asarray(x)
    return np.where(x < p, q*y, q + p*y)

def bp(x,y):
    f = fp(x)
    g = gp(x,y)
    return [f, g]

X, Y = np.meshgrid(a, b, indexing='ij')

mask1 = (X <= p)
mask2 = (X > p)
mask3 = (p-0.05<X) & (X < p+0.05) & (0.35<Y) & (Y<0.45)
mask4 = (0.10<X) & (X < 0.15) & (0.55<Y) & (Y<0.75)

# uncomment the following line to apply the transformation
#X, Y = bp(X, Y)

fig, ax = plt.subplots(figsize=(6,6))

# ax.vlines(p, 0, 1, linestyle='--', color='k', lw=1, zorder=1.0)
# ax.scatter(a, fp(a), s=3, zorder=1.1)
ax.scatter(X[mask1], Y[mask1], c='k', s=5)
ax.scatter(X[mask2], Y[mask2], c='grey', s=5)
ax.scatter(X[mask3], Y[mask3], c='orange', s=3)
ax.scatter(X[mask4], Y[mask4], c='c', s=3)

#ax.set_facecolor('lightgray')

ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('Uniform distribution of the unit square (p=3/5)')
#ax.set_title('Transformation of the unit square (p=3/5)')

plt.show() 



