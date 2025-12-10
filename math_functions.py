import numpy as np
import scipy

gamma = lambda x: scipy.special.gamma(x)

# semicircle distribution
def rho_wigner(x):
    return (1/(np.pi)) * np.sqrt(np.maximum(0, 4 - x**2))

def F_wigner(x):
    return 0.5 + (x*np.sqrt(1-x**2))/(np.pi) + np.arcsin(x)/(np.pi)

# generate GXE + modifications
def generate_hermite(beta, n):
    main_diagonal = np.random.normal(size=(n))
    off_diagonal = np.array([np.sqrt(np.random.chisquare(df=beta*i)) for i in range(n-1, 0, -1)])/np.sqrt(2)
    eigenvalues = scipy.linalg.eigh_tridiagonal(main_diagonal, off_diagonal, eigvals_only=True)
    return eigenvalues/np.max(np.abs(eigenvalues))

def generate_spacings(beta, n):
    eigenvalues = generate_hermite(beta, n)
    return np.diff(eigenvalues)

def generate_unfolded_spacings(beta, n):
    eigenvalues = generate_hermite(beta, n)
    unfolded_eigenvalues = n*F_wigner(eigenvalues)
    return np.diff(unfolded_eigenvalues)

def generate_minimal_spacing(beta, n, outlier=0):
    remove = round(outlier*n)
    unfolded_spacings = generate_unfolded_spacings(beta, n)
    return min(unfolded_spacings[remove:-1-remove])

def generate_ratios(beta, n):
    spacings = generate_spacings(beta, n)
    return spacings[1:]/spacings[:-1]