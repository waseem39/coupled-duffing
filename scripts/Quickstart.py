"""Check three observed trajectories and save a figure for each regime."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

def main():
    output = ROOT / "work" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    data = np.load(ROOT / "examples" / "sample.npz", allow_pickle=False)
    X = data['X_long']
    assert X.shape == (3,3000,4) and np.isfinite(X).all()
    labels = ['Regular','Chaotic','Hyperchaotic']
    for tol in (0.001,0.002,0.004):
        np.testing.assert_array_equal(np.minimum((data['lyapunov']>tol).sum(axis=1),2),data['y'])
    for i,name in enumerate(labels):
        print(name, data['sample_id'][i], data['role'][i], data['lyapunov'][i])
    for i,name in enumerate(labels):
        fig, ax = plt.subplots(1,2,figsize=(10,3),layout='constrained')
        x,v = X[i,:,:2].T
        ax[0].plot(np.arange(500)*0.1,x[-500:],lw=0.85)
        ax[0].set(xlabel='Time since window start',ylabel='x₁',title='Last 500 samples')
        ax[1].plot(x,v,lw=0.55,color='teal')
        ax[1].set(xlabel='x₁',ylabel='v₁',title='All 3,000 samples')
        fig.suptitle(name)
        fig.savefig(output / f"{name.lower()}.png", dpi=160)
        plt.close(fig)
    data.close()
    print("Figures saved in", output)

if __name__ == "__main__":
    main()
