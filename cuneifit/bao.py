import jax.numpy as jnp
import numpy as np

from .likelihood import GaussianLikelihood


class BAO(GaussianLikelihood):
    def initialize(self):
        self.data = self.config["data"]
        self.logger.info(f"{self.data}")

        self.z = []
        self.dv = []
        self.dm = []
        self.dh = []
        sig = []
        rho = []
        self.data_vec = []

        for entry in self.data:
            n = 0
            if "dv" in entry:
                n += 1
                self.dv.append(len(self.z))
                self.data_vec.append(entry["dv"])
                self.z.append(entry["z"])
                sig.append(entry["sig_dv"])

            if "dm" in entry:
                n += 1
                self.dm.append(len(self.z))
                self.data_vec.append(entry["dm"])
                self.z.append(entry["z"])
                sig.append(entry["sig_dm"])

            if "dh" in entry:
                n += 1
                self.dh.append(len(self.z))
                self.data_vec.append(entry["dh"])
                self.z.append(entry["z"])
                sig.append(entry["sig_dh"])

            # Check if points are correlated.
            if n == 1:
                rho.append(0.0)
            elif n == 2:
                rho.append(entry.get("rho", 0.0))
                rho.append(0.0)

        self.z = jnp.array(self.z)
        self.dv = jnp.array(self.dv, dtype=int)
        self.dm = jnp.array(self.dm, dtype=int)
        self.dh = jnp.array(self.dh, dtype=int)
        self.data_vec = jnp.array(self.data_vec)

        sig = np.array(sig)
        rho = np.diag(rho[:-1], k=1)
        corr = np.eye(len(sig)) + rho + rho.T
        self.covariance = jnp.array(corr * sig[:, None] * sig[None, :])

    def get_model(self, theta, /, *, distances):
        rs = theta[0]
        dm = jnp.interp(self.z, distances.z, distances.dm / rs)
        dh = jnp.interp(self.z, distances.z, distances.dh / rs)
        dv = (self.z * dm ** 2. * dh) ** (1./3.)

        mu = jnp.zeros_like(self.data_vec)
        mu = mu.at[self.dv].set(dv[self.dv])
        mu = mu.at[self.dh].set(dh[self.dh])
        mu = mu.at[self.dm].set(dm[self.dm])

        return mu
