import os

import jax
import jax.numpy as jnp
import numpy as np

from .likelihood import GaussianLikelihood


class BAO(GaussianLikelihood):
    def initialize(self):
        data_path = resolve_data(self.config["data_folder"])
        data = np.loadtxt(os.path.join(data_path, self.config["input_file"]))
