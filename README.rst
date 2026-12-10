========
Cuneifit
========

:Author: **Hidde T. Jense**

:Source: Find the source code on `GitHub <https://github.com/HTJense/cuneifit>`_

:Documentation: Live documentation on `ReadTheDocs <https://cuneifit.readthedocs.io>`_

:Issues: Please report any bugs or issues on the `Issue Tracker <https://github.com/HTJense/cuneifit/issues>`_

.. image :: https://raw.githubusercontent.com/HTJense/cuneifit/refs/heads/main/docs/source/_static/banner.svg
   :target: https://cuneifit.readthedocs.io/
   :alt: No AI was used in the creation of this image, if you couldn't tell.

.. image :: https://github.com/HTJense/cuneifit/actions/workflows/testing.yaml/badge.svg?branch=main
   :target: https://github.com/HTJense/cuneifit/actions
.. image :: https://app.readthedocs.org/projects/cuneifit/badge/?version=latest
   :target: https://cuneifit.readthedocs.io
.. image :: https://github.com/HTJense/cuneifit/actions/workflows/formatting.yaml/badge.svg?branch=main
   :target: https://github.com/HTJense/cuneifit/actions

This is a collection of Differentiable Likelihoods and codes for Simons Observatory.

It currently contains a JAX implementation of `LAT_MFLike <https://github.com/simonsobs/LAT_MFLike/>`_ (and parts of `fgspectra <https://github.com/simonsobs/fgspectra>`_ which it relies on), as well a simple Gaussian Lensing likelihood based on the one from `SOLikeT <https://github.com/simonsobs/SOLikeT>`_.

*This code is in a highly volatile state and does not represent a finished product. Please take case and review your uses of data products and results, as exact numbers may be unreliable whilst the code is in development. Apologies for the fact that function signatures or class interfaces are constantly changing.*


Installation
============

You should be able to install the code by git cloning the repository and
installing the package.

.. code-block :: bash

    git clone git@github.com:HTJense/cuneifit.git
    cd cuneifit
    pip install .


Contributing
============

Anyone is free to open an issue or pull request on the Cuneifit repository.
Please refrain from contributing *any* AI- or LLM-written code. Cuneifit strives to be 100% written for humans, maintained by humans, and any content herein is 100% the responsibility of humans. If you would like to see a feature added but do not understand how to implement it yourself, please open an issue to request it, rather than asking an LLM to write a pull request for you. Thank you in advance.
