# flake8: noqa

from .bao import BAO
from .bandpower_foregrounds import BandpowerForegrounds
from .cmb_like import MultiFrequency, CMBOnly, CMBNull
from .cosmopower import Cosmopower
from .lensing import Lensing
from .lensing_corrections import LensingCorrections
from .moped import Moped
from .pipeline import Pipeline
from .prior import Prior

from . import plots


def get_cobaya_class():
    from .cobaya import MultiFrequency_cobaya

    return MultiFrequency_cobaya
