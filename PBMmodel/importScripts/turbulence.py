# import math
import numpy as np
import importScripts.init_run as init_run
from abc import ABC, abstractmethod
import os
import pandas as pd


# Turbulent dissipation rate
###############################################################################
# Turbulent dissipation abstract class
class TurbDissRate(ABC):

    def __init__(self):
        super().__init__()

    @abstractmethod
    def epsilon(self, t):
        pass


class FixedMean(TurbDissRate):

    def __init__(self, dict):
        self.epsilon_mean = init_run.strToFloat(
            init_run.read_key(dict, 'meanValue', 'turbDissRate')[0],
            'meanValue')

        super(FixedMean, self).__init__()

    def epsilon(self, t):

        return self.epsilon_mean


class SpatialProfile1(TurbDissRate):

    def __init__(self, dict):
        if "profile" in dict:
            self.timeVsEpsilon = np.asarray(dict["profile"], dtype=float)
        else:
            ods_path = os.path.join(os.path.dirname(__file__), '../../data/MIVM_turb_data.ods')
            df = pd.read_excel(ods_path, sheet_name='Epsilon', engine='odf', skiprows=4, usecols="D:E").dropna()
            self.timeVsEpsilon = np.array([df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy()], dtype=float)

        super(SpatialProfile1, self).__init__()

    def epsilon(self, t):

        xp = self.timeVsEpsilon[0, :]
        fp = self.timeVsEpsilon[1, :]
        eps = np.interp(t, xp, fp, right=0.0)

        return eps


class SpatialProfile2(TurbDissRate):

    def __init__(self, dict):
        self.timeVsEpsilon = np.array(
            )

        super(SpatialProfile2, self).__init__()

    def epsilon(self, t):

        xp = self.timeVsEpsilon[0, :]
        if t < xp[-1]:
            fp = self.timeVsEpsilon[1, :]
            eps = np.interp(t, xp, fp)
        else:
            eps = 0.0
            # eps = 93.68*math.exp(-97.22*t) + 3.771*math.exp(-24.94*t)

        return eps


# Turbulent kinetic rate
###############################################################################
# Turbulent kinetic rate abstract class
class TurbKineticEnergy(ABC):

    def __init__(self):
        super().__init__()

    @abstractmethod
    def k(self, t):
        pass


class FixedMeanK(TurbKineticEnergy):

    def __init__(self, dict):
        self.k_mean = init_run.strToFloat(
            init_run.read_key(dict, 'meanValue', 'turbKineticEnergy'),
            'meanValue')

        super(FixedMeanK, self).__init__()

    def k(self, t):

        return self.k_mean


class SpatialProfileK1(TurbKineticEnergy):

    def __init__(self, dict):
        if "profile" in dict:
            self.timeVsK = np.asarray(dict["profile"], dtype=float)
        else:
            ods_path = os.path.join(os.path.dirname(__file__), '../../data/MIVM_turb_data.ods')
            df = pd.read_excel(ods_path, sheet_name='TKE_k', engine='odf', skiprows=3, usecols="D:E").dropna()
            self.timeVsK = np.array([df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy()], dtype=float)

        super(SpatialProfileK1, self).__init__()

    def k(self, t):

        xp = self.timeVsK[0, :]
        fp = self.timeVsK[1, :]
        kappa = np.interp(t, xp, fp, right=0.0)

        return kappa


class SpatialProfileK2(TurbKineticEnergy):

    def __init__(self, dict):
        self.timeVsK = np.array(
            )

        super(SpatialProfileK2, self).__init__()

    def k(self, t):

        xp = self.timeVsK[0, :]
        if t < xp[-1]:
            fp = self.timeVsK[1, :]
            kappa = np.interp(t, xp, fp)
        else:
            kappa = 0.0

        return kappa
