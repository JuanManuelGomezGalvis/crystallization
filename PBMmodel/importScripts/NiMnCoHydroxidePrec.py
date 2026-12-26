import math
# import time
import numpy as np
import importScripts.exceptions as exceptions
import importScripts.init_run as init_run
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from importScripts.momentCalc import adaptiveWheeler  # , wheeler
from importScripts.pointProcesses import growth as gr_module
from importScripts.pointProcesses import nucleation as nuc_module
from importScripts.pointProcesses import nucleateSize as nucSize_module
from importScripts.pointProcesses import aggregation as aggr_module
from importScripts.pointProcesses import aggrEfficiency as aggrEff_module
from importScripts import turbulence as turbulence_module


class zeroDModel(object):

    def __init__(self, equilibria, numOfNodes, cationConcRatios, aMassCrystal,
                 rhoCrystal, maxFuncEval, pbmDict, targetPH, turbDict, c_p,
                 env_conc):
        self.equilibria = equilibria
        self.numOfNodes = numOfNodes
        self.numOfMoments = 2*numOfNodes
        self.cationConcRatios = cationConcRatios
        self.aMassCrystal = aMassCrystal
        self.rhoCrystal = rhoCrystal
        self.maxFuncEval = maxFuncEval
        self.targetOH = 10**(targetPH - 14.0)
        self.countFuncEval = 0
        self.zeroSize = np.finfo(float).eps
        self.kv = math.pi / 6
        self.c_p = c_p
        self.env_conc = env_conc
        self.equil_t = np.zeros(20)
        self.equil_concs = np.zeros((20, 5))
        self.f_interp = None

        self.growth = None
        self.nucleation = None
        self.nucleateSize = None
        self.aggregation = dict()
        self.aggrEfficiency = None
        self.turbDissRate = None
        self.turbKineticEnergy = None
        self.createModels(pbmDict, turbDict)

        # needed only when diffusion-controlled mechanism is selected
        self.growth.set_ksp(cationConcRatios, equilibria.k_sp)

    def solveODE(self, p0, conc0, mom0, t0, finalTime, solverOpts):

        y0 = np.concatenate((p0, conc0, mom0))

        sol = solve_ivp(self.odeEqs, (t0, finalTime), y0,
                        events=(self.precProgress, self.timeMark,
                                self.precEnd),
                        **solverOpts)

        return sol

    def odeEqs(self, t, y):
        print("\nt: {}".format(t))
        # print("y: {}".format(y))

        if self.countFuncEval > self.maxFuncEval:
            # raise exceptions.MaxFuncEvalErr(self.maxFuncEval)
            return np.zeros(3 + self.numOfMoments)
        self.countFuncEval += 1
        # print(self.countFuncEval)

        aMassCrystal = self.aMassCrystal
        rhoCrystal = self.rhoCrystal

        numOfNodes = self.numOfNodes

        equil_t = self.equil_t

        env_p = y[:3]
        reactEnv_p = 1 - np.sum(env_p)

        weighted_conc = y[3:9]
        if reactEnv_p > 0 and np.all(weighted_conc > 0):
            concs = weighted_conc / reactEnv_p
            # equil_concs = self.equil_concs
            self.f_interp = interp1d(
                equil_t, self.equil_concs, axis=0, copy=True,
                bounds_error=False, fill_value='extrapolate',
                assume_sorted=True)

            equil_concs = self.f_interp(t)

            if np.all(equil_concs > 0.0) and \
                    np.all(equil_concs[:4] < concs[:4]):
                guess = -1.0*np.log10(equil_concs)
            else:
                guess = -1.0*np.log10(concs[:5])

            # Solve the equilibria to calculate supersaturation
            superSat, equil_concs = self.equilibria.solve(concs, guess)
            # self.equil_concs = equil_concs

            index_l = np.searchsorted(equil_t, t, side='left')
            index_r = np.searchsorted(equil_t, t, side='right')

            if index_l < equil_t.size:
                if index_l == index_r:
                    self.equil_concs = np.insert(
                        self.equil_concs[:index_l + 1, :], index_l,
                        [equil_concs], axis=0)

                    self.equil_t = np.insert(
                        self.equil_t[:index_l + 1], index_l, [t], axis=0)

                else:  # index_l < index_r
                    self.equil_concs[index_l, :] = equil_concs
                    self.equil_t[index_l] = t
            else:
                self.equil_concs = np.append(
                    np.delete(self.equil_concs, 0, axis=0),
                    [equil_concs], axis=0)

                self.equil_t = np.append(
                    np.delete(self.equil_t, 0, axis=0), [t], axis=0)

            if np.shape(self.equil_t)[0] > 20:
                self.equil_concs = np.delete(self.equil_concs, 0, axis=0)
                self.equil_t = np.delete(self.equil_t, 0, axis=0)

            # Calculate the time derivatives of the moments
            moments = y[9:] / reactEnv_p
        else:
            concs = np.zeros(6)
            superSat = 0.0
            # self.equil_concs = np.zeros(5)
            moments = np.zeros(numOfNodes*2)

        print('S = ', superSat)
        # time.sleep(5)
        # print(moments)

        # if (np.all(moments > 0.0)):
        if (moments[0] > 0.0 and moments[1] > 0.0):  # at least one node
            # print(math.log10(moments[0]))
            # print(moments[4] / moments[3])
            weights, nodes = adaptiveWheeler(moments, numOfNodes, t)
            # print(weights, nodes)
        else:
            weights = np.zeros(numOfNodes)
            nodes = np.full(numOfNodes, self.zeroSize)

        # Calculate the particle processes
        growthRates = np.zeros(numOfNodes)
        growthModel = self.growth
        metalTotalConc = np.sum(concs[:3])
        for i, node in enumerate(nodes):
            # growthRates[i] = growthModel.growthRate(superSat, node)
            growthRates[i] = growthModel.growthRate(
                superSat, node, metalTotalConc, aMassCrystal, rhoCrystal)

        nucRate = self.nucleation.nucleationRate(superSat)
        # print(nucRate)

        critSize = self.nucleateSize.nucSize(superSat)

        aggregationDict = self.aggregation
        aggrEffModel = self.aggrEfficiency
        weightByAggregation = np.zeros((numOfNodes, numOfNodes))
        epsilon = self.turbDissRate.epsilon(t)
        for i, (nodei, weighti) in enumerate(zip(nodes, weights)):
            for j in range(i + 1):
                nodej = nodes[j]

                if epsilon > 0.0:
                    L_eq = aggrEffModel.L_eq(nodei, nodej)
                    Db = aggrEffModel.update(epsilon) * L_eq
                    # print(Db)
                    G_Db = growthModel.growthRate(
                        superSat, Db, metalTotalConc, aMassCrystal, rhoCrystal)
                    # print(G_Db)

                    aggrEff_ij = aggrEffModel.Eff(
                        superSat, nodei, nodej, Db, G_Db)
                    print(aggrEff_ij)
                else:
                    aggrEff_ij = 0.0

                aggrRate = 0
                for kernelName in aggregationDict.keys():
                    aggrkernel = aggregationDict[kernelName]
                    if kernelName in ['Hydrodynamic']:
                        aggrkernel.update_C0(epsilon)
                        aggrRate += aggrkernel.aggregationRate(
                            superSat, nodei, nodej) * aggrEff_ij
                    else:
                        aggrRate += aggrkernel.aggregationRate(
                            superSat, nodei, nodej) * aggrEff_ij

                wByAggr_ij = weighti * weights[j] * aggrRate
                weightByAggregation[i, j] = wByAggr_ij
                if j < i:
                    weightByAggregation[j, i] = wByAggr_ij
        # print(weightByAggregation)

        # Calculate the time derivative of the volume-weighted moments
        dmdts = np.zeros(self.numOfMoments)
        # Add the effect of nucleation and growth to the moment derivatives
        for k, _ in enumerate(moments):
            if k > 0:
                dmdtk_g = 0
                for i, (node, weight) in enumerate(zip(nodes, weights)):
                    dmdtk_g += growthRates[i]*weight*(node**(k-1))

                dmdts[k] = k*dmdtk_g + nucRate*(critSize**k)

            else:
                dmdts[k] = nucRate

            if k != 3:
                dmdtk_a = 0
                for i, (nodei, weighti) in enumerate(zip(nodes, weights)):
                    nodeiToPow3 = nodei**3
                    nodeiToPowK = nodei**k
                    for j, nodej in enumerate(nodes):

                        dmdtk_a += weightByAggregation[i, j] \
                            * (0.5*((nodeiToPow3 + nodej**3)**(k / 3.0))
                               - nodeiToPowK)

                dmdts[k] += dmdtk_a

            dmdts[k] *= reactEnv_p

        # Volume-weighted rate of solid precipitation
        precRate = self.kv*dmdts[3]*rhoCrystal / aMassCrystal

        k_turb = self.turbKineticEnergy.k(t)
        if k_turb > 0.0:
            gamma = 0.25*self.c_p*epsilon / k_turb
        else:
            gamma = 0.0

        # Calculate the time derivative of the probabilities
        r_p = np.zeros(3)
        dpdts = np.zeros(3)
        for i, p in enumerate(env_p):
            r = gamma*p*(1 - p)
            r_p[i] = r
            dpdts[i] = -r

        # Calculate the time derivative of the volume-weighted concentrations
        env_conc = self.env_conc
        dcdts = np.zeros(6)
        for i, cationConcRatio in enumerate(self.cationConcRatios):
            dcdts[i] = -1.0*precRate*cationConcRatio + r_p[0] * env_conc[i]

        dcdts[3] = r_p[1] * env_conc[3]
        dcdts[4] = r_p[2] * env_conc[4]
        dcdts[5] = r_p[0] * env_conc[5]

        # Merge the derivatives as a single unknown vector
        dtdy = np.concatenate((dpdts, dcdts, dmdts))
        # print(y)
        # print(dtdy)
        # time.sleep(5)

        return dtdy

    def precEnd(self, t, y):
        # print('time_precEnd: ', t)
        reactEnv_p = 1 - np.sum(y[:3])
        if reactEnv_p > 0.5:
            concs = y[3:9] / reactEnv_p
            # equil_concs = self.equil_concs
            equil_concs = self.f_interp(t)
            if (np.all(equil_concs > 0.0)) and \
                    np.all(equil_concs[:4] < concs[:4]):
                guess = -1.0*np.log10(equil_concs)
            else:
                guess = -1.0*np.log10(concs[:5])

            superSat, _ = self.equilibria.solve(concs, guess, tol=1e-8)

            return superSat - 1.1
        else:
            return 1.0
    precEnd.terminal = True
    precEnd.direction = -1

    def precProgress(self, t, y):
        # print('time_precProgress: ', t)
        reactEnv_p = 1 - np.sum(y[:3])
        if reactEnv_p > 0.5:
            concs = y[3:9] / reactEnv_p
            # equil_concs = self.equil_concs
            equil_concs = self.f_interp(t)
            if (np.all(equil_concs > 0.0)) and \
                    np.all(equil_concs[:4] < concs[:4]):
                guess = -1.0*np.log10(equil_concs)
            else:
                guess = -1.0*np.log10(concs[:5])

            _, equil_concs = self.equilibria.solve(concs, guess, tol=1e-8)

            return equil_concs[-1]*reactEnv_p - self.targetOH
        else:
            return self.targetOH
    precProgress.direction = -1

    def timeMark(self, t, y):

        return t - 0.121
    timeMark.direction = 1

    def createModels(self, pbmDict, turbDict):

        subDictNames = ('growth', 'nucleation', 'nucleateSize', 'aggregation',
                        'aggrEfficiency', 'turbDissRate', 'turbKineticEnergy')
        modelModules = (gr_module, nuc_module, nucSize_module, aggr_module,
                        aggrEff_module) + (turbulence_module, )*2
        isList = (False, False, False, True, False) + (False, )*2
        dicts = (pbmDict, )*5 + (turbDict, )*2
        dictNames = ('PBM', )*5 + ('turbulence', )*2
        try:
            for subDictName, modelModule, isList_i, dict_, dictName in \
                    zip(subDictNames, modelModules, isList, dicts, dictNames):

                subDict = init_run.read_key(dict_, subDictName, dictName)
                if isList_i:
                    subDict = subDict if subDict else dict()
                    modelInstances = dict()
                    for modelName in subDict.keys():
                        model = getattr(modelModule, modelName)
                        modelInstances[modelName] = model(subDict[modelName])
                    setattr(self, subDictName, modelInstances)

                else:
                    modelName = init_run.read_key(subDict, 'type', subDictName)
                    model = getattr(modelModule, modelName)
                    setattr(self, subDictName, model(subDict))

        except AttributeError:
            raise exceptions.InputDictErr(dictName, 'invalidModel',
                                          line=modelName, keyName=subDictName)
