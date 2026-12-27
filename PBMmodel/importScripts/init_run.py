import os
# import sys
import math
import yaml
import numpy as np
import pandas as pd
import importScripts.exceptions as exceptions
import importScripts.activity as activity
import importScripts.chemicalEquilibria as chemicalEquilibria


def initializer(caseDir, case_config=None):

    # Read input files
    try:
        fileName = 'caseSetup.yml'
        filePath = os.path.join(caseDir, fileName)

        if case_config is None:
            with open(filePath, 'r') as f:
                dict_case = yaml.safe_load(f)
        else:
            dict_case = case_config

        fileName = 'constantDict.yml'
        filePath = os.path.join(caseDir + '//constants', fileName)

        dict_prop = dict()
        with open(filePath, 'r') as f:
            dict_prop = yaml.safe_load(f)

    except FileNotFoundError:
        raise exceptions.FileNotFoundErr(filePath)

    ###########################################################################
    # Read atomic masses
    atomMassDict = read_subdict('atomicMass', dict_prop)
    atomicMass = list()
    atomicMass.append(strToFloat(read_key(atomMassDict, 'Ni', 'atomicMass'),
                      'Ni'))
    atomicMass.append(strToFloat(read_key(atomMassDict, 'Mn', 'atomicMass'),
                      'Mn'))
    atomicMass.append(strToFloat(read_key(atomMassDict, 'Co', 'atomicMass'),
                      'Co'))

    ###########################################################################
    # Read the start and final times for ODE integration
    input_ = read_input('startTime', dict_case)
    startTime = strToFloat(input_, 'startTime')

    input_ = read_input('finalTimes', dict_case)
    finalTimes = np.array([strToFloat(finalTime, 'finalTimes') for finalTime
                           in input_])

    # Read the change factor for the max_step of ode solver
    input_ = read_input('max_step_change_factor', dict_case)
    maxStepChangeFactor = strToFloat(input_, 'max_step_change_factor')

    # Read the limit for the max_step of ode solver
    input_ = read_input('max_step_limit', dict_case)
    maxStepLimit = strToFloat(input_, 'max_step_limit')

    ###########################################################################
    # Read the ode solver settings
    solverDict = read_subdict('odeSolver', dict_case)
    solverMethod = read_key(solverDict, 'method', 'odeSolver')
    relTol = strToFloat(read_key(solverDict, 'rtol', 'odeSolver'), 'rtol')
    solverOptions = {"method": solverMethod, "rtol": relTol}

    absTols = read_key(solverDict, 'atol', 'odeSolver')

    if isinstance(absTols, list):
        solverOptions["atol"] = np.array(
            [strToFloat(absTol, 'atol') for absTol in absTols])
    else:
        solverOptions["atol"] = strToFloat(absTols, 'atol')

    input_ = solverDict.pop('first_step', None)
    if input_:
        initialTimeStep = strToFloat(input_, 'first_step')
        solverOptions["first_step"] = initialTimeStep

    input_ = solverDict.pop('max_step', None)
    if input_:
        maxTimeStep = strToFloat(input_, 'max_step')
        solverOptions["max_step"] = maxTimeStep

    input_ = solverDict.pop('maxFuncEval', None)
    if input_:
        maxFuncEval = strToInt(input_, 'maxFuncEval')
    else:
        maxFuncEval = np.iinfo(int).max

    # Read the Newton-Raphson solver settings
    nRSolverDict = read_subdict('newtonRaphson', dict_case)
    maxIter = strToInt(read_key(nRSolverDict, 'maxIter', 'newtonRaphson'),
                       'maxIter')
    tol = strToFloat(read_key(nRSolverDict, 'tol', 'newtonRaphson'), 'tol')
    nRSolverOptions = {"maxIter": maxIter, "tol": tol}

    ###########################################################################
    # Read number of nodes
    pbmDict = read_subdict('PBM', dict_case)
    numOfNodes = strToInt(read_key(pbmDict, 'numOfNodes', 'PBM'), 'numOfNodes')

    ###########################################################################
    # Read operating conditions
    opDict = read_subdict('operatingCond', dict_case)

    # Feed flowrates
    flowrateDict = read_key(opDict, 'flowrate', 'operatingCond')

    feedNames = ['metals', 'NH3', 'NaOH']
    flowrates = np.zeros(len(feedNames))
    for i, feedName in enumerate(feedNames):
        flowrates[i] = strToFloat(
            read_key(flowrateDict, feedName, 'flowrate'), feedName)

    # Read the activity model from the caseSetup file
    activityDict = read_subdict('activityModel', dict_case)
    activityModelName = read_key(activityDict, 'type', 'activityModel')
    activityModel = getattr(activity, activityModelName)()

    # Read the initial conditions from the caseSetup file
    initCondDict = read_subdict('initialCond', dict_case)

    # Initial mixed concentrations
    initConcDict = read_key(initCondDict, 'concentrations', 'initialCond')

    typeInitConc = read_key(initConcDict, 'type', 'concentrations')

    compNames = ['Ni', 'Mn', 'Co', 'NH3', 'NaOH']
    if typeInitConc == 'database':
        expCase = read_key(initConcDict, 'case', 'concentrations')
        sampleTime = read_key(initConcDict, 'sampleTime', 'concentrations')
        expTable_DF = pd.read_pickle(
            os.path.join(caseDir, './database/expTable_DF.pkl'))
        mixedConc = expTable_DF.loc[expCase, compNames].to_numpy()
        pH_DF = pd.read_pickle(
            os.path.join(caseDir, './database/pH_DF.pkl'))
        targetPH = pH_DF.loc[(expCase, sampleTime), 'pH_equilibrium'] + 0.5

    elif typeInitConc == 'userDefined':
        mixedConc = np.zeros(len(compNames))
        for i, compName in enumerate(compNames):
            mixedConc[i] = strToFloat(read_key(
                initConcDict, compName, 'concentrations'), compName)

        input_ = read_key(opDict, 'targetPH', 'operatingCond')
        targetPH = strToFloat(input_, 'targetPH')

    else:
        raise exceptions.InputDictErr('concentrations', 'invalidType',
                                      line=typeInitConc, keyName='type')

    cationConcRatios = np.zeros(3)
    aMassCrystal = float(0)
    cationTotalConc = np.sum(mixedConc[0:3])
    for i, _ in enumerate(cationConcRatios):
        cationConcRatios[i] = mixedConc[i] / cationTotalConc
        aMassCrystal += cationConcRatios[i] * atomicMass[i]

    aMassCrystal += 2*(15.999 + 1.00784)

    equilibria = chemicalEquilibria.ChemicalEquilibria(
        cationConcRatios, nRSolverOptions, activityModel)

    # Initialize moments
    initMomentDict = read_key(initCondDict, 'moments', 'initialCond')

    distParamDict = read_key(initMomentDict, 'parameters', 'moments')

    volFrac = strToFloat(
        read_key(distParamDict, 'volumeFrac', 'parameters'), 'volumeFrac')
    meanLogDist = strToFloat(
        read_key(distParamDict, 'mean', 'parameters'), 'mean')
    stdLogDist = meanLogDist * strToFloat(
        read_key(distParamDict, 'stdByMean', 'parameters'), 'stdByMean')

    mom0 = momentLognorm(meanLogDist, stdLogDist, volFrac, 2*numOfNodes)

    # Read crystal properties
    crystPropDict = read_subdict('crystalProp', dict_case)
    rhoCrystal = strToFloat(
        read_key(crystPropDict, 'density', 'crystalProp'), 'density')

    # Read turbulence dict
    turbDict = read_subdict('turbulence', dict_case)

    # Read micromixing parameter
    micromixDict = read_subdict('micromixing', dict_case)
    c_p = strToFloat(read_key(micromixDict, 'c_phi', 'micromixing'), 'c_phi')

    # Environment initial probabilities and concentrations
    p0 = np.zeros(len(feedNames))
    totalFlowrate = np.sum(flowrates)
    for i, flowrate in enumerate(flowrates):
        p0[i] = flowrate / totalFlowrate

    # Concentrations in the environments
    env_conc = np.zeros(6)
    for i in range(3):
        env_conc[i] = mixedConc[i] / p0[0]
    env_conc[3] = mixedConc[3] / p0[1]
    env_conc[4] = mixedConc[4] / p0[2]
    env_conc[5] = np.sum(env_conc[0:3])

    return equilibria, startTime, finalTimes, maxStepChangeFactor, \
        numOfNodes, mixedConc, cationConcRatios, mom0, flowrates, targetPH, \
        atomicMass, aMassCrystal, rhoCrystal, solverOptions, maxFuncEval, \
        pbmDict, maxStepLimit, turbDict, c_p, p0, env_conc


# Function to check validity of the integer entered by user
def strToInt(_str, _name):
    try:
        _value = int(_str)
    except ValueError:
        print('\nError:\n"' + _name + '" should be an integer.')
        raise

    return _value


# Function to check validity of the value entered by user
def strToFloat(_str, _name):
    try:
        _value = float(_str)
    except ValueError:
        print('\nError:\nInvalid data is specified for "' + _name + '".')
        raise

    return _value


# Function to check if the required key exists
def read_key(_dict, _key, _dictName):
    try:
        _value = _dict[_key]
    except KeyError:
        raise exceptions.InputDictErr(_dictName, 'keyError', keyName=_key)

    return _value


def read_input(_key, _dict):
    try:
        _input = _dict[_key]
    except KeyError:
        raise exceptions.InputDictErr(_key, 'inputNotFound')

    return _input


def read_subdict(_subDictName, _dict):
    try:
        _subdict = _dict[_subDictName]
    except KeyError:
        raise exceptions.InputDictErr(_subDictName, 'dictNotFound')

    return _subdict


def momentLognorm(meanLog, stdLog, volFrac, nMoms):
    varLog = stdLog**2
    meanNorm = math.log((meanLog**2) / math.sqrt(varLog + meanLog**2))
    stdNorm = math.sqrt(math.log(varLog / (meanLog**2) + 1))
    varNorm = stdNorm**2

    # Number of bubbles (Moment of order 0)
    nTotal = 6.0*volFrac / math.exp(3.0*meanNorm + 9.0*varNorm/2.0) / math.pi

    moments = np.zeros(nMoms)

    for i, _ in enumerate(moments):
        moments[i] = nTotal*math.exp(i*meanNorm + 0.5*(i**2)*varNorm)

    return moments
