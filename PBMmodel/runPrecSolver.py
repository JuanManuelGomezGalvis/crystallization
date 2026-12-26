import inspect
import os
import sys
import traceback
import math
# import time  # argparse, importlib, inspect, traceback
import numpy as np
import matplotlib.pyplot as plt


# Entry to the main function
def main(argv):

    # Find location of the executed script
    frame = inspect.currentframe()
    filePath = inspect.getfile(frame)
    caseDir = os.path.realpath(os.path.abspath(os.path.dirname(filePath)))
    # Path to the import files
    importDir = os.path.join(caseDir, 'importScripts')

    # Start the calculations
    try:
        import importScripts.exceptions as exceptions
        from importScripts.init_run import initializer

        equilibria, startTime, finalTimes, maxStepChangeFactor, numOfNodes, \
            mixedConc, cationConcRatios, mom0, flowrates, targetPH, \
            atomicMass, aMassCrystal, rhoCrystal, solverOptions, \
            maxFuncEval, pbmDict, maxStepLimit, turbDict, c_p, \
            p0, env_conc = initializer(caseDir)

        # print(mom0)

        from importScripts.NiMnCoHydroxidePrec import zeroDModel

        precModel = zeroDModel(
            equilibria, numOfNodes, cationConcRatios, aMassCrystal, rhoCrystal,
            maxFuncEval, pbmDict, targetPH, turbDict, c_p, env_conc)

        sol = precModel.solveODE(
            p0, np.zeros(6), mom0, startTime, finalTimes[0], solverOptions)

        solTimes = sol.t
        solP = sol.y[0:3, :]
        solConcs = sol.y[3:9, :]
        solMoments = sol.y[9:, :]

        t_precProgress = []
        y_precProgress = []
        t_timeMark = []
        y_timeMark = []

        t_events = sol.t_events
        y_events = sol.y_events
        if t_events[0].size > 0:
            t_precProgress.append(t_events[0][0])
            y_precProgress = y_events[0][0]

        if t_events[1].size > 0:
            t_timeMark.append(t_events[1][0])
            y_timeMark = y_events[1][0]

        nSolve = finalTimes.size
        for i in range(nSolve - 1):
            # check if the solver successfully reached the end of tspan
            if sol.status == 0:
                solverOptions["first_step"] = np.diff(solTimes[-2:])[0]
                solverOptions["max_step"] = \
                    min(solverOptions["max_step"]*maxStepChangeFactor,
                        maxStepLimit)

                sol = precModel.solveODE(
                    solP[:, -1], solConcs[:, -1], solMoments[:, -1],
                    finalTimes[i], finalTimes[i + 1], solverOptions)

                solTimes = np.concatenate((solTimes, sol.t), axis=0)
                solP = np.concatenate((solP, sol.y[0:3, :]), axis=1)
                solConcs = np.concatenate((solConcs, sol.y[3:9, :]), axis=1)
                solMoments = np.concatenate((solMoments, sol.y[9:, :]), axis=1)

                t_events = sol.t_events
                y_events = sol.y_events
                if t_events[0].size > 0 and not t_precProgress:
                    t_precProgress.append(t_events[0][0])
                    y_precProgress = y_events[0][0]

                if t_events[1].size > 0 and not t_timeMark:
                    t_timeMark.append(t_events[1][0])
                    y_timeMark = y_events[1][0]

            elif sol.status == 1:
                break
            else:
                raise exceptions.IntegrationFailedErr()

        if sol.status == -1:
            raise exceptions.IntegrationFailedErr()

        superSat = np.zeros(solConcs.shape[1])
        concOH = np.zeros(solConcs.shape[1])
        equil_conc = np.zeros(5)
        for i, _ in enumerate(superSat):
            reactEnv_p = 1 - np.sum(solP[:, i])
            if reactEnv_p > 1e-4:
                concs = solConcs[:, i] / reactEnv_p

                if (np.all(equil_conc > 0.0)):
                    guess = -1.0*np.log10(equil_conc)
                else:
                    guess = -1.0*np.log10(concs[0:5])

                superSat_i, equil_conc = equilibria.solve(concs, guess)
                superSat[i] = superSat_i
                concOH[i] = equil_conc[-1]

        from importScripts.momentCalc import adaptiveWheeler  # , wheeler

        weights = np.zeros((numOfNodes, solTimes.size))
        nodes = np.zeros((numOfNodes, solTimes.size))
        for i, t in enumerate(solTimes):
            reactEnv_p = 1 - np.sum(solP[:, i])
            if reactEnv_p > 1e-4:
                moments = solMoments[:, i] / reactEnv_p
                if (np.all(moments > 0.0)):
                    weights[:, i], nodes[:, i] = \
                        adaptiveWheeler(moments, numOfNodes, t)

        print('\n')
        print('Final Concentrations: ', solConcs[:, -1])
        print('Final Moments: ', solMoments[:, -1])
        print('Mean size: ', solMoments[4, -1] / solMoments[3, -1])
        print(t_precProgress, y_precProgress)
        print(t_timeMark, y_timeMark)

        with open(os.path.join(caseDir, '0D_Model.txt'), 'w') as outfile:
            outfile.write(np.array2string(solConcs[:, -1]) + '\n')
            outfile.write(np.array2string(solMoments[:, -1]) + '\n')
            outfile.write(
                np.array2string(solMoments[4, -1] / solMoments[3, -1]) + '\n')
            # outfile.write(np.array2string(t_events[0]) + '\n')
            # outfile.write(np.array2string(y_events[0]) + '\n')
            outfile.write(np.array2string(np.asarray(t_precProgress)) + ' ')
            outfile.write(np.array2string(np.asarray(y_precProgress)) + '\n')
            outfile.write(np.array2string(np.asarray(t_timeMark)) + ' ')
            outfile.write(np.array2string(np.asarray(y_timeMark)) + '\n')

        checkMassBalance(
            solConcs[:, -1], solMoments[3, -1], solP[:, -1], mixedConc,
            env_conc, cationConcRatios, atomicMass, rhoCrystal, aMassCrystal)

        saveSolution(
            solTimes, solP, solConcs, solMoments, superSat, concOH, weights,
            nodes, caseDir)

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            compNames = ['Ni', 'Mn', 'Co', 'NH3', 'OH']
            plotSolution(
                solTimes, solP, solConcs, solMoments, superSat, concOH,
                weights, nodes, compNames, numOfNodes)

    # If the necessary files to be imported are not found in the
    # .\caseDir\importScripts
    except ImportError as e:
        print(str(e))
        print('\nThe above python script is not found in the following'
              + 'address:\n' + importDir)
    # All other exceptions raised during calculation will be processed here
    except Exception as e:
        # List of handled exceptions:
        exceptionClasses = ['InputDictErr', 'FileNotFoundErr', 'ValueError',
                            'RealizabilityErr', 'MaxFuncEvalErr',
                            'IntegrationFailedErr']
        # If the exception is among handled exceptions,
        # print the prepared error message
        if e.__class__.__name__ in exceptionClasses:
            print(str(e))
            sys.exit(1)
        # If the exception is not foreseen,
        # print the exception message and traceback for debugging
        else:
            print(e.__class__.__name__)
            e = exceptions.create_unhandled_exception(e)
            print(str(e))
            traceback.print_exc()
            sys.exit(1)
    finally:
        print('\n')


def checkMassBalance(concs, moment3, p, conc0, env_conc, cationConcRatios,
                     atomicMass, rhoCrystal, aMassCrystal):

    conc0 = np.append(conc0, np.sum(conc0[0:3]))

    concFinal = np.zeros(6)
    for i in range(3):
        concFinal[i] = env_conc[i] * p[0] + concs[i]
    concFinal[3] = env_conc[3] * p[1] + concs[3]
    concFinal[4] = env_conc[4] * p[2] + concs[4]
    concFinal[5] = np.sum(env_conc[0:3]) * p[0] + concs[5]

    massConc0 = np.zeros(3)
    massConcFinal = np.zeros(3)
    for i, (concFinal_i, conc0_i, atomicMass_i) in \
            enumerate(zip(concFinal[0:3], conc0[0:3], atomicMass)):
        massConc0[i] = conc0_i * atomicMass_i
        massConcFinal[i] = concFinal_i * atomicMass_i

    massConcCrystal = moment3 * rhoCrystal * math.pi / 6.0

    massConcErrors = np.zeros(3)
    for i, (massConc0_i, massConcFinal_i, atomicMass_i, cationConcRatio) in \
            enumerate(zip(massConc0, massConcFinal, atomicMass,
                          cationConcRatios)):
        massConcErrors[i] = massConc0_i - massConcFinal_i \
                            - massConcCrystal * cationConcRatio * atomicMass_i\
                            / aMassCrystal

    print('mass balance errors for metals: ', massConcErrors)

    outStr = 'mass balance errors for NH3, Na and SO4: '
    for i in range(3, 6):
        outStr += ' ' + str(concFinal[i] - conc0[i])
    print(outStr, '\n')


def plotSolution(t, p, concs, moments, superSat, concOH, weights, nodes,
                 compNames, numOfNodes):

    plt.rc('text', usetex=False)
    plt.rc('font',
           **{'family': 'serif', 'sans-serif': ['Arial'], 'style': 'normal'})
    plt.rc('axes.formatter', useoffset=False)
    plt.rcParams['ps.usedistiller'] = 'xpdf'
    plt.rcParams['xtick.labelsize'] = 11
    plt.rcParams['ytick.labelsize'] = 11
    plt.rcParams['axes.linewidth'] = 1
    plt.rcParams['xtick.direction'] = 'in'
    plt.rcParams['ytick.direction'] = 'in'

    lineWidth = 1.5

    reactEnv_p = 1 - np.sum(p, axis=0)

    figConc, axArrConc = plt.subplots(3, 1, figsize=(5, 9), sharex=True)
    for k, ax in enumerate(axArrConc.flatten()):
        compName = compNames[k]
        ax.plot(t, concs[k, :] / reactEnv_p, linewidth=lineWidth, zorder=2)
        ax.set_ylabel(r'$\mathrm{C_{' + '{}'.format(compName) + '}}$'
                      + r' $\mathrm{(\frac{mol}{m^3})}$', fontsize=13)
        ax.yaxis.labelpad = 5
    axArrConc.flatten()[-1].set_xlabel("time", fontsize=13)
    figConc.tight_layout()

    if 'OH' in compNames:
        figOH, axArrOH = plt.subplots(2, 1, figsize=(5, 6), sharex=True)
        axArrOH[0].plot(t, concOH, zorder=2)
        axArrOH[0].set_ylabel('[OH]' + r' $\mathrm{(\frac{mol}{m^3})}$',
                              fontsize=13)
        axArrOH[0].yaxis.labelpad = 5
        axArrOH[1].plot(t, 14 + np.log10(concOH), zorder=2)
        axArrOH[1].set_ylabel(r'pH', fontsize=13)
        axArrOH[1].yaxis.labelpad = 5
        axArrOH[1].set_xlabel("time", fontsize=13)
        figOH.tight_layout()

    figSupSat = plt.figure(figsize=(6, 4))
    axSupSat = figSupSat.add_subplot(1, 1, 1)
    axSupSat.plot(t, superSat, zorder=2)
    axSupSat.set_ylabel(r'supersaturation', fontsize=13)
    axSupSat.yaxis.labelpad = 5
    axSupSat.set_xlabel("time", fontsize=13)
    figSupSat.tight_layout()

    figMom, axArrMom = plt.subplots(2, numOfNodes, figsize=(4*numOfNodes, 6),
                                    sharex=True)
    for k in range(2*numOfNodes):
        ax = axArrMom.flatten()[k]
        ax.plot(t, moments[k, :] / reactEnv_p, zorder=2)
        ax.set_ylabel(r'$m_{0}$'.format(str(k)), fontsize=13, rotation=0)
        ax.yaxis.labelpad = 10
        if k >= numOfNodes:
            ax.set_xlabel("time", fontsize=13)
    figMom.tight_layout()

    figMomRatio, axArrMomRatio = plt.subplots(2, numOfNodes, sharex=True,
                                              figsize=(4*numOfNodes, 6))
    moment0 = moments[0, :]
    for k in range(1, 2*numOfNodes):
        ax = axArrMomRatio.flatten()[k]
        ax.plot(t, moments[k, :] / moment0, zorder=2)
        ax.set_ylabel(r'$\frac{' + r'm_{0}'.format(str(k)) + r'}{m_0}$',
                      fontsize=13, rotation=0)
        ax.yaxis.labelpad = 10
        if k >= numOfNodes:
            ax.set_xlabel("time", fontsize=13)
    figMomRatio.tight_layout()

    figNode, axArrNode = plt.subplots(1, numOfNodes, figsize=(5*numOfNodes, 4),
                                      sharex=True)
    for k in range(numOfNodes):
        ax = axArrNode.flatten()[k]
        axTwin = ax.twinx()
        ax.plot(t, nodes[k, :], '-b', zorder=2)
        axTwin.plot(t, weights[k, :], '-r', zorder=2)
        ax.set_ylabel(r'$L_{0}$'.format(str(k)), fontsize=13, color='blue',
                      rotation=0)
        axTwin.set_ylabel(r'$W_{0}$'.format(str(k)), fontsize=13, color='red',
                          rotation=0)
        ax.yaxis.labelpad = 10
        axTwin.yaxis.labelpad = 10
        ax.set_xlabel("time", fontsize=13)
    figNode.tight_layout()

    figP = plt.figure(figsize=(5, 3))
    axP = figP.add_subplot(1, 1, 1)
    for i in range(3):
        axP.plot(t, p[i, :], zorder=2)
        axP.set_ylabel(r'probabilities', fontsize=13)
        axP.yaxis.labelpad = 5
        axP.set_xlabel("time", fontsize=13)
    figP.tight_layout()

    plt.show()


def saveSolution(t, p, concs, moments, superSat, concOH, weights, nodes,
                 caseDir):

    os.makedirs(os.path.join(caseDir, './0D_model_output/'), exist_ok=True)

    saveDir = os.path.join(caseDir, './0D_model_output/')

    np.save(os.path.join(saveDir, 'time'), t)
    np.save(os.path.join(saveDir, 'p'), p)
    np.save(os.path.join(saveDir, 'concs'), concs)
    np.save(os.path.join(saveDir, 'moments'), moments)
    np.save(os.path.join(saveDir, 'superSat'), superSat)
    np.save(os.path.join(saveDir, 'concOH'), concOH)
    np.save(os.path.join(saveDir, 'weights'), weights)
    np.save(os.path.join(saveDir, 'nodes'), nodes)


# Python starts the program from here because it is the only executable code
# at indentation level 0. Python checks if the code is executed as a script
# and not imported by other scripts
if __name__ == "__main__":
    # If it is executed as script, it calls function "main" with arguments
    # entered by the user
    main(sys.argv[1:])
