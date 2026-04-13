# Setup the matplotlib graphics library and configure it to show figures inline in the notebook
import numpy as np
from qutip import *
from tqdm import tqdm
import math
import matplotlib.pyplot as plt
import time
from qutip import parallel_map
from scipy.optimize import curve_fit

#Defining operators

#bosonic mode
def a(N_Fock): #annihilation operator
    return tensor(destroy(N_Fock), qeye(2)) 
def adag(N_Fock):
    return a(N_Fock).dag()
def na(N_Fock):
    return adag(N_Fock) * a(N_Fock)

#qubit
def sm(N_Fock): #Sigma minus ladder operator
    return tensor(qeye(N_Fock), destroy(2)) 
def sp(N_Fock): 
    return sm(N_Fock).dag()
def sz(N_Fock): #Sigma z operator
    return 2*sp(N_Fock)*sm(N_Fock) - tensor(qeye(N_Fock), qeye(2))
##########################################################
def Hd_coeff(t, args):
    return args['Omega_d'] * np.cos(t*args['omega_d'])
##########################################################
def H(omega_m, r_sq, omega_q, dis_coup, JC_coup, N_Fock):
    
    A_mag = omega_m * np.cosh(2*r_sq) 
    B_mag = omega_m/2 * np.sinh(2*r_sq)
    
    Hm = A_mag * na(N_Fock) + B_mag * a(N_Fock)**2 + np.conj(B_mag) * adag(N_Fock)**2 #Magnon term
    Hq = omega_q/2 * sz(N_Fock) #Qubit term
    Hi_dis = dis_coup * na(N_Fock) * sz(N_Fock) #Dispersive interaction term
    Hi_JC = JC_coup * (adag(N_Fock) + a(N_Fock)) * (sm(N_Fock) + sp(N_Fock))
    #JC_coup * (adag(N_Fock)*sm(N_Fock) + a(N_Fock)*sp(N_Fock))
    Hi = Hi_dis + Hi_JC #full interaction term
    Hd = sm(N_Fock) + sp(N_Fock) #driving term
    
    return [Hm + Hq + Hi, [Hd, Hd_coeff]]
##########################################################
def H(omega_m, r_sq, omega_q, dis_coup, JC_coup, N_Fock):
    
    A_mag = omega_m * np.cosh(2*r_sq) 
    B_mag = omega_m/2 * np.sinh(2*r_sq)
    
    Hm = A_mag * na(N_Fock) + B_mag * a(N_Fock)**2 + np.conj(B_mag) * adag(N_Fock)**2 #Magnon term
    Hq = omega_q/2 * sz(N_Fock) #Qubit term
    Hi_dis = dis_coup * na(N_Fock) * sz(N_Fock) #Dispersive interaction term
    Hi_JC = JC_coup * (adag(N_Fock) + a(N_Fock)) * (sm(N_Fock) + sp(N_Fock))
    #JC_coup * (adag(N_Fock)*sm(N_Fock) + a(N_Fock)*sp(N_Fock))
    Hi = Hi_dis + Hi_JC #full interaction term
    Hd = sm(N_Fock) + sp(N_Fock) #driving term
    
    return [Hm + Hq + Hi, [Hd, Hd_coeff]]
##########################################################
def H_cav(omega_c, omega_q, dis_coup, JC_coup, N_Fock):
    Hc = omega_c * na(N_Fock) #Photon cavity term
    Hq = omega_q/2 * sz(N_Fock) #Qubit term
    Hi_dis = dis_coup * na(N_Fock) * sz(N_Fock) #Interaction term
    Hi_JC = JC_coup * (sm(N_Fock)*adag(N_Fock) + sp(N_Fock)*a(N_Fock)) #Jaynes-Cummings interaction
    Hi = Hi_dis + Hi_JC #full interaction term
    Hd = sm(N_Fock) + sp(N_Fock) #driving Hamiltonian
    #return [Hc + Hq + Hi, [Hd, Hd_coeff]] #Total Hamiltonian
    return [Hc + Hq + Hi, [Hd, 'Omega_d * cos(t*omega_d)']] #Total Hamiltonian
##########################################################
# String based time-dependent Hamiltonian
#def H(omega_m, r_sq, omega_q, dis_coup, JC_coup, N_Fock):
#Wrong A and B coefficients!    
#    A_mag = omega_m*np.sqrt(1+np.tanh(2*r_sq)**2)
#    B_mag = omega_m/2*np.tanh(2*r_sq)
    
#    Hm = A_mag * na(N_Fock) + B_mag * a(N_Fock)**2 + np.conj(B_mag) * adag(N_Fock)**2 #Magnon term
#    Hq = omega_q/2 * sz(N_Fock) #Qubit term
#    Hi_dis = dis_coup * na(N_Fock) * sz(N_Fock) #Dispersive interaction term
#    Hi_JC = JC_coup * (sm(N_Fock)*adag(N_Fock) + sp(N_Fock)*a(N_Fock)) #Jaynes-Cummings interaction
#    Hi = Hi_dis + Hi_JC #full interaction term
#    Hd = sm(N_Fock) + sp(N_Fock) #driving term
    
#    return [Hm + Hq + Hi, [Hd, 'Omega_d * cos(t*omega_d)']]
###########################################################
def H_rwa(omega_m, r_sq, omega_q, dis_coup, Rabi_freq, omega_d, N_Fock):
    
    A_mag = omega_m/np.sqrt(1-np.tanh(2*r_sq)**2)
    B_mag = omega_m/2*np.sinh(2*r_sq)
    
    Hm = A_mag * na(N_Fock) + B_mag * a(N_Fock)**2 + np.conj(B_mag) * adag(N_Fock)**2 #Magnon term
    Hq = (omega_q-omega_d)/2 * sz(N_Fock) #Qubit term
    Hi = dis_coup * na(N_Fock) * sz(N_Fock) #Dispersive interaction term
    Hd = Rabi_freq*(sm(N_Fock) + sp(N_Fock)) #driving term
    
    H = Hm + Hq + Hi + Hd
    
    return H
###########################################################    
def qubit_evol(Hamiltonian, timelist, gamma_qubit, Rabi_freq, w_drive, exc):
    
    N_basis = dims(Hamiltonian[0])[0][0]
    psi_initial = Hamiltonian[0].eigenstates()[1][exc]
    
    evol = mesolve(Hamiltonian, psi_initial, timelist, [np.sqrt(gamma_qubit) * sm(N_basis)], [sp(N_basis)*sm(N_basis)], args={'Omega_d': Rabi_freq, 'omega_d': w_drive}).expect[0]
    
    return evol
##############################################################    
def spectroscopy(Hamiltonian, timelist, freq_range, gamma_qubit, Rabi_freq, exc):

    N_basis = dims(Hamiltonian[0])[0][0]
    psi_initial = Hamiltonian[0].eigenstates()[1][exc]
    
    amplitude=[]
    
    for w in tqdm(freq_range): 
        amplitude.append(mesolve(Hamiltonian, psi_initial, timelist, [np.sqrt(gamma_qubit) * sm(N_basis)],
                            [sz(N_basis)], args={'Omega_d': Rabi_freq, 'omega_d': w}).expect[0][len(timelist)-1])
    
    return amplitude
#################################################################
def amplitude(w, Hamiltonian, timelist, gamma_qubit, Rabi_freq, exc, opts_boolean = False):
    opts = Options(rhs_reuse=opts_boolean)
    N_basis = dims(Hamiltonian[0])[0][0]
    psi_initial = Hamiltonian[0].eigenstates()[1][exc]

    a = mesolve(Hamiltonian, psi_initial, timelist, [np.sqrt(gamma_qubit) * sm(N_basis)],
                                     [sz(N_basis)], args={'Omega_d': Rabi_freq, 'omega_d': w}, options = opts).expect[0][len(timelist)-1]
    return a
#################################################################
def time_density(Hamiltonian, timelist, gamma_qubit, Rabi_freq, w_drive, exc):
    
    N_basis = dims(Hamiltonian[0])[0][0]
    psi_initial = Hamiltonian[0].eigenstates()[1][exc]
    
    evol = mesolve(Hamiltonian , psi_initial, timelist, 
                   [np.sqrt(gamma_qubit) * sm(N_basis)], [], args={'Omega_d': Rabi_freq, 'omega_d': w_drive}).states
    pn_time = []
    for n in range(N_basis):
        pn_t = []
        for t in range(len(timelist)):
            pn_t.append(np.real(evol[t].ptrace(0)[n][0][n]))
        pn_time.append(pn_t) 
    return np.array(pn_time)
##################################################################
def num_a_state(N_basis, N_exc):
    return tensor(qutip.basis(N_basis, N_exc), qutip.basis(2, 0))
##################################################################
def coherent_state(N_Fock, N_average):
    return tensor(qutip.coherent(N_Fock, np.sqrt(N_average)), qutip.basis(2, 0))
##################################################################
def squeezed_vacuum(r_sq,N_basis):
    vac = np.zeros(N_basis)
    for n in range(int(N_basis/2)):
        vac[2*n] = (1/np.sqrt(np.cosh(r_sq)) * np.sqrt(math.factorial(2*n))/(2**n*math.factorial(n)) * np.tanh(r_sq)**n)**2
    return vac
#################################################################
#arguments: 
def stability_check(omega_m, r_sq, omega_q, dis_coup, JC_coup, gamma_qubit, Rabi_freq, N_Fock, N_range, exc):
    #timescale
    if (dis_coup>gamma_qubit):
        T = 15/gamma_qubit
    else:
        T = 15/dis_coup
    tlist = np.linspace(0, T, 1000)
    freq_range = np.linspace(omega_q - dis_coup, omega_q + (N_range*2-1)*dis_coup, (2*N_range)*10)
    H_sim = H(omega_m, r_sq, omega_q, dis_coup, JC_coup, N_Fock)
    
    #checking truncation
    psi = H_sim[0].eigenstates()[1][exc].ptrace(0)
    psi_test = H(omega_m, r_sq, omega_q, dis_coup, JC_coup, 1000)[0].eigenstates()[1][exc].ptrace(0)
    pn, pn_test, pn_mag = [], [], [] 
    psi_mag = H(omega_m, r_sq, omega_q, 0, 0, 1000)[0].eigenstates()[1][exc].ptrace(0)
    for n in range(N_Fock):
        pn.append(np.real(psi[n][0][n]))
        pn_test.append(np.real(psi_test[n][0][n]))
        pn_mag.append(np.real(psi_mag[n][0][n]))
    
    #Qubit expectation value
    wd_arr = [omega_q, omega_q + Rabi_freq/2, omega_q + dis_coup]
    wd_label = [r'$\Delta=0$', r'$\Delta=\Omega_d/2$', r'$\Delta=\chi$']
    result = [[],[],[]]
    for i in tqdm(range(len(wd_arr))):
        result[i] = qubit_evol(H_sim, tlist, gamma_qubit, Rabi_freq, wd_arr[i], exc)

    #magnon state evolution
    test = [[],[],[]]
    for i in tqdm(range(len(wd_arr))):
        test[i] = time_density(H_sim, tlist, gamma_qubit, Rabi_freq, wd_arr[i], exc)
        
    #Plot with all
    fig, axes = plt.subplots(2,3,figsize=(26,14))
    #truncation   
    axes[0,0].set_ylabel(r'$|p_n|^2$', fontsize = 18)
    axes[0,0].set_xlabel(r'number states', fontsize = 18)
    axes[0,0].bar(range(N_Fock), pn, alpha = 0.5, label = '{}{}'.format('$N_\mathrm{trunc}=$', N_Fock))
    axes[0,0].bar(range(N_Fock), pn_test, alpha = 0.5, label = '$N_\mathrm{trunc}=1000$')
    axes[0,0].bar(range(N_Fock), pn_mag, alpha = 0.5, label = '$N_\mathrm{trunc}=1000$, $\chi=0$')
    axes[0,0].set_title('Magnon State Truncation', fontsize = 20)
    axes[0,0].tick_params(labelsize = 14) 
    plt.sca(axes[0,0])
    plt.legend(fontsize = 14)

    #Qubit
    for i in range(len(wd_arr)):
        axes[0,1].plot(tlist, result[i], label = wd_label[i])
    axes[0,1].set_xlabel(r'$t$', fontsize = 18)
    axes[0,1].set_ylabel(r'$\langle \sigma_z \rangle$', fontsize = 18)
    axes[0,1].tick_params(labelsize = 14) 
    axes[0,1].set_title('Qubit evolution', fontsize = 20)
    plt.sca(axes[0,1])
    plt.xticks([0,10/gamma_qubit,10/dis_coup], [0, '10/$\gamma_q$', '10/$\chi$'])
    plt.legend(fontsize=14)

    #Magnon
    for i in range(len(wd_arr)):
        axes[0,2].plot(tlist, test[i][0], label = wd_label[i])
    axes[0,2].set_xlabel(r'$t$', fontsize = 18)
    #axes[0,2].set_ylabel(r'$\langle \sigma_z \rangle$', fontsize = 18)
    axes[0,2].tick_params(labelsize = 14) 
    axes[0,2].set_title('Magnon $n=0$ state evolution', fontsize = 20)
    plt.sca(axes[0,2])
    if (dis_coup>gamma_qubit):
        plt.xticks([0,10/gamma_qubit,10/dis_coup, T], [0, '10/$\gamma_q$', '10/$\chi$', '15/$\gamma_q$'])
    else:
        plt.xticks([0,10/gamma_qubit,10/dis_coup, T], [0, '10/$\gamma_q$', '10/$\chi$', '15/$\chi$'])
    plt.legend(fontsize=14)

    axes[1,0].set_ylabel(r'$t$', fontsize = 18)
    for i in range(len(wd_arr)):
        im = axes[1,i].imshow(test[i].T, origin='lower', aspect = 'auto', interpolation = 'none', vmin = 0, vmax = 1, cmap = 'YlGnBu')
        axes[1,i].set_xlabel(r'$n$', fontsize = 18)
        axes[1,i].tick_params(labelsize = 14) 
        axes[1,i].set_title('{}{}'.format('Magnon state evolution at ',wd_label[i]), fontsize = 20)
        plt.sca(axes[1,i])
        if (dis_coup>gamma_qubit):
            T = 15/gamma_qubit
            plt.yticks([0,len(tlist)-1], [0, '15/$\gamma_q$'])
        else:
            plt.yticks([0,len(tlist)-1], [0, '15/$\chi$'])
    plt.show()
##########################################################################
def distr(Hamiltonian, N_plot, exc):
    psi = Hamiltonian[0].eigenstates()[1][exc].ptrace(0)
    pn = [] 
    for n in range(N_plot):
        pn.append(np.real(psi[n][0][n]))
    return pn
#########################################################################
def distr_norm(Hamiltonian, omega_q, dis_coup, max_val, N_plot, exc):
    pn = distr(Hamiltonian, N_plot, exc)
    freq = []
    max_theory = max(pn) 
    max_simulation = max_val + 1
    pn_normalized = np.zeros(N_plot)
    for n in range(N_plot):
        pn_normalized[n] = max_simulation/max_theory * pn[n] 
        freq.append(omega_q + 2*dis_coup*n)   
    return freq, pn_normalized
#########################################################################
def distr_r_eff(omega_m, r_sq, omega_q, dis_coup, max_val, N_basis, N_plot, exc):
    
    A = omega_m * np.cosh(2*r_sq)
    B = omega_m/2 * np.sinh(2*r_sq)
    wm_ee = np.sqrt((A+dis_coup)**2 - 4*(B)**2)
    wm_gg = np.sqrt((A-dis_coup)**2 - 4*(B)**2)
    r_eff = 1/2 * (np.arctanh((2*B)/(A-dis_coup)) - np.arctanh((2*B)/(A+dis_coup)))
    
    pn = distr(H(omega_m, r_eff, omega_q, 0, 0, N_basis), N_plot, exc)
    freq = []
    max_theory = max(pn) 
    pn_normalized = np.zeros(N_plot)
    for n in range(N_plot):
        pn_normalized[n] = max_val/max_theory * pn[n] 
        freq.append(omega_q + (wm_ee - wm_gg)/2 - dis_coup + n*wm_ee)   
    return freq, pn_normalized
########################################################################
def distr_r_eff_nn(omega_m, r_sq, omega_q, dis_coup, N_basis, N_plot, exc):
    
    A = omega_m * np.cosh(2*r_sq)
    B = omega_m/2 * np.sinh(2*r_sq)
    wm_ee = np.sqrt((A+dis_coup)**2 - 4*(B)**2)
    wm_gg = np.sqrt((A-dis_coup)**2 - 4*(B)**2)
    r_eff = 1/2 * (np.arctanh((2*B)/(A-dis_coup)) - np.arctanh((2*B)/(A+dis_coup)))
    
    pn = distr(H(omega_m, r_eff, omega_q, 0, 0, N_basis), N_plot, exc)
    freq = []
    for n in range(N_plot):
        freq.append(omega_q + (wm_ee - wm_gg)/2 - dis_coup + n*wm_ee)   
    return freq, pn
########################################################################
def plot_spectrum(omega_m, r_sq, omega_q, dis_coup, JC_coup, gamma_qubit, Rabi_freq, N_Fock, N_range, N_step, exc):
    if (dis_coup>gamma_qubit):
        T = 15/gamma_qubit
    else:
        T = 15/dis_coup
    tlist = np.linspace(0, T, 1000)
    freq_range = np.linspace(omega_q - dis_coup, omega_q + (N_range*2-1)*dis_coup, (2*N_range)*10)
    H_sim = H(omega_m, r_sq, omega_q, dis_coup, JC_coup, N_Fock)

    start_time = time.perf_counter()
    evol = qubit_evol(H_sim, tlist, gamma_qubit, Rabi_freq, omega_q + (N_range*2-1)*dis_coup, exc)
    end_time = time.perf_counter()
    print('{}{}'.format('run time (at highest frequency) in minutes: ', (end_time-start_time)/(60)))

    args = {'Hamiltonian': H_sim, 'timelist':tlist, 'gamma_qubit':gamma_qubit, 'Rabi_freq':Rabi_freq, 'exc':exc}
    start_time = time.perf_counter()
    spectrum = parallel_map(amplitude, freq_range, task_kwargs = args)
    end_time = time.perf_counter()
    print('{}{}'.format('run time (full spectroscopy) in minutes: ', (end_time-start_time)/60))

    #Print arguments
    args = {'wm':omega_m, 'r':r_sq, 'wq':omega_q, 'chi':dis_coup, 'g':JC_coup, 'gamma_q':gamma_qubit, 'Omega_d':Rabi_freq, 'N_basis':N_Fock, 'excitation':exc}
    print(args)
    
    #Plotting 
    xticks, xlabels = [], []
    for n in np.arange(0, N_range*2, N_step):
        xticks.append(omega_q + n*dis_coup)
        xlabels.append('{}{}'.format(n, '$\chi$'))
    fig, ax = plt.subplots(1,1,figsize= (7.5,6)) 
    
    max_simulation = max(spectrum) 
    if (max_simulation!=0):
        freq_bar, distribution = distr_norm(H_sim, omega_q, dis_coup, max_simulation, N_range, exc)
        ax.bar(freq_bar, distribution, bottom = -1, color = 'orange', width = 0.5*dis_coup, label = 'expected distribution')
    ax.plot(freq_range, spectrum, label = 'simulation')

    ax.set_xlabel(r'$\Delta_q$', fontsize = 18)
    ax.set_ylabel(r'$\langle \sigma_z(T) \rangle$', fontsize = 18)
    ax.tick_params(labelsize = 14)
    ax.legend(fontsize=14)
    plt.xticks(xticks, xlabels) 
    plt.show()
    
    result = {'freq_range':freq_range, 'spectrum':spectrum, 'freq_bar':freq_bar, 'distribution':distribution}
    
    return {'result':result, 'args':args}
#####################################################
def amplitude_arb_initial(w, Hamiltonian, psi_initial, timelist, gamma_qubit, Rabi_freq):

    N_basis = dims(Hamiltonian[0])[0][0]
    a = mesolve(Hamiltonian, psi_initial, timelist, [np.sqrt(gamma_qubit) * sm(N_basis)],
                                     [sp(N_basis)*sm(N_basis)], args={'Omega_d': Rabi_freq, 'omega_d': w}).expect[0][len(timelist)-1]
    return a
#####################################################
def amplitude_arb_initial_averaging(w, Hamiltonian, psi_initial, timelist, gamma_qubit, Rabi_freq):
    scale = timelist[len(timelist)-1]*gamma_qubit
    index = int((scale-1)/scale*len(timelist))
    
    index_average = np.arange(index, len(timelist), 1)
    
    N_basis = dims(Hamiltonian[0])[0][0]
    evol = mesolve(Hamiltonian, psi_initial, timelist, [np.sqrt(gamma_qubit) * sm(N_basis)],
                                     [sp(N_basis)*sm(N_basis)], args={'Omega_d': Rabi_freq, 'omega_d': w}).expect[0]
    a = 0
    for i in index_average:
        a = a + evol[i]
    return a/len(index_average)
#####################################################
def stability_check_magn(omega_m, r_sq, omega_q, dis_coup, JC_coup, gamma_qubit, Rabi_freq, N_Fock, N_range, exc):
    print('Initial state = H0 eigenstate')
    #Print arguments
    args = {'wm':omega_m, 'r':r_sq, 'wq':omega_q, 'chi':dis_coup, 'g':JC_coup, 'gamma_q':gamma_qubit, 'Omega_d':Rabi_freq, 'N_basis':N_Fock, 'excitation':exc}
    print(args)
    #timescale
    if (dis_coup>gamma_qubit):
        T = 15/gamma_qubit
    else:
        T = 15/dis_coup
    tlist = np.linspace(0, T, 1000)
    freq_range = np.linspace(omega_q - dis_coup, omega_q + (N_range*2-1)*dis_coup, (2*N_range)*10)
    H_sim = H(omega_m, r_sq, omega_q, dis_coup, JC_coup, N_Fock)
    H0 = H(omega_m, r_sq, omega_q, 0, 0, N_Fock)[0]
    psi0 = H0.eigenstates()[1][exc]
    
    #checking truncation
    psi = psi0.ptrace(0)
    psi_test = H(omega_m, r_sq, omega_q, 0, 0, 1000)[0].eigenstates()[1][exc].ptrace(0)
    pn, pn_test = [], [] 
    for n in range(N_Fock):
        pn.append(np.real(psi[n][0][n]))
        pn_test.append(np.real(psi_test[n][0][n]))
    
    #Qubit expectation value
    wd_arr = [omega_q, omega_q + Rabi_freq/2, omega_q + dis_coup]
    wd_label = [r'$\Delta=0$', r'$\Delta=\Omega_d/2$', r'$\Delta=\chi$']
    result = [[],[],[]]
    for i in tqdm(range(len(wd_arr))):
        result[i] = mesolve(H_sim, psi0, tlist, [np.sqrt(gamma_qubit) * sm(N_Fock)], [sz(N_Fock)], args={'Omega_d': Rabi_freq, 'omega_d': wd_arr[i]}).expect[0]

    #magnon state evolution
    test = [[],[],[]]
    for i in tqdm(range(len(wd_arr))):
        evol_mag = mesolve(H_sim , psi0, tlist, 
                   [np.sqrt(gamma_qubit) * sm(N_Fock)], [], args={'Omega_d': Rabi_freq, 'omega_d': wd_arr[i]}).states
        pn_time = []
        for n in range(N_Fock):
            pn_t = []
            for t in range(len(tlist)):
                pn_t.append(np.real(evol_mag[t].ptrace(0)[n][0][n]))
            pn_time.append(pn_t) 
        test[i] = np.array(pn_time)
             
    #Plot with all
    fig, axes = plt.subplots(2,3,figsize=(26,14))
    #truncation   
    axes[0,0].set_ylabel(r'$|p_n|^2$', fontsize = 18)
    axes[0,0].set_xlabel(r'number states', fontsize = 18)
    axes[0,0].bar(range(N_Fock), pn, alpha = 0.5, label = '{}{}'.format('$N_\mathrm{trunc}=$', N_Fock))
    axes[0,0].bar(range(N_Fock), pn_test, alpha = 0.5, label = '$N_\mathrm{trunc}=1000$')
    axes[0,0].set_title('Magnon State Truncation', fontsize = 20)
    axes[0,0].tick_params(labelsize = 14) 
    plt.sca(axes[0,0])
    plt.legend(fontsize = 14)

    #Qubit
    for i in range(len(wd_arr)):
        axes[0,1].plot(tlist, result[i], label = wd_label[i])
    axes[0,1].set_xlabel(r'$t$', fontsize = 18)
    axes[0,1].set_ylabel(r'$\langle \sigma_z \rangle$', fontsize = 18)
    axes[0,1].tick_params(labelsize = 14) 
    axes[0,1].set_title('Qubit evolution', fontsize = 20)
    plt.sca(axes[0,1])
    plt.xticks([0,10/gamma_qubit,10/dis_coup], [0, '10/$\gamma_q$', '10/$\chi$'])
    plt.legend(fontsize=14)

    #Magnon
    for i in range(len(wd_arr)):
        axes[0,2].plot(tlist, test[i][0], label = wd_label[i])
    axes[0,2].set_xlabel(r'$t$', fontsize = 18)
    #axes[0,2].set_ylabel(r'$\langle \sigma_z \rangle$', fontsize = 18)
    axes[0,2].tick_params(labelsize = 14) 
    axes[0,2].set_title('Magnon $n=0$ state evolution', fontsize = 20)
    plt.sca(axes[0,2])
    if (dis_coup>gamma_qubit):
        plt.xticks([0,10/gamma_qubit,10/dis_coup, T], [0, '10/$\gamma_q$', '10/$\chi$', '15/$\gamma_q$'])
    else:
        plt.xticks([0,10/gamma_qubit,10/dis_coup, T], [0, '10/$\gamma_q$', '10/$\chi$', '15/$\chi$'])
    plt.legend(fontsize=14)

    axes[1,0].set_ylabel(r'$t$', fontsize = 18)
    for i in range(len(wd_arr)):
        im = axes[1,i].imshow(test[i].T, origin='lower', aspect = 'auto', interpolation = 'none', vmin = 0, vmax = 1, cmap = 'YlGnBu')
        axes[1,i].set_xlabel(r'$n$', fontsize = 18)
        axes[1,i].tick_params(labelsize = 14) 
        axes[1,i].set_title('{}{}'.format('Magnon state evolution at ',wd_label[i]), fontsize = 20)
        plt.sca(axes[1,i])
        if (dis_coup>gamma_qubit):
            T = 15/gamma_qubit
            plt.yticks([0,len(tlist)-1], [0, '15/$\gamma_q$'])
        else:
            plt.yticks([0,len(tlist)-1], [0, '15/$\chi$'])
    plt.show()
################################################################
def plot_spectrum_magn(omega_m, r_sq, omega_q, dis_coup, JC_coup, gamma_qubit, Rabi_freq, N_Fock, N_range, N_step, exc):
    print('Initial state = H0 eigenstate')
    #Print arguments
    args = {'wm':omega_m, 'r':r_sq, 'wq':omega_q, 'chi':dis_coup, 'g':JC_coup, 'gamma_q':gamma_qubit, 'Omega_d':Rabi_freq, 'N_basis':N_Fock, 'excitation':exc}
    print(args)
    
    #if (dis_coup>gamma_qubit):
    #    T = 15/gamma_qubit
    #    print('T=15/gamma_q')
    #else:
    #    T = 15/dis_coup
    #    print('T=15/chi')
    T = 5/gamma_qubit
    tlist = np.linspace(0, T, 1000)
    freq_range = np.linspace(omega_q - dis_coup, omega_q + (N_range*2-1)*dis_coup, (2*N_range)*10)
    
    H_sim = H(omega_m, r_sq, omega_q, dis_coup, JC_coup, N_Fock)
    H0 = H(omega_m, r_sq, omega_q, 0, 0, N_Fock)[0]
    psi0 = H0.eigenstates()[1][exc]

    start_time = time.perf_counter()
    evol = mesolve(H_sim, psi0, tlist, [np.sqrt(gamma_qubit) * sm(N_Fock)], [sz(N_Fock)], 
                   args={'Omega_d': Rabi_freq, 'omega_d': omega_q + (N_range*2-1)*dis_coup}).expect[0]
    end_time = time.perf_counter()
    print('{}{}'.format('run time (at highest frequency) in minutes: ', (end_time-start_time)/(60)))

    args = {'Hamiltonian': H_sim, 'psi_initial':psi0, 'timelist':tlist, 'gamma_qubit':gamma_qubit, 'Rabi_freq':Rabi_freq, 'exc':exc}
    start_time = time.perf_counter()
    spectrum = parallel_map(amplitude_arb_initial, freq_range, task_kwargs = args)
    end_time = time.perf_counter()
    print('{}{}'.format('run time (full spectroscopy) in minutes: ', (end_time-start_time)/60))
    
    #Plotting 
    xticks, xlabels = [], []
    for n in np.arange(0, N_range*2, N_step):
        xticks.append(omega_q + n*dis_coup)
        xlabels.append('{}{}'.format(n, '$\chi$'))
    fig, ax = plt.subplots(1,1,figsize= (7.5,6)) 
    
    max_simulation = max(spectrum) 
    if (max_simulation!=0):
        freq_bar, distribution = distr_norm(H_sim, omega_q, dis_coup, max_simulation, N_range, exc)
        ax.bar(freq_bar, distribution, bottom = -1, color = 'orange', width = 0.5*dis_coup, label = 'expected distribution')
    ax.plot(freq_range, spectrum, label = 'simulation')

    ax.set_xlabel(r'$\Delta_q$', fontsize = 18)
    ax.set_ylabel(r'$\langle \sigma_z(T) \rangle$', fontsize = 18)
    ax.tick_params(labelsize = 14)
    ax.legend(fontsize=14)
    plt.xticks(xticks, xlabels) 
    plt.show()
    
    result = {'freq_range':freq_range, 'spectrum':spectrum, 'freq_bar':freq_bar, 'distribution':distribution}
    
    return {'result':result, 'args':args}
#####################################################
def plot_spectrum_precision(omega_m, r_sq, omega_q, dis_coup, JC_coup, gamma_qubit, Rabi_freq, N_Fock, N_range, N_step, N_prec, exc):
    if (dis_coup>gamma_qubit):
        T = 15/gamma_qubit
    else:
        T = 15/dis_coup
    tlist = np.linspace(0, T, 1000)
    freq_range = np.linspace(omega_q - dis_coup, omega_q + (N_range*2-1)*dis_coup, (2*N_range)*N_prec)
    H_sim = H(omega_m, r_sq, omega_q, dis_coup, JC_coup, N_Fock)

    start_time = time.perf_counter()
    evol = qubit_evol(H_sim, tlist, gamma_qubit, Rabi_freq, omega_q + (N_range*2-1)*dis_coup, exc)
    end_time = time.perf_counter()
    print('{}{}'.format('run time (at highest frequency) in minutes: ', (end_time-start_time)/(60)))

    args = {'Hamiltonian': H_sim, 'timelist':tlist, 'gamma_qubit':gamma_qubit, 'Rabi_freq':Rabi_freq, 'exc':exc}
    start_time = time.perf_counter()
    spectrum = parallel_map(amplitude, freq_range, task_kwargs = args)
    end_time = time.perf_counter()
    print('{}{}'.format('run time (full spectroscopy) in minutes: ', (end_time-start_time)/60))

    #Print arguments
    args = {'wm':omega_m, 'r':r_sq, 'wq':omega_q, 'chi':dis_coup, 'g':JC_coup, 'gamma_q':gamma_qubit, 'Omega_d':Rabi_freq, 'N_basis':N_Fock, 'excitation':exc}
    print(args)
    
    #Plotting 
    xticks, xlabels = [], []
    for n in np.arange(0, N_range*2, N_step):
        xticks.append(omega_q + n*dis_coup)
        xlabels.append('{}{}'.format(n, '$\chi$'))
    fig, ax = plt.subplots(1,1,figsize= (7.5,6)) 
    
    max_simulation = max(spectrum) 
    if (max_simulation!=0):
        freq_bar, distribution = distr_norm(H_sim, omega_q, dis_coup, max_simulation, N_range, exc)
        ax.bar(freq_bar, distribution, bottom = -1, color = 'orange', width = 0.5*dis_coup, label = 'expected distribution')
    ax.plot(freq_range, spectrum, label = 'simulation')

    ax.set_xlabel(r'$\Delta_q$', fontsize = 18)
    ax.set_ylabel(r'$\langle \sigma_z(T) \rangle$', fontsize = 18)
    ax.tick_params(labelsize = 14)
    ax.legend(fontsize=14)
    plt.xticks(xticks, xlabels) 
    plt.show()
    
    result = {'freq_range':freq_range, 'spectrum':spectrum, 'freq_bar':freq_bar, 'distribution':distribution}
    
    return {'result':result, 'args':args}
####################################################
def amplitude_ss(w, omega_m, r_sq, omega_q, dis_coup, Rabi_freq, N_Fock, gamma_qubit):
    Hamiltonian = H_rwa(omega_m, r_sq, omega_q, dis_coup, Rabi_freq, w, N_Fock)
    a = expect(sz(N_Fock), steadystate(Hamiltonian, [np.sqrt(gamma_qubit) * sm(N_Fock)]))
    return a
####################################################
def amplitude_rwa(w, omega_m, r_sq, omega_q, dis_coup, Rabi_freq, N_Fock, gamma_qubit, exc):
    T = 15/gamma_qubit
    tlist = np.linspace(0, T, 1000)
    
    Hamiltonian = H_rwa(omega_m, r_sq, omega_q, dis_coup, Rabi_freq, w, N_Fock)
    psi_initial = Hamiltonian.eigenstates()[1][exc]
    
    a = mesolve(Hamiltonian, psi_initial, tlist, [np.sqrt(gamma_qubit) * sm(N_Fock)], [sz(N_Fock)]).expect[0][len(tlist)-1]
    return a
###################################################
def stability_check_T(omega_m, r_sq, omega_q, dis_coup, JC_coup, gamma_qubit, T_run, Rabi_freq, N_Fock, N_range, exc):
    #timescale
    tlist = np.linspace(0, T_run, 1000)
    H_sim = H(omega_m, r_sq, omega_q, dis_coup, JC_coup, N_Fock)
    
    #checking truncation
    psi = H_sim[0].eigenstates()[1][exc].ptrace(0)
    psi_test = H(omega_m, r_sq, omega_q, dis_coup, JC_coup, 1000)[0].eigenstates()[1][exc].ptrace(0)
    pn, pn_test, pn_mag = [], [], [] 
    for n in range(N_Fock):
        pn.append(np.real(psi[n][0][n]))
        pn_test.append(np.real(psi_test[n][0][n]))

    
    #Qubit expectation value
    wd_arr = [omega_q, omega_q + omega_m, omega_q + 2*omega_m]
    wd_label = [r'$\Delta=0$', r'$\Delta=\omega_m$', r'$\Delta=2\omega_m$']
    result = [[],[],[]]
    for i in tqdm(range(len(wd_arr))):
        result[i] = qubit_evol(H_sim, tlist, gamma_qubit, Rabi_freq, wd_arr[i], exc)

    #magnon state evolution
    test = [[],[],[]]
    for i in tqdm(range(len(wd_arr))):
        test[i] = time_density(H_sim, tlist, gamma_qubit, Rabi_freq, wd_arr[i], exc)
        
    #Plot with all
    fig, axes = plt.subplots(2,3,figsize=(26,14))
    #truncation   
    axes[0,0].set_ylabel(r'$|p_n|^2$', fontsize = 18)
    axes[0,0].set_xlabel(r'number states', fontsize = 18)
    axes[0,0].bar(range(N_Fock), pn, alpha = 0.5, label = '{}{}'.format('$N_\mathrm{trunc}=$', N_Fock))
    axes[0,0].bar(range(N_Fock), pn_test, alpha = 0.5, label = '$N_\mathrm{trunc}=1000$')
    axes[0,0].set_title('Magnon State Truncation', fontsize = 20)
    axes[0,0].tick_params(labelsize = 14) 
    plt.sca(axes[0,0])
    plt.legend(fontsize = 14)

    #Qubit
    for i in range(len(wd_arr)):
        axes[0,1].plot(tlist, result[i], label = wd_label[i])
    axes[0,1].set_xlabel(r'$t$', fontsize = 18)
    axes[0,1].set_ylabel(r'$\langle \sigma_z \rangle$', fontsize = 18)
    axes[0,1].tick_params(labelsize = 14) 
    axes[0,1].set_title('Qubit evolution', fontsize = 20)
    plt.sca(axes[0,1])
    plt.xticks([0,10/gamma_qubit], [0, '10/$\gamma_q$'])
    plt.legend(fontsize=14)

    #Magnon
    for i in range(len(wd_arr)):
        axes[0,2].plot(tlist, test[i][0], label = wd_label[i])
    axes[0,2].set_xlabel(r'$t$', fontsize = 18)
    #axes[0,2].set_ylabel(r'$\langle \sigma_z \rangle$', fontsize = 18)
    axes[0,2].tick_params(labelsize = 14) 
    axes[0,2].set_title('Magnon $n=0$ state evolution', fontsize = 20)
    plt.sca(axes[0,2])
    plt.xticks([0,T_run], [0, 'T'])
    plt.legend(fontsize=14)

    axes[1,0].set_ylabel(r'$t$', fontsize = 18)
    for i in range(len(wd_arr)):
        im = axes[1,i].imshow(test[i].T, origin='lower', aspect = 'auto', interpolation = 'none', vmin = 0, vmax = 1, cmap = 'YlGnBu')
        axes[1,i].set_xlabel(r'$n$', fontsize = 18)
        axes[1,i].tick_params(labelsize = 14) 
        axes[1,i].set_title('{}{}'.format('Magnon state evolution at ',wd_label[i]), fontsize = 20)
        plt.sca(axes[1,i])
        plt.yticks([0,T_run], [0, 'T'])
    plt.show()
##################################
def Lorentzian_fit(x, x0, A, w, c):
    return A*(w**2/((x-x0)**2 + w**2)) + c
##################################
def Lorentzian(freqency_inp, spectrum_inp, i0, i1, p0_inp):

    freq_fit = []
    spec_fit = []
    for j in np.arange(i0, i1, 1):
        freq_fit.append(freqency_inp[j])
        spec_fit.append(spectrum_inp[j])
    params, cov = curve_fit(f = Lorentzian_fit, xdata = freq_fit, ydata = spec_fit, p0 = p0_inp)
    x_fit = np.linspace(freq_fit[0], freq_fit[len(freq_fit)-1], (i1-i0)*100)
    y_fit = Lorentzian_fit(x_fit, params[0], params[1], params[2], params[3])
    
    parameters = {'position': params[0], 'height': params[1], 'width': params[2], 'offset': params[3]}
    output = {'x_fit': x_fit, 'y_fit': y_fit}
    
    return {'params': parameters, 'covariance': cov, 'output': output}
####################################
def runtime_test(Hamiltonian, psi_initial, timelist, freq_range, gamma_qubit, Rabi_freq):  
    
    steps = len(freq_range)
    w_drive = freq_range[steps-1]

    N_basis = dims(Hamiltonian[0])[0][0]
    
    start_time = time.perf_counter()
    evol = mesolve(Hamiltonian, psi_initial, timelist, [np.sqrt(gamma_qubit) * sm(N_basis)], [sp(N_basis)*sm(N_basis)], args={'Omega_d': Rabi_freq, 'omega_d': w_drive}).expect[0]
    
    end_time = time.perf_counter()
    print('{}{}'.format('run time (last step) in minutes: ', (end_time-start_time)/60))    
    print('{}{}'.format('estimation (full spectroscopy) in hours: ', steps*(end_time-start_time)/3600))    
####################################
def w_res(omega_m, r_sq, omega_q, dis_coup, n_exc):
    A = omega_m * np.cosh(2*r_sq) 
    B = omega_m/2 * np.sinh(2*r_sq)
    we = np.sqrt((A+dis_coup)**2 - 4*B**2)
    wg = np.sqrt((A-dis_coup)**2 - 4*B**2)
    w_2n = omega_q + (we - wg)/2 -dis_coup + n_exc*we
    return w_2n
####################################
def stability_mag(omega_m, r_sq, omega_q, omega_res, dis_coup, JC_coup, gamma_qubit, Rabi_freq, N_Fock, exc):
    #timescale
    T = 15/gamma_qubit
    tlist = np.linspace(0, T, 1000)
    H_sim = H(omega_m, r_sq, omega_q, dis_coup, JC_coup, N_Fock)
    
    #checking truncation
    psi = H_sim[0].eigenstates()[1][exc].ptrace(0)
    psi_test = H(omega_m, r_sq, omega_q, dis_coup, JC_coup, 1000)[0].eigenstates()[1][exc].ptrace(0)
    pn, pn_test, pn_mag = [], [], [] 
    for n in range(N_Fock):
        pn.append(np.real(psi[n][0][n]))
        pn_test.append(np.real(psi_test[n][0][n]))
    
    #Qubit expectation value
    wd_arr = [omega_res, omega_res + 5*gamma_qubit/2, omega_res + 5*gamma_qubit]
    wd_label = [r'$\omega_d = \omega_{\mathrm{res}}$', r'$\omega_d = \omega_{\mathrm{res}} + 5 \gamma_q/2$', r'$\omega_d = \omega_{\mathrm{res}} + 5 \gamma_q$']
    result = [[],[],[]]
    for i in tqdm(range(len(wd_arr))):
        result[i] = qubit_evol(H_sim, tlist, gamma_qubit, Rabi_freq, wd_arr[i], exc)

    #magnon state evolution
    test = [[],[],[]]
    for i in tqdm(range(len(wd_arr))):
        test[i] = time_density(H_sim, tlist, gamma_qubit, Rabi_freq, wd_arr[i], exc)
        
    #Plot with all
    fig, axes = plt.subplots(2,3,figsize=(26,14))
    #truncation   
    axes[0,0].set_ylabel(r'$|p_n|^2$', fontsize = 18)
    axes[0,0].set_xlabel(r'number states', fontsize = 18)
    axes[0,0].bar(range(N_Fock), pn, alpha = 0.5, label = '{}{}'.format('$N_\mathrm{trunc}=$', N_Fock))
    axes[0,0].bar(range(N_Fock), pn_test, alpha = 0.5, label = '$N_\mathrm{trunc}=1000$')
    axes[0,0].set_title('Magnon State Truncation', fontsize = 20)
    axes[0,0].tick_params(labelsize = 14) 
    plt.sca(axes[0,0])
    plt.legend(fontsize = 14)

    #Qubit
    for i in range(len(wd_arr)):
        axes[0,1].plot(tlist, result[i], label = wd_label[i])
    axes[0,1].set_xlabel(r'$t$', fontsize = 18)
    axes[0,1].set_ylabel(r'$\langle \sigma_z \rangle$', fontsize = 18)
    axes[0,1].tick_params(labelsize = 14) 
    axes[0,1].set_title('Qubit evolution', fontsize = 20)
    plt.sca(axes[0,1])
    plt.xticks([0,15/gamma_qubit], [0, '15/$\gamma_q$'])
    plt.legend(fontsize=14)

    #Magnon
    for i in range(len(wd_arr)):
        axes[0,2].plot(tlist, test[i][0], label = wd_label[i])
    axes[0,2].set_xlabel(r'$t$', fontsize = 18)
    #axes[0,2].set_ylabel(r'$\langle \sigma_z \rangle$', fontsize = 18)
    axes[0,2].tick_params(labelsize = 14) 
    axes[0,2].set_title('Magnon $n=0$ state evolution', fontsize = 20)
    plt.sca(axes[0,2])
    plt.xticks([0,5/gamma_qubit,10/gamma_qubit, T], [0, '5/$\gamma_q$', '10/$\gamma_q$', '15/$\gamma_q$'])
    plt.legend(fontsize=14)

    axes[1,0].set_ylabel(r'$t$', fontsize = 18)
    for i in range(len(wd_arr)):
        im = axes[1,i].imshow(test[i].T, origin='lower', aspect = 'auto', interpolation = 'none', vmin = 0, vmax = 1, cmap = 'YlGnBu')
        axes[1,i].set_xlabel(r'$n$', fontsize = 18)
        axes[1,i].tick_params(labelsize = 14) 
        axes[1,i].set_title('{}{}'.format('Magnon state evolution at ',wd_label[i]), fontsize = 20)
        plt.sca(axes[1,i])
        plt.yticks([0,len(tlist)-1], [0, '15/$\gamma_q$'])
    plt.show()
####################################
def mag_num_arb_initial_averaging(w, Hamiltonian, psi_initial, omega_m, r_sq, dis_coup, timelist, gamma_qubit, Rabi_freq):
    scale = timelist[len(timelist)-1]*gamma_qubit
    index = int((scale-1)/scale*len(timelist))
    
    index_average = np.arange(index, len(timelist), 1)
    
    N_basis = dims(Hamiltonian[0])[0][0]
    
    A = omega_m * np.cosh(2*r_sq) 
    B = omega_m/2 * np.sinh(2*r_sq)
    rg = np.arctanh(2*B/(A - dis_coup))/2
    re = np.arctanh(2*B/(A + dis_coup))/2
    
    Sg = (rg/2 * (a(N_basis)**2 - adag(N_basis)**2)).expm()
    Se = (re/2 * (a(N_basis)**2 - adag(N_basis)**2)).expm()
    S = (r_sq/2 * (a(N_basis)**2 - adag(N_basis)**2)).expm()
    
    evol = mesolve(Hamiltonian, psi_initial, timelist, [np.sqrt(gamma_qubit) * sm(N_basis)], 
                   [sp(N_basis)*sm(N_basis), S * na(N_basis) * S.dag(), Sg * na(N_basis) * Sg.dag(), Se * na(N_basis) * Se.dag(), na(N_basis)], 
                   args={'Omega_d': Rabi_freq, 'omega_d': w})
    
    evol_q = evol.expect[0]
    evol_m = evol.expect[1] 
    evol_mg = evol.expect[2]
    evol_me = evol.expect[3]
    evol_a = evol.expect[4]
    
    a_q = 0
    a_m = 0
    a_mg = 0
    a_me = 0
    a_a = 0
    a_tr = 0
    for i in index_average:
        a_q = a_q + evol_q[i]
        a_m = a_m + evol_m[i]
        a_mg = a_mg + evol_mg[i]
        a_me = a_me + evol_me[i]
        a_a = a_a + evol_a[i]
    return [a_q/len(index_average), a_m/len(index_average), a_mg/len(index_average), a_me/len(index_average), a_a/len(index_average)]
